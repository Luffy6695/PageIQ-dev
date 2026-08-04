"""FastAPI application factory.

Routes are thin adapters over the pipeline (backend.orchestrator) and review
(backend.review) modules. Endpoints whose underlying stage is not yet built
return 501 Not Implemented with a clear message — honest stubs, consistent with
the rest of the scaffold.

The ``/api/ingest`` router is a **self-contained test harness** for the upload →
preview → confirm UI flow (frontend/src/pages/Home.tsx). It intentionally does
not touch the real pipeline stages: it saves an uploaded PDF under
``tmp/uploads/{upload_id}/``, renders per-page PNG thumbnails when a renderer is
available (pypdfium2), and otherwise falls back to serving the original PDF for
inline embedding. Nothing here persists client documents beyond the temp folder.
"""
from __future__ import annotations

import json
import logging
import os
import re
import secrets
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, Depends, FastAPI, File, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel
from sqlalchemy.exc import OperationalError
from starlette.middleware.sessions import SessionMiddleware

import csv
import io
import shutil
import zipfile

from backend import __version__
from backend.auth.identity import current_actor
from backend.auth.roles import AUTHENTICATED, Role, require_role
from backend.auth.routes import admin_router, router as auth_router
from backend.api.middleware import CorrelationIdMiddleware
from backend.api.ops import ops_router
from backend.api.duplicates import duplicates_router
from backend.api.waves import waves_router
from backend.observability import (
    configure_logging,
    correlation_scope,
    log_event,
    record_error,
    set_queue_depth,
)
from backend.observability.context import current_correlation_id
from backend.observability.health import health_report
from backend.api.schemas import (
    AuditRecordOut,
    AuditTrailOut,
    HandoffOut,
    PackageOut,
    PageRecordOut,
    ReconciliationOut,
    ReviewActionIn,
    ReviewCorrectionIn,
    ReviewResetIn,
    PipelineJobStatus,
    RunRequest,
    RunResponse,
    TaxonomyTypeOut,
    UploadPipelineResponse,
)
from backend.config import TaxonomyLoader, load_settings, load_taxonomy
from backend.errors import (
    ConfigError,
    CorrectionsError,
    HandoffError,
    ReconciliationError,
)
from backend.export import ROLLUP_CSV, ROLLUP_JSONL
from backend.models import AuditAction, AuditEvent, PageRecord, ReviewStatus
from backend.orchestrator import (
    AUDIT_DB,
    INGEST_ERRORS_JSON,
    PAGE_RECORDS_CSV,
    PAGE_RECORDS_JSONL,
    REVIEW_QUEUE_JSONL,
    Pipeline,
    PipelineResult,
    apply_corrections,
    load_records,
    reset_review,
)
from backend.review import CORRECTIONS_COLUMNS, page_id_of

logger = logging.getLogger(__name__)


def _configure_logging() -> None:
    """Install S-1 structured logging for the API process (env-only defaults).

    The CLI configures logging per-command, but the API process never did, so the
    root logger defaulted to WARNING and the pipeline's INFO stage + timing lines
    were silently dropped in a deployed run. This installs the S-1 stack — JSON
    lines, correlation ids, PII scrubbing — on the root logger, so every record
    the process emits (including uvicorn's and any library's) is structured and
    scrubbed, not only the ones the pipeline writes.

    Deliberately reads **no config**: ``create_app()`` runs at module import, and
    this module's contract is that importing it never touches ``settings.yaml``
    (see :func:`_lifespan`). Settings-driven format/redaction are applied a moment
    later by :func:`_apply_log_settings` once the lifespan has loaded and
    validated config. The gap between the two is the boot window, where the
    JSON+scrubbing defaults are already in force — so no line is ever unscrubbed.
    """
    configure_logging(level=os.environ.get("PAGEIQ_LOG_LEVEL", "INFO").upper())


def _apply_log_settings(settings) -> None:
    """Re-apply logging from validated ``observability:`` config (startup).

    Called from the lifespan, where settings are already loaded — so the format,
    redaction patterns, and field cap a deployment configured take effect for
    everything after boot. ``PAGEIQ_LOG_LEVEL`` still wins over the configured
    level, so an operator can raise verbosity during an incident without editing
    (and redeploying) config.

    Failures here are swallowed: logging must survive a surprising config value,
    because a process that cannot log is a process whose incident is invisible.
    The import-time defaults remain in force if this cannot run.
    """
    try:
        obs = settings.observability
        configure_logging(
            level=os.environ.get("PAGEIQ_LOG_LEVEL", obs.log_level).upper(),
            log_format=obs.log_format,
            extra_patterns=obs.redact_patterns,
            max_chars=obs.max_field_chars,
        )
    except Exception:  # noqa: BLE001 - never let logging setup break startup
        logger.warning("could not apply observability log settings; using defaults.")


# React dev server (Vite) origin; tighten/replace for the on-prem deployment.
DEV_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173"]

# Epic M (T1) — session cookie signing secret + deployment-environment switch.
# The secret signs the opaque session-id cookie (SessionMiddleware); it never
# encodes identity/role. Read from the environment only (never settings.yaml), so
# importing this module stays config-free.
SESSION_SECRET_ENV = "DOCSORT_SESSION_SECRET"
DEPLOY_ENV_ENV = "DOCSORT_ENV"

#: Comma-separated browser origins allowed to call the API with credentials.
CORS_ORIGINS_ENV = "DOCSORT_CORS_ORIGINS"


def _cors_origins() -> list[str]:
    """The credentialed CORS allowlist for this deployment.

    ``DOCSORT_CORS_ORIGINS`` (comma-separated) when set, else the Vite dev origins
    in dev — and an **empty list** in production. Because the API sends
    ``allow_credentials=True``, keeping ``http://localhost:5173`` on the allowlist in
    production would let a page on a developer's machine call the production API
    with the user's session cookie attached. Failing closed means an operator who
    forgets to set this loses cross-origin browser access (a visible, safe failure)
    rather than silently running with a hole.
    """
    raw = os.environ.get(CORS_ORIGINS_ENV)
    if raw is not None and raw.strip():
        return [origin.strip() for origin in raw.split(",") if origin.strip()]
    if _is_production():
        logger.warning(
            "%s is unset in production — no cross-origin browser requests will be "
            "allowed. Set it to the UI's origin(s) if the UI is served separately.",
            CORS_ORIGINS_ENV,
        )
        return []
    return list(DEV_ORIGINS)


def _is_production() -> bool:
    """True when the app runs in a real deployment (``DOCSORT_ENV=production``).

    Gates the fail-fast session-secret check and the ``Secure`` cookie attribute —
    dev/test stay permissive (http, ephemeral secret), production is hardened.
    """
    return os.environ.get(DEPLOY_ENV_ENV, "dev").strip().lower() == "production"


def _session_secret() -> str:
    """The session-cookie signing secret (fail-fast in production; ephemeral in dev).

    Uses ``DOCSORT_SESSION_SECRET`` when set. When it is unset we FAIL FAST in a
    production run (``DOCSORT_ENV=production``) so a real deployment can never sign
    sessions with a throwaway key; in dev/test we fall back to a random ephemeral
    secret (sessions simply do not survive a restart) so the app boots without
    ceremony.
    """
    secret = os.environ.get(SESSION_SECRET_ENV)
    if secret:
        return secret
    if _is_production():
        raise RuntimeError(
            f"{SESSION_SECRET_ENV} must be set when {DEPLOY_ENV_ENV}=production "
            "(the session cookie cannot be signed with an ephemeral key in production)."
        )
    logger.warning(
        "%s is unset — using an ephemeral dev session secret. Sessions will not "
        "survive a restart; set %s for a real deployment.",
        SESSION_SECRET_ENV,
        SESSION_SECRET_ENV,
    )
    return secrets.token_urlsafe(48)


api = APIRouter(prefix="/api")

# O-4 — read-only wave endpoints for the batch/wave dashboard, mounted under /api
# alongside the other authenticated routes. Registered HERE, at module scope,
# rather than inside create_app(): `api` is a module-level singleton, so including
# a sub-router per create_app() call would append duplicate routes every time a
# test builds a fresh app. Wave *mutations* stay on the CLI, where an operator
# performs them deliberately (see backend/api/waves.py).
api.include_router(waves_router)
# O-6 — read-only duplicate resolution, so a reviewer looking at a flagged page can
# reach the prior instance it duplicates (AC-O6-5). Registered at module scope for
# the same reason as waves_router above. Clearing a flag is a reviewed correction,
# not an HTTP verb (see backend/api/duplicates.py).
api.include_router(duplicates_router)


@api.get("/health")
def health() -> JSONResponse:
    """Liveness + readiness under the ``/api`` prefix (S-1 Task 1).

    Kept for the existing frontend, which polls this path. It now answers with the
    same payload and the same 200/503 semantics as the root-level ``/health``
    that load balancers and orchestrators probe — one health implementation, two
    routes, so the two can never disagree.
    """
    report = health_report()
    return JSONResponse(content=report.to_dict(), status_code=report.http_status)


def _record_out(record: PageRecord) -> PageRecordOut:
    """PageRecord -> wire format. PII fields are intentionally dropped (D-2)."""
    dump = record.model_dump(mode="json")
    allowed = set(PageRecordOut.model_fields)
    return PageRecordOut(**{k: v for k, v in dump.items() if k in allowed})


def _run_summary(job_id: str, result: PipelineResult) -> RunResponse:
    return RunResponse(
        job_id=job_id,
        status="completed",
        pages_processed=result.pages_processed,
        document_instances=len(result.instances),
        auto_approved=result.auto_approved,
        needs_review=result.needs_review,
        unreadable_files=len(result.errors),
        audit_chain_verified=result.audit_chain_verified,
        outputs={name: str(path) for name, path in result.outputs.items()},
    )


@api.post(
    "/pipeline/run",
    response_model=RunResponse,
    dependencies=[Depends(require_role(Role.OPERATOR))],  # §4: Operator runs batches
)
def run_pipeline(req: RunRequest) -> RunResponse:
    """Run the full batch pipeline (C1..C8, G-1) over a server-local directory.

    Synchronous: returns when the batch has been written. Directories resolve on
    the server host (this API runs on-prem next to the file share — 02 §2.5).
    """
    try:
        result = Pipeline().run(Path(req.input_dir), Path(req.output_dir))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return _run_summary(uuid.uuid4().hex, result)


@api.get(
    "/review/queue",
    response_model=list[PageRecordOut],
    dependencies=[Depends(require_role(Role.REVIEWER, Role.AUDITOR))],  # §4: queue = Reviewer/Auditor
)
def review_queue() -> list[PageRecordOut]:
    """Pages awaiting human review — the C7 queue written by the last batch run.

    Reads the configured review-queue JSONL (settings.paths.review_queue). An
    empty list means no batch has run yet (or nothing needs review).
    """
    queue_path = Path(load_settings().paths.review_queue)
    if not queue_path.is_file():
        return []
    records: list[PageRecordOut] = []
    allowed = set(PageRecordOut.model_fields)
    with queue_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            records.append(PageRecordOut(**{k: v for k, v in row.items() if k in allowed}))
    return records


@api.get(
    "/review/queue/next",
    response_model=PageRecordOut | None,
    dependencies=[Depends(require_role(Role.REVIEWER, Role.AUDITOR))],  # §4: queue = Reviewer/Auditor
)
def review_queue_next() -> PageRecordOut | None:
    """The next page to review from the C7 queue, or ``null`` when it is empty (H-1).

    A thin FIFO adapter over the same review-queue JSONL that :func:`review_queue`
    reads: it returns the first ``needs_review`` record in queue (input) order so
    the workbench can pull one page at a time (AC7 auto-advance). H-2 replaces this
    with full priority/lock-aware ordering; H-1 only needs a deterministic "next".
    A ``null`` body is the explicit empty-queue signal the UI shows as
    "No more pages to review" (AC8).
    """
    queue_path = Path(load_settings().paths.review_queue)
    if not queue_path.is_file():
        return None
    allowed = set(PageRecordOut.model_fields)
    with queue_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            # The queue file holds only needs_review rows (export_queue filters),
            # but guard anyway so a stale/hand-edited file never serves a page that
            # is no longer pending.
            if row.get("review_status") != ReviewStatus.NEEDS_REVIEW.value:
                continue
            return PageRecordOut(**{k: v for k, v in row.items() if k in allowed})
    return None


@api.get(
    "/taxonomy/types",
    response_model=list[TaxonomyTypeOut],
    dependencies=[Depends(require_role(*AUTHENTICATED))],  # read-only reference (any role)
)
def taxonomy_types() -> list[TaxonomyTypeOut]:
    """The configured document types (03) — feeds the correction dropdown (E-1)."""
    taxonomy = load_taxonomy()
    return [
        TaxonomyTypeOut(name=t.name, family=fam.name)
        for fam in taxonomy.families
        for t in fam.types
    ]


def _correction_row(action: ReviewActionIn, actor: str) -> "dict[str, str]":
    """One v1 corrections.csv row from a review action.

    A ``correct`` keeps the reviewer's type; a ``reject`` leaves ``corrected_type``
    empty so downstream systems can tell corrected pages from rejected ones. Only
    these two actions are ever rowed — confirmations are filtered out upstream in
    :func:`_accumulate_correction`. ``reviewer_id`` is the session-derived ``actor``
    (M/T6) — never a client-supplied value.
    """
    # ``reject`` and ``skip`` affirm no type, so they carry an empty corrected_type.
    return {
        "page_id": action.page_id,
        "action": action.action,
        "corrected_type": ""
        if action.action in ("reject", "skip")
        else (action.corrected_type or ""),
        "reviewer_id": actor,
    }


def _read_corrections_rows(path: Path) -> "dict[str, dict[str, str]]":
    """Existing corrections.csv rows, keyed by page_id (empty if absent/blank).

    Preserves insertion order (Python dict) so the exported file keeps rows in the
    order pages were first reviewed. Only the four v1 columns are kept; anything
    else in an older file is dropped on the next rewrite.
    """
    if not path.is_file():
        return {}
    rows: dict[str, dict[str, str]] = {}
    with path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            page_id = (row.get("page_id") or "").strip()
            if not page_id:
                continue
            rows[page_id] = {c: (row.get(c) or "") for c in CORRECTIONS_COLUMNS}
    return rows


def _accumulate_correction(path: Path, action: ReviewActionIn, actor: str) -> Path:
    """Upsert one review action into the accumulated corrections.csv (E-1 artifact).

    Only actual changes are recorded: a ``correct`` (the reviewer edited the type)
    or a ``reject`` (the reviewer refused the page). A ``confirm`` — Apply with the
    detected type unchanged — is NOT a change, so it is excluded; and confirming a
    page that was previously corrected/rejected removes its stale row. Each recorded
    page contributes exactly one row (last write wins), so the file is the full,
    current list of corrected and rejected pages — never plain confirmations.
    ``actor`` is the session-derived reviewer (M/T6).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = _read_corrections_rows(path)
    if action.action == "confirm":
        # Accepting the detected type as-is is not a correction — drop any earlier
        # row for this page so the file reflects its current (unchanged) disposition.
        rows.pop(action.page_id, None)
    else:
        rows[action.page_id] = _correction_row(action, actor)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(CORRECTIONS_COLUMNS))
        writer.writeheader()
        writer.writerows(rows.values())
    return path


def _remove_correction(path: Path, page_id: str) -> Path:
    """Drop ``page_id``'s row from the accumulated corrections.csv (E-1 reset).

    Mirrors :func:`_accumulate_correction`: rewrites the file without the reverted
    page so the artifact stays the current list of corrected/rejected pages after
    an undo. A no-op (leaves the file as-is) when the file or row is absent.
    """
    if not path.is_file():
        return path
    rows = _read_corrections_rows(path)
    if rows.pop(page_id, None) is None:
        return path
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(CORRECTIONS_COLUMNS))
        writer.writeheader()
        writer.writerows(rows.values())
    return path


def _write_single_correction(path: Path, action: ReviewActionIn, actor: str) -> Path:
    """Write just this action to ``path`` (the one row apply_corrections replays).

    Kept separate from the accumulated artifact so the importer applies (and
    audits) only the new action — not every prior one — while corrections.csv
    still grows into the full reviewed-page dataset. ``actor`` is the session-derived
    reviewer (M/T6).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(CORRECTIONS_COLUMNS))
        writer.writeheader()
        writer.writerow(_correction_row(action, actor))
    return path


@api.post(
    "/review/{record_id}",
    response_model=PageRecordOut,
    dependencies=[Depends(require_role(Role.REVIEWER))],  # §4: Reviewer works the queue
)
def submit_correction(
    record_id: str,
    correction: ReviewCorrectionIn,
    actor: str = Depends(current_actor),
) -> PageRecordOut:
    """Confirm or correct one page of the LAST BATCH RUN's output (C7/E-1).

    ``record_id`` is the page id (``<source_file_id>#p<page>`` — URL-encode the
    ``#`` as ``%23``). Applies against the configured batch output directory,
    audits the action, and refreshes the exported files. Supports the full E-1/E-3
    action set: ``confirm`` (accept), ``correct`` (set a new type), and ``reject``
    (refuse the page — status becomes ``rejected`` and a ``rejected`` audit event
    is logged; the prediction is left untouched).
    """
    settings = load_settings()
    out_dir = Path(settings.paths.output_dir)
    if correction.reject:
        review_action = "reject"
    elif correction.corrected_document_type:
        review_action = "correct"
    else:
        review_action = "confirm"
    action = ReviewActionIn(
        page_id=record_id,
        action=review_action,
        corrected_type=correction.corrected_document_type,
    )
    pending_path = _write_single_correction(out_dir / "_pending_correction.csv", action, actor)
    try:
        result = apply_corrections(out_dir, pending_path, settings=settings, actor=actor)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except CorrectionsError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    finally:
        # Scratch input for the importer — never an artifact. Remove it so the
        # only CSV left in the output dir is the accumulated corrections.csv.
        pending_path.unlink(missing_ok=True)

    _accumulate_correction(out_dir / "corrections.csv", action, actor)
    updated = next(r for r in result.records if page_id_of(r) == record_id)
    return _record_out(updated)


# --------------------------------------------------------------------------- #
# Ingest preview harness (/api/ingest) — upload → preview → confirm
# --------------------------------------------------------------------------- #
# Anchored to the repo root so it works regardless of the server's CWD. Overridable
# with DOCSORT_UPLOAD_ROOT so a real deployment can place uploads on approved,
# persistent storage — the default falls *inside* the installed package when the app
# is pip-installed (…/site-packages/tmp/uploads), which a redeploy wipes.
_REPO_ROOT = Path(__file__).resolve().parents[2]
_UPLOAD_ROOT_ENV = os.environ.get("DOCSORT_UPLOAD_ROOT")
UPLOAD_ROOT = (
    Path(_UPLOAD_ROOT_ENV).expanduser()
    if _UPLOAD_ROOT_ENV
    else _REPO_ROOT / "tmp" / "uploads"
)

_UPLOAD_ID_RE = re.compile(r"^[0-9a-f]{32}$")  # uuid4().hex — guards path traversal

# One lock per upload: a pipeline run or review action is an unguarded
# read-modify-write over the upload's shared output files (corrections.csv,
# page_records.jsonl, audit.db). These sync endpoints run on FastAPI's thread
# pool, so two overlapping requests — e.g. a reviewer confirming two rows
# back-to-back — could interleave and silently lose the first action's outcome
# (seen in the UI as Doc/page numbers or review statuses flickering back).
_UPLOAD_LOCKS: dict[str, threading.Lock] = {}
_UPLOAD_LOCKS_GUARD = threading.Lock()


def _upload_lock(upload_id: str) -> threading.Lock:
    with _UPLOAD_LOCKS_GUARD:
        return _UPLOAD_LOCKS.setdefault(upload_id, threading.Lock())


# Asynchronous pipeline runs (504-avoidance). A scanned/handwritten upload's
# OCR/ICR can run for minutes — longer than a reverse proxy's gateway timeout — so
# the run happens on a bounded background pool and the client polls a status file
# instead of holding one long request open. The pool is per-process; the job's
# state lives on disk (uploads/{id}/pipeline_job.json) so a poll served by a
# different worker still sees it. Sizing via DOCSORT_PIPELINE_WORKERS keeps a
# fleet of heavy uploads from pegging every core.
_JOB_FILE = "pipeline_job.json"
_PIPELINE_WORKERS = max(1, int(os.environ.get("DOCSORT_PIPELINE_WORKERS", "2")))
_PIPELINE_POOL = ThreadPoolExecutor(
    max_workers=_PIPELINE_WORKERS, thread_name_prefix="pipeline"
)
# Tests (and any deployment that wants the old blocking behavior) run the pipeline
# INLINE so the run is complete by the time POST returns — deterministic, no thread
# timing. Prod leaves this off and uses the pool. The HTTP contract is identical
# either way: POST -> 202 status, then GET .../status and GET .../result.
_PIPELINE_SYNC = os.environ.get("DOCSORT_PIPELINE_SYNC", "").strip().lower() in {
    "1", "true", "yes",
}
_CHUNK = 1024 * 1024  # 1 MiB streaming write (bounded memory for large PDFs)
# Page preview bounding box. Sized so the review workbench can render a
# *legible* source page (staff must read the document to confirm/correct the
# classification); the page-grid thumbnails simply shrink the same image with
# no upscaling blur.
_THUMB_MAX = (1200, 1600)  # px bounding box for a page preview
_RENDER_SCALE = 2.5  # pypdfium2 render scale (~180 DPI) — crisp small text
# Full-resolution source-page view for the review workbench: rendered on demand
# (so it also serves uploads that predate any render-quality change), cached as
# page-{n}.png, and NEVER downsized — maximum clarity for reading the document.
_PAGE_RENDER_SCALE = 3.0  # ~216 DPI; a letter page renders at ~1836x2376 px
_EXCERPT_CHARS = 200

# Optional page renderer. pypdfium2 ships as a pdfplumber dependency, so it is
# usually present; if it (or Pillow) is missing we degrade to embedding the PDF.
try:  # pragma: no cover - import availability is environment-dependent
    import pypdfium2 as _pdfium  # noqa: F401

    _CAN_RENDER = True
except Exception:  # pragma: no cover
    _CAN_RENDER = False


class IngestPage(BaseModel):
    page_number: int
    preview_url: str
    text_excerpt: str
    # How the preview text was obtained (A-2 vocabulary): "native" = the page has
    # an embedded text layer (excerpt shown verbatim); "image" = no embedded text
    # — the page is a scan/image, and OCR runs when the PIPELINE processes it
    # (the upload preview deliberately never OCRs; see start_pipeline_on_upload).
    text_source: str = "native"  # "native" | "image"


class UploadResponse(BaseModel):
    """Response of POST /api/ingest/upload and GET /api/ingest/preview/{id}."""

    upload_id: str
    file_name: str
    page_count: int
    preview_kind: str  # "image" (per-page PNG thumbnails) | "pdf" (embed original)
    pages: list[IngestPage]


class ConfirmResponse(BaseModel):
    upload_id: str
    file_name: str
    page_count: int
    saved: bool
    message: str


ingest = APIRouter(prefix="/api/ingest", tags=["ingest"])


def _upload_dir(upload_id: str) -> Path:
    """Resolve the temp dir for an upload, rejecting unknown / malformed ids."""
    if not _UPLOAD_ID_RE.match(upload_id):
        raise HTTPException(status_code=404, detail="Unknown upload_id.")
    directory = UPLOAD_ROOT / upload_id
    if not directory.is_dir():
        raise HTTPException(status_code=404, detail=f"upload_id {upload_id!r} not found.")
    return directory


def _load_meta(upload_id: str) -> dict:
    meta_path = _upload_dir(upload_id) / "meta.json"
    if not meta_path.is_file():
        raise HTTPException(status_code=404, detail="Upload metadata missing.")
    return json.loads(meta_path.read_text(encoding="utf-8"))


def _text_excerpts(pdf_path: Path) -> list[str]:
    """One whitespace-collapsed excerpt per page. Raises if the PDF is unreadable."""
    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    excerpts: list[str] = []
    for page in reader.pages:
        try:
            text = page.extract_text() or ""
        except Exception:  # noqa: BLE001 - a page with no text layer is fine
            text = ""
        excerpts.append(" ".join(text.split())[:_EXCERPT_CHARS])
    return excerpts


def _render_thumbnails(pdf_path: Path, out_dir: Path) -> int:
    """Render each page to ``thumb-{n}.png`` via pypdfium2. Returns page count."""
    pdf = _pdfium.PdfDocument(str(pdf_path))
    try:
        n = len(pdf)
        for i in range(n):
            page = pdf[i]
            pil = page.render(scale=_RENDER_SCALE).to_pil()
            pil.thumbnail(_THUMB_MAX)
            pil.save(out_dir / f"thumb-{i + 1}.png", format="PNG")
            page.close()
        return n
    finally:
        pdf.close()


@ingest.post(
    "/upload",
    response_model=UploadResponse,
    dependencies=[Depends(require_role(Role.OPERATOR))],  # §4: Operator uploads blobs
)
async def upload_document(file: UploadFile = File(...)) -> UploadResponse:
    """Accept a PDF, save it, and return per-page preview metadata.

    Thumbnails are generated when a renderer is available; otherwise
    ``preview_kind`` is ``"pdf"`` and the UI embeds the original document.
    """
    upload_id = uuid.uuid4().hex
    directory = UPLOAD_ROOT / upload_id
    directory.mkdir(parents=True, exist_ok=True)
    file_name = Path(file.filename or "document.pdf").name  # strip any path
    pdf_path = directory / "original.pdf"

    # Stream to disk in chunks so a large upload never lands in memory whole.
    with pdf_path.open("wb") as fh:
        while chunk := await file.read(_CHUNK):
            fh.write(chunk)
    await file.close()

    try:
        excerpts = _text_excerpts(pdf_path)
    except Exception as exc:  # noqa: BLE001 - surface a clean 400 to the UI
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Could not read the uploaded file as a PDF: {exc}",
        ) from exc

    page_count = len(excerpts)
    preview_kind = "pdf"
    if _CAN_RENDER:
        try:
            _render_thumbnails(pdf_path, directory)
            preview_kind = "image"
        except Exception:  # noqa: BLE001 - fall back to embedding the PDF
            preview_kind = "pdf"

    pages = [
        IngestPage(
            page_number=i,
            preview_url=(
                f"/api/ingest/preview/{upload_id}/{i}"
                if preview_kind == "image"
                else f"/api/ingest/raw/{upload_id}"
            ),
            text_excerpt=excerpt,
            # Excerpts come from the embedded text layer only (no OCR at upload
            # time) — an empty excerpt means the page is image-only and will be
            # OCR'd by the pipeline (C2), not that it has no content.
            text_source="native" if excerpt.strip() else "image",
        )
        for i, excerpt in enumerate(excerpts, start=1)
    ]

    result = UploadResponse(
        upload_id=upload_id,
        file_name=file_name,
        page_count=page_count,
        preview_kind=preview_kind,
        pages=pages,
    )
    (directory / "meta.json").write_text(result.model_dump_json(indent=2), encoding="utf-8")
    return result


@ingest.get(
    "/preview/{upload_id}",
    response_model=UploadResponse,
    dependencies=[Depends(require_role(*AUTHENTICATED))],  # read-only preview (any role)
)
def preview_metadata(upload_id: str) -> UploadResponse:
    """Return the stored preview metadata for a prior upload (for fetchPreview)."""
    return UploadResponse(**_load_meta(upload_id))


@ingest.get(
    "/preview/{upload_id}/{page_number}",
    dependencies=[Depends(require_role(*AUTHENTICATED))],  # read-only page thumbnail
)
def preview_page(upload_id: str, page_number: int) -> FileResponse:
    """Serve a page thumbnail (image/png). Falls back to the PDF if not rendered."""
    directory = _upload_dir(upload_id)
    thumb = directory / f"thumb-{page_number}.png"
    if thumb.is_file():
        return FileResponse(thumb, media_type="image/png")
    pdf_path = directory / "original.pdf"
    if pdf_path.is_file():  # renderer unavailable -> inline PDF fallback
        return FileResponse(pdf_path, media_type="application/pdf")
    raise HTTPException(status_code=404, detail="Preview not found.")


@ingest.get(
    "/page/{upload_id}/{page_number}",
    dependencies=[Depends(require_role(*AUTHENTICATED))],  # review workbench page view
)
def page_image(upload_id: str, page_number: int) -> FileResponse:
    """Serve one source page at FULL resolution (review workbench, E-1).

    Rendered on demand at ``_PAGE_RENDER_SCALE`` with no thumbnail downsizing —
    the reviewer must be able to read the page — then cached as ``page-{n}.png``
    for subsequent requests. Renders from ``original.pdf`` at request time, so it
    is always full quality regardless of when the upload was made. Falls back to
    the inline PDF when no renderer is available.
    """
    directory = _upload_dir(upload_id)
    pdf_path = directory / "original.pdf"
    if not pdf_path.is_file():
        raise HTTPException(status_code=404, detail="Original file not found.")

    cached = directory / f"page-{page_number}.png"
    if cached.is_file():
        return FileResponse(cached, media_type="image/png")
    if not _CAN_RENDER:  # renderer unavailable -> inline PDF fallback
        return FileResponse(pdf_path, media_type="application/pdf")

    pdf = _pdfium.PdfDocument(str(pdf_path))
    try:
        if not 1 <= page_number <= len(pdf):
            raise HTTPException(
                status_code=404,
                detail=f"Page {page_number} is out of range (1..{len(pdf)}).",
            )
        page = pdf[page_number - 1]
        pil = page.render(scale=_PAGE_RENDER_SCALE).to_pil()
        page.close()
    finally:
        pdf.close()
    pil.save(cached, format="PNG")
    return FileResponse(cached, media_type="image/png")


@ingest.get(
    "/raw/{upload_id}",
    dependencies=[Depends(require_role(*AUTHENTICATED))],  # read-only source PDF
)
def raw_pdf(upload_id: str) -> FileResponse:
    """Serve the original uploaded PDF inline (for embedding / download)."""
    directory = _upload_dir(upload_id)
    pdf_path = directory / "original.pdf"
    if not pdf_path.is_file():
        raise HTTPException(status_code=404, detail="Original file not found.")
    return FileResponse(pdf_path, media_type="application/pdf")


@ingest.post(
    "/confirm/{upload_id}",
    response_model=ConfirmResponse,
    dependencies=[Depends(require_role(Role.OPERATOR))],  # §4: Operator runs batches
)
def confirm_upload(upload_id: str) -> ConfirmResponse:
    """Confirm an upload by running the real pipeline over it (C5 Tag + C9 Audit).

    No longer a stub: this ingests the upload's ``original.pdf`` through the full
    C1..C8 pipeline (same code path as ``pageiq run``), which assembles a validated
    PageRecord per page (C5) and appends a hash-chained CLASSIFIED audit event per
    page (C9). It writes every batch artifact under ``uploads/{id}/output/`` and
    records a ``confirmed.json`` marker carrying the run summary, so the UI can show
    the upload as processed. Idempotent per upload (guarded by the upload lock).
    """
    directory = _upload_dir(upload_id)
    meta = _load_meta(upload_id)
    out_dir = directory / "output"

    with _upload_lock(upload_id):
        result = Pipeline().run(directory, out_dir)
        _export_audit_csv(out_dir)
        (directory / "confirmed.json").write_text(
            json.dumps(
                {
                    "confirmed": True,
                    "pages_processed": result.pages_processed,
                    "auto_approved": result.auto_approved,
                    "needs_review": result.needs_review,
                    "audit_chain_verified": result.audit_chain_verified,
                }
            ),
            encoding="utf-8",
        )

    return ConfirmResponse(
        upload_id=upload_id,
        file_name=meta["file_name"],
        page_count=meta["page_count"],
        saved=True,
        message=(
            f"Upload confirmed: {result.pages_processed} page(s) classified and "
            f"audited (chain verified: {result.audit_chain_verified}). "
            f"{result.auto_approved} auto-approved, {result.needs_review} to review."
        ),
    )


# Demo artifacts a pipeline run leaves under uploads/{id}/output/, exposed for
# download. Whitelist (name -> filename, media type): guards path traversal.
_ARTIFACTS: dict[str, tuple[str, str]] = {
    "records_csv": (PAGE_RECORDS_CSV, "text/csv"),
    "records_jsonl": (PAGE_RECORDS_JSONL, "application/x-ndjson"),
    "rollup_csv": (ROLLUP_CSV, "text/csv"),
    "rollup_jsonl": (ROLLUP_JSONL, "application/x-ndjson"),
    "review_queue": (REVIEW_QUEUE_JSONL, "application/x-ndjson"),
    "corrections": ("corrections.csv", "text/csv"),
    "ingest_errors": (INGEST_ERRORS_JSON, "application/json"),
    "audit_csv": ("audit.csv", "text/csv"),
    "audit_db": (AUDIT_DB, "application/octet-stream"),
}


def _artifact_urls(upload_id: str, out_dir: Path) -> dict[str, str]:
    """Download URLs for every whitelisted artifact that exists on disk."""
    return {
        name: f"/api/ingest/output/{upload_id}/{name}"
        for name, (filename, _media) in _ARTIFACTS.items()
        if (out_dir / filename).is_file()
    }


def _export_audit_csv(out_dir: Path) -> None:
    """(Re-)export the audit trail as CSV for a human-readable download (E-3).

    Reads the run's chain from the shared store (S-3) and refreshes BOTH downloadable
    forms — the CSV a human reads and the portable ``audit.db`` an auditor verifies —
    so the two can never disagree about what the run's trail contains.
    """
    from backend.audit import open_run_audit

    writer = open_run_audit(out_dir)
    try:
        writer.export_csv(out_dir / "audit.csv")
        writer.export_to_file(out_dir / AUDIT_DB)
    finally:
        writer.close()


def _upload_pipeline_response(
    upload_id: str,
    file_name: str,
    records: list[PageRecord],
    *,
    audit_chain_verified: bool,
    out_dir: Path,
) -> UploadPipelineResponse:
    """Build the demo response from a run's (or a post-correction refresh's) records."""
    return UploadPipelineResponse(
        upload_id=upload_id,
        file_name=file_name,
        pages_processed=len(records),
        document_instances=len({r.document_instance_id for r in records}),
        auto_approved=sum(1 for r in records if r.review_status is ReviewStatus.AUTO_APPROVED),
        needs_review=sum(1 for r in records if r.review_status is ReviewStatus.NEEDS_REVIEW),
        audit_chain_verified=audit_chain_verified,
        classifier_version=records[0].classifier_version if records else "unknown",
        pages=[_record_out(r) for r in records],
        artifacts=_artifact_urls(upload_id, out_dir),
    )


def _read_job(upload_id: str) -> dict | None:
    """The persisted pipeline-job state for an upload, or ``None`` if none exists."""
    path = UPLOAD_ROOT / upload_id / _JOB_FILE
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _write_job(upload_id: str, job: dict) -> None:
    """Persist the pipeline-job state (atomic replace) so every worker reads the same."""
    directory = UPLOAD_ROOT / upload_id
    tmp = directory / (_JOB_FILE + ".tmp")
    tmp.write_text(json.dumps(job), encoding="utf-8")
    tmp.replace(directory / _JOB_FILE)


def _job_status(upload_id: str, job: dict) -> PipelineJobStatus:
    return PipelineJobStatus(
        upload_id=upload_id,
        status=job.get("status", "unknown"),
        started_at=job.get("started_at"),
        finished_at=job.get("finished_at"),
        error=job.get("error"),
        pages_done=int(job.get("pages_done", 0) or 0),
        pages_total=job.get("pages_total"),
    )


def _reconcile_interrupted_jobs() -> int:
    """Fail any pipeline job left ``queued``/``running`` by a dead process (startup).

    Pipeline runs happen on an in-process pool; if the process dies mid-run (OOM
    kill, crash, or a plain restart) its ``pipeline_job.json`` is frozen at
    ``running``/``queued`` and the client would poll it forever ("stuck at
    Preparing…"). On boot we mark such orphaned jobs ``failed`` so the UI surfaces a
    clear error and the operator can re-run, instead of an upload that never resolves.
    Best-effort: this must never raise into startup.
    """
    reset = 0
    try:
        upload_dirs = list(UPLOAD_ROOT.iterdir()) if UPLOAD_ROOT.is_dir() else []
    except OSError:
        return 0
    for directory in upload_dirs:
        if not directory.is_dir():
            continue
        upload_id = directory.name
        job = _read_job(upload_id)
        if not job or job.get("status") not in {"queued", "running"}:
            continue
        job.update(
            status="failed",
            finished_at=datetime.now(timezone.utc).isoformat(),
            error=(
                "interrupted: the server restarted while this run was in progress "
                "— re-run the pipeline for this upload."
            ),
        )
        try:
            _write_job(upload_id, job)
            reset += 1
        except OSError:
            logger.warning(
                "startup: could not reconcile interrupted job for upload=%s",
                upload_id, exc_info=True,
            )
    if reset:
        logger.info("startup: reconciled %d interrupted pipeline job(s) to 'failed'.", reset)
    return reset


def _verify_audit_chain(out_dir: Path) -> bool:
    """Re-verify a completed run's hash-chained audit log from disk (E-3)."""
    from backend.audit import AuditWriter

    audit_path = out_dir / AUDIT_DB
    if not audit_path.is_file():
        return False
    writer = AuditWriter(audit_path)
    try:
        return writer.verify_chain()
    finally:
        writer.close()


def _run_pipeline_job(upload_id: str, file_name: str, pages_total: int | None = None) -> None:
    """Execute the FULL pipeline (C1..C8 + C9 audit) for one upload, off the request.

    Runs with NO request context — the HTTP layer already returned 202 — so any
    failure is captured in the job file for the poll to surface, never raised. The
    upload lock still serializes overlapping runs/reviews of the same upload. Page-wise
    progress (``pages_done``/``pages_total``) is written to the job file as each page is
    OCR'd/classified, so the client can show "page X of Y".

    S-1: the run executes on a pool thread, which does NOT inherit the request's
    context, so it opens its own correlation scope. Every line this job and the
    pipeline beneath it emit therefore shares one id — the whole point being that
    an operator investigating a stuck upload can pull the complete run from the
    log stream with a single query.
    """
    directory = UPLOAD_ROOT / upload_id
    out_dir = directory / "output"
    started = datetime.now(timezone.utc).isoformat()
    job = {"upload_id": upload_id, "status": "running", "started_at": started,
           "finished_at": None, "error": None, "pages_done": 0, "pages_total": pages_total}
    _write_job(upload_id, job)

    def _progress(done: int) -> None:
        # Mutate the running job in place and persist — cheap, atomic, so a poll on any
        # worker sees the latest page count. Never raises into the pipeline loop.
        job["pages_done"] = done
        # Pages still to go for this upload — the API-side queue an operator
        # watches while a slow OCR run drains.
        if pages_total:
            set_queue_depth(max(0, pages_total - done), queue="pipeline")
        try:
            _write_job(upload_id, job)
        except OSError:
            logger.debug("progress write failed for upload=%s", upload_id, exc_info=True)

    try:
        with _upload_lock(upload_id), correlation_scope(prefix="upload"):
            # file_name is deliberately NOT logged: a scanned document is often
            # named after the member it concerns, so the filename is PII-adjacent.
            # upload_id identifies the run just as well and carries nothing.
            log_event(logger, logging.INFO, "pipeline.upload.start",
                      upload_id=upload_id, pages_total=pages_total or 0)
            start = time.perf_counter()
            result = Pipeline().run(directory, out_dir, progress_callback=_progress)
            log_event(logger, logging.INFO, "pipeline.upload.done", upload_id=upload_id,
                      pages=len(result.records),
                      duration_seconds=round(time.perf_counter() - start, 3))
            _export_audit_csv(out_dir)
            set_queue_depth(0, queue="pipeline")
    except Exception as exc:  # noqa: BLE001 - any stage failure must reach the poll
        record_error("unexpected")
        set_queue_depth(0, queue="pipeline")
        log_event(logger, logging.ERROR, "pipeline.upload.failed", upload_id=upload_id,
                  error_type=type(exc).__name__, exc_info=True)
        _write_job(
            upload_id,
            {"upload_id": upload_id, "status": "failed", "started_at": started,
             "finished_at": datetime.now(timezone.utc).isoformat(),
             "error": str(exc) or exc.__class__.__name__,
             "pages_done": job.get("pages_done", 0), "pages_total": pages_total},
        )
        return
    done = len(result.records)
    _write_job(
        upload_id,
        {"upload_id": upload_id, "status": "succeeded", "started_at": started,
         "finished_at": datetime.now(timezone.utc).isoformat(), "error": None,
         "pages_done": done, "pages_total": pages_total or done},
    )


@ingest.post(
    "/pipeline/{upload_id}",
    response_model=PipelineJobStatus,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(require_role(Role.OPERATOR))],  # §4: Operator runs batches
)
def start_pipeline_on_upload(upload_id: str) -> PipelineJobStatus:
    """Start the FULL pipeline on one uploaded PDF **asynchronously** (504-avoidance).

    Ingests the upload's ``original.pdf`` through extract -> classify -> segment ->
    tag -> route, validates, and writes every artifact under ``uploads/{id}/output/``
    — the same code path as ``pageiq run``. Because a scanned/handwritten document's
    OCR/ICR can outlast a reverse proxy's gateway timeout, the run happens in the
    background: this returns 202 with the job status immediately. Poll
    ``GET /pipeline/{id}/status`` and fetch ``GET /pipeline/{id}/result`` on success.

    Idempotent: if a run is already queued or in-flight for this upload, the existing
    job status is returned rather than starting a second run.
    """
    meta = _load_meta(upload_id)  # 404s an unknown/malformed upload before enqueuing
    pages_total = meta.get("page_count")

    existing = _read_job(upload_id)
    if existing and existing.get("status") in {"queued", "running"}:
        return _job_status(upload_id, existing)

    queued = {"upload_id": upload_id, "status": "queued", "started_at": None,
              "finished_at": None, "error": None, "pages_done": 0, "pages_total": pages_total}
    _write_job(upload_id, queued)
    if _PIPELINE_SYNC:
        # inline: run completes before we return (deterministic under tests)
        _run_pipeline_job(upload_id, meta["file_name"], pages_total)
        return _job_status(upload_id, _read_job(upload_id) or queued)
    _PIPELINE_POOL.submit(_run_pipeline_job, upload_id, meta["file_name"], pages_total)
    return _job_status(upload_id, queued)


@ingest.get(
    "/pipeline/{upload_id}/status",
    response_model=PipelineJobStatus,
    dependencies=[Depends(require_role(*AUTHENTICATED))],  # any signed-in user may poll
)
def pipeline_status(upload_id: str) -> PipelineJobStatus:
    """The current state of the (possibly still-running) pipeline job for an upload."""
    _upload_dir(upload_id)  # 404 unknown/malformed id
    job = _read_job(upload_id)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No pipeline run has been started for this upload.",
        )
    return _job_status(upload_id, job)


@ingest.get(
    "/pipeline/{upload_id}/result",
    response_model=UploadPipelineResponse,
    dependencies=[Depends(require_role(*AUTHENTICATED))],  # read-only run results
)
def pipeline_result(upload_id: str) -> UploadPipelineResponse:
    """The tagged results of a COMPLETED pipeline run, rebuilt from disk.

    Companion to the async POST: once ``.../status`` reports ``succeeded`` the client
    fetches the same :class:`UploadPipelineResponse` the old synchronous endpoint
    returned — the per-page records (PII omitted) plus artifact URLs, loaded from the
    run's ``page_records.jsonl`` with the audit chain re-verified. 409 while a run is
    still in progress; 400 if it failed; 404 if none has run.
    """
    meta = _load_meta(upload_id)
    out_dir = _upload_dir(upload_id) / "output"
    job = _read_job(upload_id)
    if job is not None and job.get("status") in {"queued", "running"}:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Pipeline run is still in progress — poll .../status first.",
        )
    if job is not None and job.get("status") == "failed":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=job.get("error") or "Pipeline run failed.",
        )
    records_path = out_dir / PAGE_RECORDS_JSONL
    if not records_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No pipeline results for this upload — run it first.",
        )
    records = load_records(records_path)
    return _upload_pipeline_response(
        upload_id,
        meta["file_name"],
        records,
        audit_chain_verified=_verify_audit_chain(out_dir),
        out_dir=out_dir,
    )


@ingest.post(
    "/review/{upload_id}",
    response_model=UploadPipelineResponse,
    dependencies=[Depends(require_role(Role.REVIEWER))],  # §4: Reviewer works the queue
)
def review_upload_page(
    upload_id: str,
    action: ReviewActionIn,
    actor: str = Depends(current_actor),
) -> UploadPipelineResponse:
    """Confirm or correct one page of an uploaded document's pipeline run (E-1).

    The human-in-the-loop close: persists the action as a v1 ``corrections.csv``,
    applies it via the E-1 importer (taxonomy-validated, atomic), appends the
    ``reviewed``/``corrected`` event to the run's hash-chained audit log, and
    refreshes every artifact — the response carries the updated pages, so the UI
    shows the page leaving the review queue.
    """
    directory = _upload_dir(upload_id)
    meta = _load_meta(upload_id)
    out_dir = directory / "output"

    with _upload_lock(upload_id):
        # Apply (and audit) only this action, then fold it into the accumulated
        # corrections.csv artifact — so the importer never replays prior actions
        # while corrections.csv still holds every reviewed page's disposition.
        pending_path = _write_single_correction(
            out_dir / "_pending_correction.csv", action, actor
        )
        try:
            result = apply_corrections(out_dir, pending_path, actor=actor)
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"No pipeline run found for this upload — run it first. ({exc})",
            ) from exc
        except CorrectionsError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
            ) from exc
        finally:
            # Scratch input for the importer — never an artifact. Remove it so the
            # only CSV left in the output dir is the accumulated corrections.csv.
            pending_path.unlink(missing_ok=True)
        _accumulate_correction(out_dir / "corrections.csv", action, actor)
        _export_audit_csv(out_dir)  # include the new review event in the CSV download

    return _upload_pipeline_response(
        upload_id,
        meta["file_name"],
        result.records,
        audit_chain_verified=result.audit_chain_verified,
        out_dir=out_dir,
    )


@ingest.post(
    "/review/{upload_id}/reset",
    response_model=UploadPipelineResponse,
    dependencies=[Depends(require_role(Role.REVIEWER))],  # §4: Reviewer resets a decision
)
def reset_upload_page_review(
    upload_id: str,
    reset: ReviewResetIn,
    actor: str = Depends(current_actor),
) -> UploadPipelineResponse:
    """Undo a prior review decision on one page, returning it to the queue (E-1).

    The inverse of :func:`review_upload_page`: reverts the confirm/correct/reject on
    ``reset.page_id`` (restoring the original type and re-routing the page back to
    ``needs_review``), drops the page from the accumulated ``corrections.csv``, and
    appends a ``reset`` event to the run's hash-chained audit log. Returns the
    refreshed run so the UI shows the row back under review.
    """
    directory = _upload_dir(upload_id)
    meta = _load_meta(upload_id)
    out_dir = directory / "output"

    with _upload_lock(upload_id):
        try:
            result = reset_review(out_dir, reset.page_id, reviewer_id=actor)
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"No pipeline run found for this upload — run it first. ({exc})",
            ) from exc
        except CorrectionsError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
            ) from exc
        _remove_correction(out_dir / "corrections.csv", reset.page_id)
        _export_audit_csv(out_dir)  # include the reset event in the CSV download

    return _upload_pipeline_response(
        upload_id,
        meta["file_name"],
        result.records,
        audit_chain_verified=result.audit_chain_verified,
        out_dir=out_dir,
    )


@ingest.get(
    "/output/{upload_id}/{artifact}",
    dependencies=[Depends(require_role(*AUTHENTICATED))],  # read-only results/exports
)
def download_artifact(upload_id: str, artifact: str) -> FileResponse:
    """Serve one artifact written by the pipeline run (whitelisted)."""
    directory = _upload_dir(upload_id)
    entry = _ARTIFACTS.get(artifact)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"Unknown artifact {artifact!r}.")
    filename, media_type = entry
    path = directory / "output" / filename
    if not path.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"Artifact {artifact!r} not found — run the pipeline on this upload first.",
        )
    return FileResponse(path, media_type=media_type, filename=filename)


# --------------------------------------------------------------------------- #
# N-COMBINED-2 — End-State Delivery over HTTP: completion view drill-down (N-5),
# package build, and direct hand-off (N-6). All keyed by upload_id so they compose
# with the per-upload lock and the uploads/{id}/output/ layout.
# --------------------------------------------------------------------------- #
DELIVERY_STATUS_JSON = "delivery_status.json"


def _reconciliation_out(report) -> ReconciliationOut:
    """ReconciliationReport -> wire (drops the offending-id lists' internals to lists)."""
    data = report.to_dict()
    return ReconciliationOut(**{k: data[k] for k in ReconciliationOut.model_fields})


def _build_run_package(upload_dir: Path, out_dir: Path, settings):
    """Build the delivery package for one upload's run (N-COMBINED-2 T1).

    Builds directly from the run's ``page_records.jsonl`` and the single uploaded
    ``original.pdf`` (locators via ``iter_pages`` — NOT ``build_package_from_run``,
    whose recursive re-ingest of the upload dir would pick up the package's own
    output PDFs on a re-run and misalign). Reconciles before writing (raises
    ``ReconciliationError`` loudly on any mismatch). The package dir is rebuilt from
    scratch each call so regeneration is clean and idempotent.
    """
    from backend.delivery.package import build_package, instances_from_records
    from backend.ingest import iter_pages

    records = load_records(out_dir / PAGE_RECORDS_JSONL)
    if not records:
        raise FileNotFoundError(
            "no classified records for this upload — run the pipeline first."
        )
    locators = list(iter_pages(upload_dir / "original.pdf"))
    instances = instances_from_records(records)
    pkg_dir = out_dir / "package"
    if pkg_dir.exists():
        shutil.rmtree(pkg_dir, ignore_errors=True)
    # run_timestamp defaults to the records' frozen classified_at (§0.5/§0.7).
    return build_package(
        records, instances, locators, pkg_dir, config=settings.delivery
    )


def _package_out(upload_id: str, result) -> PackageOut:
    return PackageOut(
        upload_id=upload_id,
        document_count=result.document_count,
        pages_packaged=result.pages_packaged,
        held_count=result.split.held_count,
        pages_dropped=result.split.pages_dropped,
        package_format=result.package_format,
        reconciliation=_reconciliation_out(result.reconciliation),
    )


@ingest.post(
    "/package/{upload_id}",
    response_model=PackageOut,
    dependencies=[Depends(require_role(Role.OPERATOR))],  # §4: Operator delivers batches
)
def build_upload_package(upload_id: str) -> PackageOut:
    """Build the repository-ready delivery package for an upload's run (N-6 / T1).

    Splits the run's instances into byte-preserved PDFs, files them by convention,
    writes ``manifest.csv``/``manifest.jsonl``/``reconciliation.json`` under
    ``output/package``, and returns the summary + reconciliation certificate. A
    reconciliation mismatch fails loudly (400) rather than shipping a silent
    shortfall (AC6). Idempotent — safe to re-run over the same output dir.
    """
    directory = _upload_dir(upload_id)
    out_dir = directory / "output"
    settings = load_settings()
    with _upload_lock(upload_id):
        try:
            result = _build_run_package(directory, out_dir, settings)
        except ReconciliationError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except (ConfigError, ValueError) as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return _package_out(upload_id, result)


@ingest.get(
    "/document/{upload_id}/{instance_id}",
    dependencies=[Depends(require_role(*AUTHENTICATED))],  # read-only: one split document
)
def download_document(upload_id: str, instance_id: str) -> StreamingResponse:
    """Stream one document instance as a byte-preserved standalone PDF (Document view).

    Reuses the delivery splitter (:class:`~backend.delivery.split.BlobSplitter`) so a
    single-document download is byte-for-byte the same PDF that document would occupy
    in the delivery package — its original pages copied unmodified, separators dropped
    per ``delivery.drop_separators``. Held (still-needs-review) instances are served
    too, so the button works before a run is fully reviewed. 404 if the run, the
    instance, or (after separator drops) any page for it is missing.
    """
    from backend.delivery.package import instances_from_records
    from backend.delivery.split import BlobSplitter
    from backend.ingest import iter_pages

    directory = _upload_dir(upload_id)
    out_dir = directory / "output"
    try:
        records = load_records(out_dir / PAGE_RECORDS_JSONL)
    except FileNotFoundError:
        records = []
    if not records:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No pipeline run found for this upload — run it first.",
        )
    instances = [
        inst for inst in instances_from_records(records) if inst.instance_id == instance_id
    ]
    if not instances:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No document {instance_id!r} in this run.",
        )

    settings = load_settings()
    locators = list(iter_pages(directory / "original.pdf"))
    split = BlobSplitter(config=settings.delivery).split(instances, locators, records)
    # A held (needs_review) instance lives in held_documents under the "hold" policy;
    # search both so the download works regardless of review state.
    document = next(
        (d for d in [*split.documents, *split.held_documents] if d.instance_id == instance_id),
        None,
    )
    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=(
                f"Document {instance_id!r} has no deliverable pages "
                "(every page was a dropped separator/blank)."
            ),
        )

    filename = _document_filename(document)
    return StreamingResponse(
        io.BytesIO(document.pdf_bytes),
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


def _document_filename(document) -> str:
    """A safe, human filename for a downloaded document PDF (ASCII, no path chars)."""
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", document.document_type or "document").strip("_")
    return f"{stem or 'document'}.pdf"


def _page_ids_for(records: list[PageRecord], *, page_id: str | None, instance_id: str | None):
    """Resolve the page ids a drill-down covers: one page, or all pages of a document."""
    if page_id is not None:
        return [page_id]
    return [
        f"{r.source_file_id}#p{r.source_page_number}"
        for r in records
        if r.document_instance_id == instance_id
    ]


@ingest.get(
    "/audit/{upload_id}",
    response_model=AuditTrailOut,
    # Read-only audit view. Same access as the audit.csv/audit.db downloads
    # (download_artifact uses AUTHENTICATED): any signed-in user may read the trail;
    # Admin/Auditor/Reviewer/Operator all see the dashboard drill-down.
    dependencies=[Depends(require_role(*AUTHENTICATED))],
)
def upload_audit_trail(
    upload_id: str,
    page_id: str | None = None,
    instance_id: str | None = None,
) -> AuditTrailOut:
    """A document's (or page's) audit trail from the run's audit.db (N-5, AC3).

    Pass ``page_id`` for one page or ``instance_id`` for a whole document (all its
    pages' events, merged in log order). Wraps the E-3 hash-chained audit query; the
    chain internals stay in the downloadable audit.db.
    """
    from backend.audit import open_run_audit

    if page_id is None and instance_id is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Provide a page_id or an instance_id to drill down.",
        )
    directory = _upload_dir(upload_id)
    out_dir = directory / "output"
    records_path = out_dir / PAGE_RECORDS_JSONL
    records = load_records(records_path) if records_path.is_file() else []
    page_ids = _page_ids_for(records, page_id=page_id, instance_id=instance_id)

    # S-3: the trail is read from the shared store, not from the run's audit.db
    # file. The file is a derived copy, so reading it here would let a stale export
    # answer a question the system of record answers differently.
    writer = open_run_audit(out_dir)
    try:
        if writer.count() == 0:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="No audit log for this upload — run the pipeline first.",
            )
        entries = [rec for pid in page_ids for rec in writer.query(page_id=pid)]
    finally:
        writer.close()
    entries.sort(key=lambda r: r.log_id)
    return AuditTrailOut(
        page_ids=page_ids,
        entries=[
            AuditRecordOut(
                log_id=r.log_id,
                timestamp=r.timestamp,
                action=r.action,
                page_id=r.page_id,
                actor_id=r.actor_id,
                before_value=r.before_value,
                after_value=r.after_value,
                confidence=r.confidence,
                outcome=r.outcome,
            )
            for r in entries
        ],
    )


def _write_delivery_status(out_dir: Path, upload_id: str, result_dict: dict) -> None:
    """Persist the last hand-off outcome so the panel survives a reload (§0.2)."""
    payload = {"upload_id": upload_id, "attempted": True, **result_dict}
    (out_dir / DELIVERY_STATUS_JSON).write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )


def _audit_handoff(out_dir: Path, *, action: AuditAction, actor: str, destination: str,
                   run_timestamp, outcome: str) -> None:
    """Append a batch-scoped hand-off event to the run's hash-chained audit log (§0.7).

    Stamped with the run's FROZEN ``run_timestamp`` (never now()); not page-scoped, so
    ``source_file_id``/``source_page_number`` are None and ``page_id`` is NULL.
    """
    from backend.audit import open_run_audit

    writer = open_run_audit(out_dir)
    try:
        writer.append(
            AuditEvent(
                timestamp=run_timestamp,
                source_file_id=None,
                source_page_number=None,
                action=action,
                from_value=None,
                to_value=destination,
                actor=actor,
                confidence=None,
                outcome=outcome,
            )
        )
        # Keep the downloadable copy current with the chain it copies (S-3).
        writer.export_to_file(out_dir / AUDIT_DB)
    finally:
        writer.close()


@ingest.post(
    "/handoff/{upload_id}",
    response_model=HandoffOut,
    dependencies=[Depends(require_role(Role.OPERATOR))],  # §4: Operator delivers batches
)
def handoff_upload(upload_id: str, actor: str = Depends(current_actor)) -> HandoffOut:
    """Deliver an upload's package to the client's ingestion (N-6 / T4).

    Builds the package if needed (reconciling first), delivers it via the configured
    connector to a per-run subfolder of the allowlisted destination, logs a
    ``delivered``/``delivery_failed`` event to the run's audit log (stamped with the
    frozen run timestamp, session actor), and persists ``delivery_status.json`` so a
    reload still shows the outcome. A reconciliation mismatch or a disallowed
    destination is recorded as a FAILED delivery — no package reaches the client
    (AC5/AC7).
    """
    from backend.delivery import handoff as handoff_mod

    directory = _upload_dir(upload_id)
    out_dir = directory / "output"
    settings = load_settings()
    hconf = settings.delivery.handoff
    # Per-run subfolder under the allowlisted base, so concurrent uploads never
    # collide (the base stays the allowlisted destination — the subfolder is under it).
    destination = Path(hconf.destination) / upload_id

    with _upload_lock(upload_id):
        try:
            result = _build_run_package(directory, out_dir, settings)
            records = load_records(out_dir / PAGE_RECORDS_JSONL)
            run_ts = records[0].classified_at if records else None
            handoff_result = handoff_mod.deliver(
                result, hconf, run_timestamp=run_ts, destination=destination
            )
        except (ReconciliationError, HandoffError) as exc:
            # AC5/AC7 — a refused hand-off is a recorded FAILURE, shown and audited.
            records = load_records(out_dir / PAGE_RECORDS_JSONL)
            run_ts = records[0].classified_at if records else None
            recon = getattr(exc, "report", None)
            failed = {
                "success": False,
                "connector": hconf.connector,
                "destination": str(destination),
                "run_timestamp": run_ts.isoformat() if run_ts is not None else None,
                "delivered_files": 0,
                "message": str(exc),
                "reconciliation": recon.to_dict() if recon is not None else {},
            }
            _write_delivery_status(out_dir, upload_id, failed)
            if (out_dir / AUDIT_DB).is_file() and run_ts is not None:
                _audit_handoff(
                    out_dir, action=AuditAction.DELIVERY_FAILED, actor=actor,
                    destination=str(destination), run_timestamp=run_ts, outcome="failed",
                )
                _export_audit_csv(out_dir)
            return _handoff_out(upload_id, failed)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

        status_dict = handoff_result.to_dict()
        _write_delivery_status(out_dir, upload_id, status_dict)
        _audit_handoff(
            out_dir, action=AuditAction.DELIVERED, actor=actor,
            destination=handoff_result.destination, run_timestamp=run_ts, outcome="success",
        )
        _export_audit_csv(out_dir)

    return _handoff_out(upload_id, status_dict)


@ingest.get(
    "/handoff/{upload_id}",
    response_model=HandoffOut,
    dependencies=[Depends(require_role(*AUTHENTICATED))],  # read-only last outcome
)
def handoff_status(upload_id: str) -> HandoffOut:
    """The persisted last hand-off outcome for this upload (N-6 / T4).

    Reads ``delivery_status.json``; returns ``attempted=False`` when no hand-off has
    run yet, so the panel can rehydrate the last delivery after a reload.
    """
    directory = _upload_dir(upload_id)
    status_path = directory / "output" / DELIVERY_STATUS_JSON
    if not status_path.is_file():
        return HandoffOut(upload_id=upload_id, attempted=False)
    data = json.loads(status_path.read_text(encoding="utf-8"))
    return _handoff_out(upload_id, data)


def _handoff_out(upload_id: str, data: dict) -> HandoffOut:
    """Build a HandoffOut from a status dict (from deliver() or delivery_status.json)."""
    recon = data.get("reconciliation") or None
    recon_out = (
        ReconciliationOut(**{k: recon[k] for k in ReconciliationOut.model_fields if k in recon})
        if recon
        else None
    )
    return HandoffOut(
        upload_id=upload_id,
        attempted=bool(data.get("attempted", True)),
        success=bool(data.get("success", False)),
        connector=data.get("connector", ""),
        destination=data.get("destination", ""),
        run_timestamp=data.get("run_timestamp"),
        delivered_files=int(data.get("delivered_files", 0)),
        message=data.get("message", ""),
        reconciliation=recon_out,
    )


@asynccontextmanager
@api.post("/split")
async def split_document(file: UploadFile = File(...)) -> StreamingResponse:
    """F-4: split one uploaded PDF blob into one PDF per detected document.

    Streams the upload to a temp working dir, runs C1..C4 (ingest -> extract ->
    classify -> segment) via the configured classifier (CLASSIFIER_IMPL), writes
    each document instance to a PDF with its original pages **unmodified**, and
    returns a ZIP of those PDFs. A JSON manifest (per-document type + source page
    numbers + any skipped pages) is returned in the ``X-Split-Manifest`` response
    header so a client gets both the files and the structured result in one call.

    The temp working dir is always removed before responding — nothing client is
    persisted server-side. A blob that cannot be read as a PDF returns 400.
    """
    # Local imports: keep module import light and avoid a cycle with backend.split.
    from backend.ingest import CorruptPDFError
    from backend.split import split_blob

    work_id = uuid.uuid4().hex
    work_dir = UPLOAD_ROOT / f"split-{work_id}"
    in_dir = work_dir / "in"
    out_dir = work_dir / "out"
    in_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    blob_path = in_dir / "blob.pdf"

    try:
        # Stream to disk in chunks so a large upload never lands in memory whole.
        with blob_path.open("wb") as fh:
            while chunk := await file.read(_CHUNK):
                fh.write(chunk)
        await file.close()

        try:
            result = split_blob(blob_path, out_dir)
        except (CorruptPDFError, FileNotFoundError) as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Could not split the uploaded file as a PDF: {exc}",
            ) from exc

        # Zip the per-document PDFs into an in-memory buffer (the outputs are small
        # relative to the source; a 1000-page blob yields a handful of documents).
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
            for doc in result.documents:
                zf.write(doc.path, arcname=doc.path.name)
        buffer.seek(0)

        manifest = json.dumps(
            {
                "source_file_name": Path(file.filename or "blob.pdf").name,
                "document_count": result.document_count,
                "pages_written": result.pages_written,
                "documents": [
                    {
                        "file_name": doc.path.name,
                        "document_type": doc.document_type,
                        "document_family": doc.document_family,
                        "page_count": doc.page_count,
                        "source_page_numbers": doc.source_page_numbers,
                        "boundary_reason": doc.boundary_reason,
                    }
                    for doc in result.documents
                ],
                "skipped_pages": result.skipped_pages,
            },
            separators=(",", ":"),
        )
        return StreamingResponse(
            io.BytesIO(buffer.getvalue()),
            media_type="application/zip",
            headers={
                "Content-Disposition": 'attachment; filename="split_documents.zip"',
                "X-Split-Manifest": manifest,
            },
        )
    finally:
        # Never persist the client's document (02 §2.5): remove the temp workspace.
        shutil.rmtree(work_dir, ignore_errors=True)


def _warm_handwriting_engine(settings) -> None:
    """Preload the handwriting OCR model at startup, off the request path.

    A fresh TrocrEngine is built per pipeline run, and it loaded the model lazily —
    so the first handwritten upload paid the whole torch import + weights load inside
    its run. That latency/memory spike is what killed the worker (502) or timed out the
    proxy (504) before the pipeline went async. This warms the process-wide model cache
    once at boot, on a background thread so startup is never blocked. No-op unless a
    TrOCR handwriting engine is actually configured + available; disable with
    ``DOCSORT_WARM_HTR=0``.
    """
    if os.environ.get("DOCSORT_WARM_HTR", "1").strip().lower() in {"0", "false", "no"}:
        return
    try:
        from backend.ocr import build_handwriting_engine  # local: avoid cost/cycle

        engine = build_handwriting_engine(settings.extract)
    except Exception:  # noqa: BLE001 - warm-up setup must never break boot
        return
    if engine is None or not hasattr(engine, "warmup"):
        return  # Tesseract-only (the default): nothing heavy to preload

    def _run() -> None:
        try:
            if engine.warmup():
                logger.info("handwriting OCR model warmed at startup.")
        except Exception:  # noqa: BLE001 - best-effort; the lazy load still works
            logger.warning("handwriting OCR warm-up failed; will load lazily.", exc_info=True)

    threading.Thread(target=_run, name="htr-warmup", daemon=True).start()


async def _lifespan(app: FastAPI):
    """Fail-fast (B-2 + G-4): load + validate ALL config at server startup.

    A malformed taxonomy raises ``TaxonomyConfigError`` and invalid settings raise
    ``SettingsConfigError`` (both ``ConfigError``) here, aborting boot rather than
    serving "healthy" and mis-behaving later. ``load_settings`` validates the whole
    settings document with Pydantic and reports EVERY invalid field at once (G-4
    Task 3). Running this in the lifespan (not at module import) means merely
    *importing* ``backend.api.app`` — e.g. during test collection or schema tooling
    — does not touch the config; the check fires when the ASGI server actually
    starts the app (and inside a ``TestClient`` context). The validated taxonomy and
    settings are stashed on ``app.state`` so handlers reuse them.
    """
    app.state.taxonomy = TaxonomyLoader().load()
    app.state.settings = load_settings()
    # S-1: now that config is validated, switch logging to the deployment's
    # configured format/redaction. Until this line the import-time JSON+scrubbing
    # defaults are in force, so the boot window is never unscrubbed.
    _apply_log_settings(app.state.settings)
    _reconcile_interrupted_jobs()  # fail jobs orphaned by a previous crash/restart
    _sweep_expired_sessions()  # reclaim session rows left by idle/killed clients
    _warm_handwriting_engine(app.state.settings)
    yield


def _sweep_expired_sessions() -> None:
    """Delete session rows whose idle timeout has passed (startup housekeeping).

    Expired sessions are already rejected at request time, so this changes no access
    decision — it stops the table growing without bound. Every sign-in inserts a row
    and only an explicit sign-out removes one, so the sessions a user abandons by
    closing the browser accumulate forever.

    Startup is the right hook for the same reason
    :func:`_reconcile_interrupted_jobs` runs here: it needs no scheduler, and a
    long-running server that never restarts is not the case that accumulates rows
    fastest — restarts are.

    Failures are swallowed and logged. Housekeeping must never prevent the app from
    serving: if the database is briefly unreachable at boot, the right outcome is a
    running app with stale session rows, not a refusal to start.
    """
    # Imported here rather than at module scope: backend.auth.session imports from
    # this module's package, so a top-level import would be circular.
    from backend.auth.session import resolve_user_store

    try:
        removed = resolve_user_store().delete_expired_sessions()
        if removed:
            log_event(
                logger, logging.INFO, "auth.sessions.swept", count=removed
            )
    except Exception:  # noqa: BLE001 - housekeeping must not block startup
        logger.warning(
            "could not sweep expired sessions at startup; continuing.", exc_info=True
        )


def _database_unavailable_handler(request, exc: OperationalError) -> JSONResponse:
    """Turn a database-connectivity failure into **503**, never a bare 500.

    ``OperationalError`` is the driver's "could not talk to the database" class:
    the server is down, the host is unreachable, credentials are refused, or the
    pool timed out. None of those are the *request's* fault, so 500 ("the app
    broke") is the wrong answer — 503 with ``Retry-After`` tells a caller, a load
    balancer, and a monitor the truth: the dependency is unavailable, try again.

    Why this matters beyond correctness: a bare 500 is indistinguishable from an
    application bug, so an operator sees "the app is broken" when the real fault is
    a misconfigured ``DATABASE_URL`` or a stopped server. The distinction is the
    difference between debugging the wrong system and reading one log line.

    The response body deliberately carries **no** driver text: an
    ``OperationalError`` message can embed the host, port, and username from the
    connection string, and this endpoint is reachable pre-authentication. Operators
    get the detail in the server log (with the correlation id); clients get a
    stable, non-leaking shape.
    """
    correlation_id = current_correlation_id()
    record_error("database")
    # Field names come from the PII-safe allowlist (backend.observability.redact):
    # `reason` carries the path, matching how CorrelationIdMiddleware logs it. The
    # driver's message is deliberately NOT a field — it embeds the host, port, and
    # username from the connection string. The traceback (exc_info) carries the
    # detail an operator needs, and goes only to the server log.
    log_event(
        logger,
        logging.ERROR,
        "api.database_unavailable",
        exc_info=exc,
        method=request.method,
        reason=request.url.path,
        http_status=status.HTTP_503_SERVICE_UNAVAILABLE,
    )
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content={
            "detail": "The database is currently unavailable. Please try again shortly.",
            "correlation_id": correlation_id,
        },
        headers={"Retry-After": "10"},
    )


def create_app() -> FastAPI:
    _configure_logging()
    app = FastAPI(
        title="PageIQ API",
        version=__version__,
        description="Backend for the PageIQ page-level document classification pipeline "
        "and review workbench.",
        lifespan=_lifespan,
    )
    # Epic M (T1) — sign the session cookie. Added before CORS so the session is
    # available to every downstream handler/dependency. The cookie carries only a
    # signed, opaque session id; identity/role live server-side in the user store.
    app.add_middleware(
        SessionMiddleware,
        secret_key=_session_secret(),
        session_cookie="docsort_session",
        same_site="lax",
        # Mark the cookie Secure (never sent over plain http) in a real deployment,
        # which is always behind TLS at docsort.dwpglobalcorp.com; dev/test run over
        # http, where a Secure cookie would never be stored. Keyed off DOCSORT_ENV,
        # the same production switch that gates the session-secret fail-fast.
        https_only=_is_production(),
    )
    # allow_credentials=True is required so the browser sends the session cookie on
    # cross-origin requests from the Vite dev server (M/T1). It is compatible with
    # an explicit origin list (a wildcard origin would not be) — which is why the
    # list must never fall back to localhost in production: see _cors_origins().
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_cors_origins(),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        # Response headers are hidden from JS on a cross-origin request unless
        # explicitly exposed. Without this the correlation id reaches the browser
        # but is unreadable, so a failure in the UI cannot be tied to the server
        # log line that explains it — which is the whole point of having one.
        expose_headers=["x-correlation-id"],
    )
    # S-1 — bind a correlation id for every request. Added LAST so it wraps the
    # others and runs FIRST on the way in (Starlette applies middleware in
    # reverse registration order), which means session and CORS log lines already
    # carry the id.
    app.add_middleware(CorrelationIdMiddleware)
    # A database outage is a 503 (dependency down), not a 500 (app bug). Registered
    # for the driver's connectivity error class so every route — including the
    # pre-auth login endpoint — reports it the same way.
    app.add_exception_handler(OperationalError, _database_unavailable_handler)
    app.include_router(auth_router)
    app.include_router(admin_router)
    app.include_router(api)
    app.include_router(ingest)
    # S-1 — /health and /metrics at the ROOT, unauthenticated: the callers are a
    # load balancer and a Prometheus scraper, neither of which holds a session.
    app.include_router(ops_router)
    UPLOAD_ROOT.mkdir(parents=True, exist_ok=True)
    return app


app = create_app()
