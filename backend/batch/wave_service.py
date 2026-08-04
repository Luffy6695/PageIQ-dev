"""Wave operations — the verbs behind ``docsort-batch wave …`` (O-4).

:mod:`backend.batch.waves` owns wave *state* (the tables, the status machine, the
stored accounting). This module owns the *operations* an operator performs on a
wave, each of which composes several subsystems: scanning blobs, driving the batch
coordinator, writing audit entries, and reclaiming disk.

Keeping them apart matters for one concrete reason: ``WaveStore`` must stay cheap
to construct and free of pipeline imports, because ``wave status`` and the read API
touch it on every request and must not pay for loading OCR models or the
classifier. The service layer is where the expensive collaborators live.
"""
from __future__ import annotations

import logging
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path

from backend.batch.config import BatchConfig, load_batch_config
from backend.batch.store import CheckpointStore
from backend.batch.waves import WaveBlob, WaveError, WaveState, WaveStatus, WaveStore
from backend.models import AuditAction, AuditEvent

logger = logging.getLogger(__name__)

#: Artifacts that must SURVIVE `wave archive` (AC-O4-6). Archiving reclaims bulk
#: storage — page images, split PDFs, the packaged tree — but the evidence that the
#: wave was processed correctly is permanent. An auditor asking "what did wave 7
#: deliver, and did it reconcile?" must get an answer years after the bulk is gone.
RETAINED_ARTIFACTS = (
    "manifest.json",
    "reconciliation.json",
    "audit.db",
    "audit_log.csv",
    "score_report.json",
    "score_report.txt",
)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _audit(
    action: AuditAction,
    *,
    actor: str,
    wave_id: str,
    from_value: str | None = None,
    outcome: str | None = None,
) -> None:
    """Write one wave-scoped audit entry. Best-effort: never blocks the operation.

    A wave action that succeeded but could not be audited must still be reported as
    succeeded — silently rolling back real work because the audit sink was
    unavailable would be the worse failure. The warning is the signal.
    """
    try:
        from backend.audit import get_audit_writer

        get_audit_writer().append(
            AuditEvent(
                timestamp=_now(),
                # Wave-scoped, not page-scoped: both page fields are None so the
                # stored page_id is NULL — the same shape access and run-resume
                # events use.
                source_file_id=None,
                source_page_number=None,
                action=action,
                from_value=from_value,
                to_value=wave_id,
                actor=actor,
                confidence=None,
                outcome=outcome,
            )
        )
    except Exception as exc:  # noqa: BLE001 - auditing must not fail the operation
        logger.warning("wave: could not write audit entry for %s (%s)", action, exc)


def scan_blobs(input_dir: Path | str, wave_id: str) -> list[WaveBlob]:
    """Enumerate the readable PDF blobs under ``input_dir`` with their page counts.

    Two kinds of input problem are handled here rather than allowed to abort a
    wave, because both are ordinary in real archives:

    * **Unreadable / corrupt blobs** are skipped with a warning — the same posture
      as C1 ingest and the coordinator's own scan. A wave that cannot enrol because
      of one bad file is a wave an operator cannot start.
    * **Byte-identical duplicates** (the same document delivered twice, under two
      names) collapse to ONE enrolled blob. ``source_file_id`` is the SHA-256 of
      the file bytes, so duplicates share an id — and the pipeline will produce a
      single ``page_id`` per page for them regardless (F-3 idempotency), so
      enrolling both would inflate ``pages_total`` and leave the accounting unable
      to close. The collapsed paths are logged, never silently dropped.
    """
    from backend.ingest import FolderScanner, PDFPageStreamer

    by_content: dict[str, WaveBlob] = {}
    duplicates: list[tuple[str, str]] = []
    for path in FolderScanner(input_dir).pdf_files():
        try:
            streamer = PDFPageStreamer(path)
            content_id = streamer.source_file_id
            if content_id in by_content:
                duplicates.append((path.name, by_content[content_id].source_file_name))
                continue
            by_content[content_id] = WaveBlob(
                wave_id=wave_id,
                source_file_id=content_id,
                source_file_name=path.name,
                source_file_path=str(path),
                page_count=streamer.page_count(),
                status="pending",
            )
        except Exception as exc:  # noqa: BLE001 - one bad blob must not stop enrolment
            logger.warning("wave: skipping unreadable blob %s (%s)", path, exc)

    if duplicates:
        logger.info(
            "wave: collapsed %d byte-identical duplicate blob(s) at enrolment "
            "(content-hash identical, so the pipeline would process them once "
            "anyway): %s",
            len(duplicates),
            ", ".join(f"{dup} == {kept}" for dup, kept in duplicates[:10]),
        )
    return list(by_content.values())


def create_wave(
    store: WaveStore,
    name: str,
    input_dir: Path | str,
    *,
    wave_id: str | None = None,
    actor: str = "system",
) -> WaveState:
    """Define a wave over ``input_dir`` and enrol its blobs (AC-O4-1)."""
    input_path = Path(input_dir)
    if not input_path.is_dir():
        raise FileNotFoundError(f"Input directory not found: {input_path}")
    wave_id = wave_id or uuid.uuid4().hex
    blobs = scan_blobs(input_path, wave_id)
    if not blobs:
        raise WaveError(
            f"no readable PDF blobs under {input_path} — a wave with nothing to "
            "process would report success without doing anything"
        )
    state = store.create(
        wave_id,
        name,
        blobs=blobs,
        source_dir=str(input_path),
        created_by=actor,
    )
    _audit(
        AuditAction.WAVE_CREATED,
        actor=actor,
        wave_id=wave_id,
        from_value=name,
        outcome=f"{len(blobs)} blob(s), {state.pages_total} page(s)",
    )
    logger.info(
        "wave.created wave_id=%s name=%s blobs=%d pages=%d",
        wave_id, name, len(blobs), state.pages_total,
    )
    return state


def start_wave(
    wave_store: WaveStore,
    checkpoint_store: CheckpointStore,
    wave_id: str,
    *,
    config: BatchConfig | None = None,
    run_id: str | None = None,
    actor: str = "system",
    run_timestamp: datetime | None = None,
):
    """Run a wave's blobs through the parallel pipeline and update its accounting.

    Transitions ``queued -> processing`` first, so a wave that dies mid-run is
    visibly in-flight rather than still looking queued.

    **The run is bound to the wave inside the transaction that creates the run
    row** (``coordinator.start(wave_id=…)``), not by a follow-up ``UPDATE``. That
    distinction is the whole point: a ``SIGKILL`` — the ordinary way a long archive
    run ends — skips every ``finally`` block, so an attach-afterwards would leave
    the run unattached and the wave reporting zero progress for pages it had
    demonstrably processed. Binding at creation means an interrupted run is always
    attributable, which is what lets ``wave status`` keep closing its accounting
    across an interrupt and a resume.
    """
    from backend.batch.coordinator import BatchCoordinator

    state = wave_store.require(wave_id)
    if state.status == WaveStatus.QUEUED.value:
        state = transition_wave(
            wave_store, wave_id, WaveStatus.PROCESSING, actor=actor
        )
        _audit(AuditAction.WAVE_STARTED, actor=actor, wave_id=wave_id)
    elif state.status != WaveStatus.PROCESSING.value:
        raise WaveError(
            f"wave {wave_id!r} is {state.status}; only a queued or processing wave "
            "can be started"
        )

    run_id = run_id or uuid.uuid4().hex
    coordinator = BatchCoordinator(checkpoint_store, config=config or load_batch_config())
    summary = coordinator.start(
        run_id,
        state.source_dir or "",
        batch_id=wave_id,
        wave_id=wave_id,
        run_timestamp=run_timestamp,
    )
    wave_store.refresh_accounting(wave_id)
    return summary


def transition_wave(
    store: WaveStore,
    wave_id: str,
    target: WaveStatus,
    *,
    actor: str = "system",
) -> WaveState:
    """Move a wave through its lifecycle, refreshing accounting and auditing it."""
    before = store.require(wave_id)
    state = store.transition(wave_id, target)
    if before.status != state.status:
        _audit(
            AuditAction.WAVE_STATUS_CHANGED,
            actor=actor,
            wave_id=wave_id,
            from_value=before.status,
            outcome=state.status,
        )
        logger.info(
            "wave.status wave_id=%s %s -> %s", wave_id, before.status, state.status
        )
    return state


def archive_wave(
    store: WaveStore,
    wave_id: str,
    *,
    run_dir: Path | str | None = None,
    actor: str = "system",
    dry_run: bool = False,
) -> tuple[WaveState, list[Path], int]:
    """Reclaim a packaged wave's bulk artifacts, retaining all evidence (AC-O4-6).

    Returns ``(state, removed_paths, reclaimed_bytes)``. Everything named in
    :data:`RETAINED_ARTIFACTS` survives, and so does the wave row itself — an
    archived wave still answers ``wave status`` with its full accounting, because
    "we archived it" is not the same as "we forgot it".

    ``dry_run`` reports what *would* go without touching disk, mirroring
    ``docsort retention run --dry-run``: an operator should be able to see the cost
    of an irreversible action before taking it.
    """
    state = store.require(wave_id)
    if state.status != WaveStatus.PACKAGED.value:
        raise WaveError(
            f"wave {wave_id!r} is {state.status}; only a packaged wave can be "
            "archived (legal from packaged: archived)"
        )

    root = Path(run_dir) if run_dir else _default_wave_dir(wave_id)
    removed: list[Path] = []
    reclaimed = 0
    if root.exists():
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.name in RETAINED_ARTIFACTS:
                continue
            size = path.stat().st_size
            removed.append(path)
            reclaimed += size
            if not dry_run:
                path.unlink()
        if not dry_run:
            _prune_empty_dirs(root)

    if dry_run:
        return state, removed, reclaimed

    state = transition_wave(store, wave_id, WaveStatus.ARCHIVED, actor=actor)
    state = store.record_archived(wave_id, reclaimed_bytes=reclaimed)
    _audit(
        AuditAction.WAVE_ARCHIVED,
        actor=actor,
        wave_id=wave_id,
        from_value=str(root),
        outcome=f"{len(removed)} file(s), {reclaimed} byte(s) reclaimed",
    )
    logger.info(
        "wave.archived wave_id=%s files=%d bytes=%d retained=%s",
        wave_id, len(removed), reclaimed, ",".join(RETAINED_ARTIFACTS),
    )
    return state, removed, reclaimed


def _prune_empty_dirs(root: Path) -> None:
    """Remove directories left empty by archiving; never remove ``root`` itself."""
    for path in sorted(root.rglob("*"), key=lambda p: len(p.parts), reverse=True):
        if path.is_dir() and not any(path.iterdir()):
            shutil.rmtree(path, ignore_errors=True)


def _default_wave_dir(wave_id: str) -> Path:
    """Where a wave's run artifacts live by default (``<BATCH_RUN_DIR>/<wave_id>``)."""
    return load_batch_config().run_dir / wave_id
