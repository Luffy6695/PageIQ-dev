"""C10 — Orchestration (G-1).

Run the stages in order over a batch (02 §2.2): C1 Ingest -> C2 Extract ->
C3 Classify -> C4 Segment -> C5 Tag -> C6 Route -> C8 Export, with C9 Audit
alongside. See 05_COMPONENTS.md (C10).

Acceptance (05 C10 + plan G-1):
  - One command runs a folder of PDFs through C1..C8 and writes ALL outputs:
    page records (CSV + JSONL, 04 §4.3), the review queue (02 §2.2 stage 6:
    "auto-approved set + review queue; both written"), the ingest error
    manifest, and the append-only audit log (04 §4.5).
  - Taxonomy, threshold, always-review rules, PII policy are all config.
  - Progress is reported (logging to stdout via the CLI); corrupt PDFs are
    recorded in the error manifest and never abort the batch (C1).

F-3 forward-compatibility: every record in a run shares ONE frozen
``run_timestamp`` (injectable), output filenames are fixed, and instance ids are
already deterministic (UUID5) — so re-running the same input can produce
identical output.

This module wires the stages together; it holds no stage logic of its own.
"""
from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from backend.audit import _page_id, open_run_audit
from backend.classify import DocumentClassifier, build_classifier, make_ocr_selector
from backend.config import Settings, Taxonomy, load_settings, load_taxonomy
from backend.corrections import CorrectionsStore
from backend.errors import RecordValidationError  # noqa: F401  (re-export for callers)
from backend.export import CSVExporter, JSONLExporter, export_rollup, resolve_output_dir
from backend.extract import extract_page, flag_low_quality
from backend.keyfield import KeyFieldExtractor
from backend.ocr import build_handwriting_engine, build_ocr_engine
from backend.ingest import ErrorManifest, iter_blob_dir
from backend.models import (
    AuditAction,
    AuditEvent,
    PageRecord,
    ReviewStatus,
)
from backend.observability import (
    correlation_scope,
    current_correlation_id,
    log_event,
    observe_page,
    record_error,
    set_queue_depth,
    stage_scope,
)
from backend.observability.metrics import record_run
from backend.pii import PIIExtractor
from backend.review import export_queue
from backend.route import route, route_all
from backend.segment import (
    DocumentInstance,
    SegmentationResult,
    Segmenter,
    resegment_records,
)
from backend.tag import apply_duplicate_link, build_record
from backend.validate import validate_records

logger = logging.getLogger(__name__)

# Fixed output filenames (F-3: "fixed output filenames" -> re-runs are comparable).
PAGE_RECORDS_CSV = "page_records.csv"
PAGE_RECORDS_JSONL = "page_records.jsonl"
# E-1 reset: an immutable snapshot of the ORIGINAL (as-classified) records, written
# once per run and never rewritten by corrections — so a reviewer can undo a review
# and restore a page exactly as the pipeline first produced it.
PAGE_RECORDS_ORIGINAL_JSONL = "page_records.original.jsonl"
REVIEW_QUEUE_JSONL = "review_queue.jsonl"
INGEST_ERRORS_JSON = "ingest_errors.json"
AUDIT_DB = "audit.db"
# E-2: corrections store (SQLite) + its exported labelled dataset.
CORRECTIONS_DB = "corrections.db"
CORRECTIONS_CSV = "corrections.csv"
# E-2: per-page extracted-text sidecar (page_id -> text). Written at run time so a
# later correction can carry a text_snippet for classifier feedback; PageRecord
# itself never stores page text (it is not part of the 04 export schema).
PAGE_TEXT_JSONL = "page_text.jsonl"


@dataclass
class PipelineResult:
    """Everything a run produced: the records, grouping, errors, and file paths."""

    records: list[PageRecord]
    instances: list[DocumentInstance]
    errors: ErrorManifest
    outputs: dict[str, Path] = field(default_factory=dict)
    run_timestamp: datetime | None = None
    audit_chain_verified: bool = False
    # E-2: page_id -> extracted page text, kept so the run can write the
    # page_text.jsonl sidecar that later feeds correction snippets. Not exported
    # in any 04-schema artifact.
    page_texts: dict[str, str] = field(default_factory=dict)

    # ------------------------------------------------------------- summaries
    @property
    def pages_processed(self) -> int:
        return len(self.records)

    @property
    def needs_review(self) -> int:
        return sum(1 for r in self.records if r.review_status is ReviewStatus.NEEDS_REVIEW)

    @property
    def auto_approved(self) -> int:
        return sum(1 for r in self.records if r.review_status is ReviewStatus.AUTO_APPROVED)

    def summary(self) -> str:
        """One-line human summary for CLI/API output."""
        return (
            f"{self.pages_processed} page(s) in {len(self.instances)} document instance(s): "
            f"{self.auto_approved} auto-approved, {self.needs_review} to review; "
            f"{len(self.errors)} unreadable file(s)."
        )


class Pipeline:
    def __init__(
        self,
        settings: Settings | None = None,
        taxonomy: Taxonomy | None = None,
        classifier: DocumentClassifier | None = None,
    ) -> None:
        self.settings = settings or load_settings()
        self.taxonomy = taxonomy or load_taxonomy()
        # The classifier is chosen at startup by the factory (CLASSIFIER_IMPL,
        # default "baseline") — the orchestrator depends only on the
        # DocumentClassifier abstraction (B-3) and never names a concrete class.
        # The Unknown floor is the C3 classifier's LOW min_confidence bar (config)
        # — NOT the higher C6 auto-approve threshold; below-threshold-but-
        # classified pages are sent to review by Route (C6), not relabelled here.
        classify_cfg = self.settings.classify
        self.classifier = classifier or build_classifier(
            self.taxonomy,
            confidence_floor=classify_cfg.min_confidence,
            weights=(
                classify_cfg.keyword_weight,
                classify_cfg.form_code_weight,
                classify_cfg.layout_weight,
            ),
            max_alternatives=classify_cfg.max_alternatives,
            # settings.vision reaches the vision classifier (CLASSIFIER_IMPL=vision);
            # other impls ignore it. Uses the offline mock backend unless local
            # model weights are provisioned via settings.vision.weights_path (G-2).
            vision_config=self.settings.vision,
            # R-1: settings.ml reaches the ML/LLM classifier (CLASSIFIER_IMPL=ml);
            # other impls ignore it. Defaults to the deterministic offline mock
            # backend unless a local snapshot or an approved endpoint is configured.
            ml_config=self.settings.ml,
            settings_impl=classify_cfg.impl,
            # Fuzzy keyword matching for noisy OCR (handwritten/scanned pages);
            # OFF unless settings.classify.fuzzy_keywords is enabled.
            fuzzy_keywords=classify_cfg.fuzzy_keywords,
            fuzzy_threshold=classify_cfg.fuzzy_threshold,
        )
        # F-7: OCR engines built once (TrOCR loads weights lazily on first use, so a
        # per-page rebuild would reload the model each page). base_engine = Tesseract;
        # hw_engine = TrOCR only when configured AND its local weights + torch are
        # present, else None (handwriting handled by the Tesseract multi-PSM boost).
        self.ocr_engine = build_ocr_engine(self.settings.extract)
        self.handwriting_engine = build_handwriting_engine(self.settings.extract)
        # F-6 OCR-candidate selector (shared with split.py) — classifies each OCR
        # variant of a handwritten page and keeps the best-classifying one.
        self._select_ocr_candidate = make_ocr_selector(self.classifier)
        # L-3 key-field extractor, built once (it holds the D-2 PII extractor). A
        # no-op unless a document type is configured in settings.extraction.
        self.key_field_extractor = KeyFieldExtractor(
            self.settings.extraction, self.settings.pii
        )

    # ------------------------------------------------------------------ run
    def run(
        self,
        input_dir: Path | str,
        output_dir: Path | str | None = None,
        *,
        run_timestamp: datetime | None = None,
        write_outputs: bool = True,
        progress_callback: Callable[[int], None] | None = None,
    ) -> PipelineResult:
        """Run a folder of PDF blobs through C1..C8 and write all outputs.

        ``output_dir`` resolution: explicit argument -> ``OUTPUT_DIR`` env var ->
        ``settings.paths.output_dir`` (F-1). ``run_timestamp`` freezes
        ``classified_at`` for the whole batch (one run = one timestamp; injectable
        for F-3 idempotency tests); defaults to now(UTC). ``write_outputs=False``
        runs C1..C6 and returns records without touching disk (used by the API
        preview flow and tests that only need records).

        ``progress_callback`` (optional) is invoked with the running page count after
        each page is extracted + classified — the slow OCR/ICR stage — so a caller
        (the API's async job) can surface page-wise progress. It must never raise;
        any failure is swallowed so reporting can't break a batch.

        S-1: this is the orchestration layer, so the **correlation id is minted
        here** and every stage below inherits it from the context — no stage
        regenerates one, and no stage signature grew a parameter to carry it. A
        caller that already holds an id (the API's upload job, the K-1
        coordinator) keeps its own; ``correlation_scope`` only mints when none is
        in force.
        """
        input_dir = Path(input_dir)
        if not input_dir.is_dir():
            raise FileNotFoundError(f"Input directory not found: {input_dir}")
        run_ts = run_timestamp or datetime.now(timezone.utc)

        with correlation_scope(current_correlation_id(), prefix="run"):
            return self._run_stages(
                input_dir,
                output_dir,
                run_ts=run_ts,
                write_outputs=write_outputs,
                progress_callback=progress_callback,
            )

    def _run_stages(
        self,
        input_dir: Path,
        output_dir: Path | str | None,
        *,
        run_ts: datetime,
        write_outputs: bool,
        progress_callback: Callable[[int], None] | None,
    ) -> PipelineResult:
        """C1..C8 under an established correlation scope (see :meth:`run`)."""
        started = time.perf_counter()
        # The input directory is NOT logged: a path can embed a member name (D-2
        # PII), and nothing operational depends on seeing it in the log stream.
        log_event(logger, logging.INFO, "pipeline.start", stage="ingest")

        # --- C1 + C2: ingest (streamed, corrupt files -> manifest) + extract ---
        errors = ErrorManifest()
        pages = []  # list[(ExtractedPage, ClassificationResult)] in source order
        page_texts: dict[str, str] = {}  # E-2: page_id -> extracted text
        with stage_scope("extract"):
            for handle in iter_blob_dir(input_dir, errors=errors):
                page_started = time.perf_counter()
                # F-6: for handwritten pages, extract tries several OCR variants and the
                # classifier-backed selector keeps the best-classifying one. Printed
                # pages are single-pass (selector never invoked) — behaviour unchanged.
                extracted = extract_page(
                    handle,
                    self.settings.extract,
                    ocr_select=self._select_ocr_candidate,
                    ocr_engine=self.ocr_engine,
                    handwriting_engine=self.handwriting_engine,
                )
                # --- C3: classify (swappable — 02 §2.7) ---
                result = self.classifier.classify(extracted)
                pages.append((extracted, result))
                page_texts[_page_id(handle.source_file_id, handle.source_page_number)] = (
                    extracted.page_text
                )
                observe_page(
                    "pipeline", duration_seconds=time.perf_counter() - page_started
                )
                if progress_callback is not None:
                    try:
                        progress_callback(len(pages))
                    except Exception:  # noqa: BLE001 - progress reporting never breaks a batch
                        logger.debug("progress_callback raised; ignoring", exc_info=True)
            # Emitted INSIDE the scope so the extract stage always appears in the
            # log stream. A clean text-layer PDF triggers no OCR and would
            # otherwise leave no trace between "start" and "classified" — leaving
            # an operator unable to tell a slow extract from a slow classify.
            log_event(logger, logging.INFO, "pipeline.extracted", pages=len(pages))
        # A corrupt/unreadable source file is a real operational failure even
        # though C1 keeps the batch running — count it so the error-rate metric
        # reflects what the manifest already records.
        for _ in range(len(errors)):
            record_error("ingest")
        log_event(logger, logging.INFO, "pipeline.classified", stage="classify",
                  pages=len(pages), errors=len(errors))

        # --- C4: segment into document instances ---
        with stage_scope("segment"):
            segmentation = Segmenter(self.settings.segment).run(pages)
        log_event(logger, logging.INFO, "pipeline.segmented", stage="segment",
                  instances=len(segmentation.instances))

        # --- C5: tag — assemble the validated PageRecord per page ---
        with stage_scope("tag"):
            records = self._tag(pages, segmentation, run_ts)
        log_event(logger, logging.INFO, "pipeline.tagged", stage="tag", pages=len(records))

        # --- C6: route (threshold + always-review rules, D-3/D-4) ---
        with stage_scope("route"):
            route_all(records, self.settings)
            # --- D-1 exit check: nothing incomplete reaches export ---
            validate_records(records)
        needs_review = sum(1 for r in records if r.review_status is ReviewStatus.NEEDS_REVIEW)
        auto_approved = sum(1 for r in records if r.review_status is ReviewStatus.AUTO_APPROVED)
        log_event(logger, logging.INFO, "pipeline.routed", stage="route",
                  needs_review=needs_review, auto_approved=auto_approved)

        result = PipelineResult(
            records=records,
            instances=segmentation.instances,
            errors=errors,
            run_timestamp=run_ts,
            page_texts=page_texts,
        )
        if write_outputs:
            with stage_scope("export"):
                out_dir = resolve_output_dir(output_dir or self.settings.paths.output_dir)
                self._write_outputs(result, out_dir, run_ts)

        duration = time.perf_counter() - started
        record_run("completed")
        set_queue_depth(0, queue="pipeline")
        log_event(logger, logging.INFO, "pipeline.done", pages=len(records),
                  instances=len(segmentation.instances), errors=len(errors),
                  duration_seconds=round(duration, 3),
                  pages_per_hour=round(len(records) / duration * 3600, 1) if duration > 0 else 0.0)
        return result

    # ------------------------------------------------------------------ tag
    def _tag(self, pages, segmentation: SegmentationResult, run_ts: datetime) -> list[PageRecord]:
        """C5 over the batch: merge extract/classify/segment outputs per page.

        Exception precedence (single ``exception_reason`` slot, 04 §4.1):
        the segmenter's *structural* signals (blank/separator page) outrank the
        extract-quality flag (unreadable), which outranks the segmenter's
        boundary ambiguity, which outranks the classifier's own reason (unknown).
        Every one of these routes to review via config; the precedence only
        decides which single reason is *recorded*.

        F-5 refinement: a low-OCR-quality page that NONETHELESS classified to a real
        type (not ``unknown``) is NOT masked as ``unreadable`` — that would hide a
        successful handwritten-document classification behind the printed-text
        quality flag. Such a page keeps its type; Route (C6) still sends it to review
        if its confidence is below the auto-approve threshold, exactly as for any
        other page (routing/review/audit behaviour preserved). The unreadable flag
        still fires for pages that both scored low AND did not classify.

        **O-6 — where ``duplicate`` sits, and why (AC-O6-7).** The full order is::

            blank / separator  >  unreadable  >  DUPLICATE  >  boundary_ambiguous
                                                            >  classifier reason (unknown)

        ``duplicate`` outranks ``boundary_ambiguous`` and ``unknown`` because it is
        the reason that changes what *happens* to the page rather than only how it is
        described: a duplicate is excluded from the delivery package (AC-O6-6) and can
        never be auto-approved (AC-O6-2), whereas a boundary-ambiguous or unknown page
        is delivered once a human confirms it. Recording the weaker reason would leave
        the record unable to explain why the page was withheld — and would leave
        ``duplicate_of_page_id`` set on a page whose ``exception_reason`` says
        something else, which is exactly the kind of half-stated fact this single slot
        exists to prevent.

        It sits *below* ``blank``/``separator`` and ``unreadable`` for the mirror-image
        reason: those two are statements about whether the page is a document at all.
        A blank page is dropped from delivery by ``delivery.drop_separators`` whether
        or not some earlier wave also contained a blank page — and "this blank
        separator sheet duplicates that blank separator sheet" is true of every
        separator in the archive, so surfacing it would bury real duplicates under
        noise. Likewise an unreadable page's problem is that nobody can tell what it
        says; whether its garbled text happens to fingerprint like another garbled
        page is not the actionable fact. So a blank-and-duplicate page records
        ``blank``, and an unreadable-and-duplicate page records ``unreadable`` — one
        deterministic, explained outcome each.

        The duplicate *link* fields (``duplicate_of_page_id`` / ``duplicate_of_wave_id``
        / ``duplicate_similarity``) are set whenever a match was found, **even when a
        higher-precedence reason wins the slot**. The precedence decides the single
        recorded *reason*, never whether a detected fact is discarded — so an operator
        can still see that a blank page was also a duplicate.

        This precedence is implemented once, in :func:`backend.tag.resolve_exception`,
        and applied by both this method and the parallel path
        (:meth:`backend.batch.worker.PageProcessor.process`) so the two cannot
        disagree page-for-page on the same input (AC-O6-7).
        """
        pii = PIIExtractor(self.settings.pii)  # no-op unless policy enables it (D-2)
        # O-6: one detector for the whole run (it holds a DB session factory), and
        # None when the feature is off — so a disabled run does not even construct a
        # store, and its output is byte-identical to pre-O-6 (AC-O6-10).
        detector = self._build_duplicate_detector()
        records: list[PageRecord] = []
        try:
            for (extracted, cls_result), seg_page in zip(pages, segmentation.pages):
                record = self._tag_page(
                    extracted, cls_result, seg_page, run_ts, pii, detector
                )
                records.append(record)
        finally:
            if detector is not None:
                detector.close()
        return records

    def _build_duplicate_detector(self):
        """The O-6 duplicate detector for this run, or ``None`` when disabled.

        Returns ``None`` — rather than a no-op object — when
        ``settings.duplicates.enabled`` is false, so the disabled path performs no
        store construction and no per-page call at all (AC-O6-10). A store that
        cannot be opened (a DB outage) also yields ``None``: duplicate detection is a
        safety net, and a run must not fail because the net is unavailable.
        """
        if not self.settings.duplicates.enabled:
            return None
        try:
            from backend.batch.fingerprints import FingerprintStore

            return FingerprintStore()
        except Exception as exc:  # noqa: BLE001 - detection must not break a run
            log_event(logger, logging.ERROR, "duplicates.store.unavailable",
                      stage="tag", error_type=type(exc).__name__)
            return None

    def _tag_page(self, extracted, cls_result, seg_page, run_ts, pii, detector):
        """Assemble, fingerprint, and complete ONE page's record (C5 + O-6)."""
        from backend.tag import resolve_exception

        # O-6: look the page's content up against every prior instance BEFORE the
        # record is built, so the resolved exception reason and the link fields are
        # decided together rather than patched on afterwards.
        duplicate = None
        if detector is not None:
            from backend.batch.fingerprints import detect_and_record

            handle = extracted.handle
            decision = detect_and_record(
                detector,
                _page_id(handle.source_file_id, handle.source_page_number),
                extracted.page_text,
                source_file_id=handle.source_file_id,
                source_page_number=handle.source_page_number,
                source_file_name=handle.source_file_name,
                document_instance_id=seg_page.instance_id,
                scope=self.settings.duplicates.scope,
                near_enabled=self.settings.duplicates.near_enabled,
                near_threshold=self.settings.duplicates.near_threshold,
                now=run_ts,
            )
            duplicate = decision.match

        override = resolve_exception(
            classifier_reason=cls_result.exception_reason,
            boundary_reason=seg_page.boundary_reason,
            low_quality=flag_low_quality(extracted, self.settings.extract) is not None,
            boundary_ambiguous=seg_page.boundary_ambiguous,
            is_duplicate=duplicate is not None,
        )

        record = build_record(
            extracted,
            cls_result,
            document_instance_id=seg_page.instance_id,
            page_of_document=seg_page.page_of_document,
            classifier_version=self.taxonomy.classifier_version,
            settings=self.settings,
            classified_at=run_ts,
            exception_reason=override,
        )
        # D-2: populate policy-gated PII from the extractor (self-gating: it
        # returns None unless the master + per-field flags are on).
        pii_result = pii.extract(extracted)
        if pii_result.member_identifier is not None:
            record.member_identifier = pii_result.member_identifier
        if pii_result.member_name is not None:
            record.member_name = pii_result.member_name
        # L-3: optional per-type key-field extraction (augments the record; runs
        # after classify + tag). No-op unless the type is configured; PII-adjacent
        # fields self-gate on the D-2 policy. Never affects classification.
        key_fields = self.key_field_extractor.extract(extracted, record.document_type)
        if key_fields:
            record.extracted_fields = {
                name: {"value": f.value, "confidence": f.confidence}
                for name, f in key_fields.items()
            }
        # O-6: the link fields are set whenever a match was found, even if a
        # higher-precedence reason took the exception slot (see _tag's docstring).
        apply_duplicate_link(record, duplicate)
        return record

    # -------------------------------------------------------------- outputs
    def _write_outputs(self, result: PipelineResult, out_dir: Path, run_ts: datetime) -> None:
        """C8 Export + C7 queue + C9 audit + C1 error manifest, all under ``out_dir``."""
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        records = result.records

        result.outputs.update(
            write_record_outputs(records, out_dir, self.settings.output.formats)
        )

        # E-1 reset — immutable snapshot of the ORIGINAL records, so a reviewer can
        # later undo a decision and restore a page exactly as classified. Written
        # once here (a fresh run); corrections/reset use write_record_outputs and
        # never touch it. Same PII redaction as the main export (D-2).
        original_snapshot = out_dir / PAGE_RECORDS_ORIGINAL_JSONL
        JSONLExporter().export(records, original_snapshot)
        result.outputs["page_records_original"] = original_snapshot

        # E-2 — per-page text sidecar, so a later correction over this run's output
        # can attach a text_snippet for classifier feedback. Not an 04-schema
        # artifact; a plain page_id -> text JSONL map.
        text_path = out_dir / PAGE_TEXT_JSONL
        write_page_texts(result.page_texts, text_path)
        result.outputs["page_text"] = text_path

        # C1 — error manifest (corrupt/unreadable files are reported, never lost).
        errors_path = out_dir / INGEST_ERRORS_JSON
        result.errors.write_json(errors_path)
        result.outputs["ingest_errors"] = errors_path

        # C9 / E-3 — append one CLASSIFIED event per page to the hash-chained,
        # append-only audit log (04 §4.5: actor = classifier version). S-3: the log
        # lives on the shared engine now, so the run's audit.db is written from it
        # as a portable copy rather than being the system of record.
        audit_path = out_dir / AUDIT_DB
        writer = open_run_audit(out_dir)
        try:
            for record in records:
                writer.append(
                    AuditEvent(
                        timestamp=run_ts,
                        source_file_id=record.source_file_id,
                        source_page_number=record.source_page_number,
                        action=AuditAction.CLASSIFIED,
                        from_value=None,
                        to_value=record.document_type,
                        actor=record.classifier_version,
                        confidence=record.classification_confidence,
                    )
                )
            result.audit_chain_verified = writer.verify_chain()
            writer.export_to_file(audit_path)
        finally:
            writer.close()
        result.outputs["audit_db"] = audit_path
        # The audit DB path is omitted: an output path can embed a member name
        # (D-2), and the run's correlation id already identifies which run this is.
        log_event(logger, logging.INFO, "pipeline.audit.written", stage="export",
                  count=len(records), chain_verified=result.audit_chain_verified)


# --------------------------------------------------------------------------- #
# Record-derived outputs (shared by the batch run and the corrections refresh)
# --------------------------------------------------------------------------- #
def write_record_outputs(
    records: list[PageRecord],
    out_dir: Path | str,
    formats: list[str],
) -> dict[str, Path]:
    """Write every output derived purely from the records under ``out_dir``.

    C8 page records (CSV/JSONL per config; default policy REDACTS PII — D-2),
    the F-2 per-instance rollup (04 §4.4), and the C7 review queue (D-3). Used by
    the batch run and re-used to REFRESH those files after E-1 corrections, so
    reviewed pages leave the queue and the rollup reflects post-review statuses.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wanted = {f.strip().lower() for f in formats}
    outputs: dict[str, Path] = {}

    if "csv" in wanted:
        outputs["csv"] = CSVExporter().export(records, out_dir / PAGE_RECORDS_CSV)
    if "jsonl" in wanted:
        outputs["jsonl"] = JSONLExporter().export(records, out_dir / PAGE_RECORDS_JSONL)

    outputs.update(export_rollup(records, out_dir, formats=wanted))

    queue_path = out_dir / REVIEW_QUEUE_JSONL
    queued = export_queue(records, queue_path)
    outputs["review_queue"] = queue_path
    log_event(logger, logging.INFO, "review.queue.written", pages=queued)
    return outputs


def load_records(records_jsonl: Path | str) -> list[PageRecord]:
    """Load the validated page records a previous run exported (JSONL round-trip).

    The JSONL export is the durable form of a run's records; corrections (E-1)
    and any later tooling re-hydrate from it. Each line is re-validated through
    the D-1 schema, so a hand-edited/corrupted file fails loudly.
    """
    path = Path(records_jsonl)
    if not path.is_file():
        raise FileNotFoundError(
            f"Records file not found: {path} — run the pipeline first (pageiq run)."
        )
    records: list[PageRecord] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(PageRecord.model_validate(json.loads(line)))
    return records


def write_page_texts(page_texts: dict[str, str], path: Path | str) -> Path:
    """Write the E-2 page-text sidecar: one ``{"page_id","text"}`` object per line."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for page_id, text in page_texts.items():
            fh.write(json.dumps({"page_id": page_id, "text": text}, ensure_ascii=False))
            fh.write("\n")
    return path


def load_page_texts(path: Path | str) -> dict[str, str]:
    """Load the E-2 page-text sidecar as a ``page_id -> text`` map.

    Returns an empty map when the sidecar is absent (a run from before this
    feature, or a caller that never wrote one) so correction snippets simply stay
    empty rather than failing.
    """
    path = Path(path)
    if not path.is_file():
        return {}
    texts: dict[str, str] = {}
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                row = json.loads(line)
                texts[row["page_id"]] = row.get("text", "")
    return texts


@dataclass
class CorrectionsResult:
    """Outcome of applying a corrections file to a previous run's outputs (E-1)."""

    records: list[PageRecord]
    reviewed: int  # rows applied as confirm (status -> reviewed, type unchanged)
    corrected: int  # rows applied as correct (type changed)
    needs_review_remaining: int
    rejected: int = 0  # rows applied as reject (status -> rejected; E-3)
    outputs: dict[str, Path] = field(default_factory=dict)
    audit_chain_verified: bool = False

    def summary(self) -> str:
        return (
            f"{self.reviewed + self.corrected + self.rejected} correction(s) applied "
            f"({self.corrected} corrected, {self.reviewed} confirmed, "
            f"{self.rejected} rejected); "
            f"{self.needs_review_remaining} page(s) still need review."
        )


def apply_corrections(
    output_dir: Path | str,
    corrections_path: Path | str,
    *,
    taxonomy: Taxonomy | None = None,
    settings: Settings | None = None,
    review_timestamp: datetime | None = None,
    actor: str | None = None,
) -> CorrectionsResult:
    """Close the human-review loop over a previous run's output directory (E-1).

    Loads ``page_records.jsonl`` from ``output_dir``, applies the reviewer's
    ``corrections.csv`` via :func:`backend.review.import_corrections` (validated
    against the taxonomy; every action appended to the run's hash-chained audit
    log), then REWRITES the record-derived outputs so page records, the review
    queue, and the F-2 rollup all reflect the post-review state. Raises
    :class:`~backend.errors.CorrectionsError` (atomic — nothing applied) on any
    invalid row.

    ``actor`` (M/T6): when set, the authenticated reviewer/actor identity that
    supersedes any ``reviewer_id`` in the CSV (the API passes the session user; the
    CLI a validated local account). When ``None``, identity comes from the CSV.
    """
    from backend.review import import_corrections  # local: avoid cycles at import time

    settings = settings or load_settings()
    taxonomy = taxonomy or load_taxonomy()
    out_dir = Path(output_dir)

    records = load_records(out_dir / PAGE_RECORDS_JSONL)
    before = {
        (r.source_file_id, r.source_page_number): (r.review_status, r.document_type)
        for r in records
    }
    # E-2: the run's page-text sidecar, so each persisted correction carries a
    # text_snippet for classifier feedback (empty map if the run predates it).
    snippets = load_page_texts(out_dir / PAGE_TEXT_JSONL)

    writer = open_run_audit(out_dir)
    # E-2: persist each applied correction (last-write-wins) for classifier feedback.
    store = CorrectionsStore(out_dir / CORRECTIONS_DB)
    try:
        import_corrections(
            records,
            corrections_path,
            taxonomy=taxonomy,
            audit_writer=writer,
            corrections_store=store,
            snippets=snippets,
            review_timestamp=review_timestamp,
            actor=actor,
        )
        chain_ok = writer.verify_chain()
        # Refresh the portable copy so the downloadable audit.db includes the
        # corrections that were just appended (S-3).
        writer.export_to_file(out_dir / AUDIT_DB)
    finally:
        writer.close()
        store.close()

    reviewed = corrected = rejected = 0
    for r in records:
        prev_status, prev_type = before[(r.source_file_id, r.source_page_number)]
        if r.review_status is ReviewStatus.REJECTED and prev_status is not ReviewStatus.REJECTED:
            rejected += 1
        elif r.review_status is ReviewStatus.REVIEWED and prev_status is not ReviewStatus.REVIEWED:
            if r.document_type != prev_type:
                corrected += 1
            else:
                reviewed += 1

    # E-1 consistency: a correction can turn one document instance into two (the
    # corrected page no longer matches its instance-mates). Re-derive instance
    # grouping + page positions so Doc numbers and "Part n/total" stay truthful,
    # then re-route so routing_reason reflects the corrected types — but never
    # send a page the human already dispositioned back to the queue (the reviewer's
    # decision holds; only pages still awaiting review get re-routed). REVIEWED and
    # REJECTED are terminal; SKIPPED is a deferral, but a skipped page must not be
    # silently flipped back to needs_review by a re-route either — an explicit reset
    # is the only way back into the queue.
    _HUMAN_FINAL = (ReviewStatus.REVIEWED, ReviewStatus.REJECTED, ReviewStatus.SKIPPED)
    if corrected:
        resegment_records(records)
        for r in records:
            if r.review_status not in _HUMAN_FINAL:
                route(r, settings)

    outputs = write_record_outputs(records, out_dir, settings.output.formats)
    outputs["audit_db"] = out_dir / AUDIT_DB
    outputs["corrections_db"] = out_dir / CORRECTIONS_DB
    result = CorrectionsResult(
        records=records,
        reviewed=reviewed,
        corrected=corrected,
        rejected=rejected,
        needs_review_remaining=sum(
            1 for r in records if r.review_status is ReviewStatus.NEEDS_REVIEW
        ),
        outputs=outputs,
        audit_chain_verified=chain_ok,
    )
    log_event(logger, logging.INFO, "review.corrections.applied", stage="review",
              count=reviewed + corrected + rejected, remaining=result.needs_review_remaining,
              chain_verified=chain_ok)
    return result


def reset_review(
    output_dir: Path | str,
    page_id: str,
    *,
    reviewer_id: str,
    taxonomy: Taxonomy | None = None,
    settings: Settings | None = None,
    review_timestamp: datetime | None = None,
) -> CorrectionsResult:
    """Undo a human review decision, returning a page to its pre-review state (E-1).

    The inverse of :func:`apply_corrections` for a single page: reverts the effect
    of a ``confirm``/``correct``/``reject`` on ``page_id`` so the page re-enters the
    review queue exactly as the pipeline first produced it.

      * The ORIGINAL record is restored from the immutable ``page_records.original``
        snapshot the run wrote — every classification field (type, family,
        confidence, alternatives, exception/routing reason, ``needs_review``
        status, cleared reviewer fields) comes back exactly as classified. For a
        run made before snapshots existed, it falls back to recovering the
        pre-correction type from the E-2 corrections store and re-routing.
      * The stale corrections-store row is deleted (so the E-2 dataset drops the
        undone label) and a ``reset`` event is appended to the hash-chained audit
        log (the log stays append-only — the undo is a new event, E-3).

    Restoring the type can re-merge/re-split document instances, so grouping is
    re-derived and the still-open pages re-routed, then the record-derived outputs
    are rewritten. Raises :class:`~backend.errors.CorrectionsError` if ``page_id``
    is unknown, or if the page is not currently ``reviewed``/``rejected`` (there is
    nothing to undo).
    """
    from backend.errors import CorrectionsError  # local: mirror apply_corrections

    settings = settings or load_settings()
    out_dir = Path(output_dir)
    review_ts = review_timestamp or datetime.now(timezone.utc)

    records = load_records(out_dir / PAGE_RECORDS_JSONL)
    by_id = {_page_id(r.source_file_id, r.source_page_number): r for r in records}
    record = by_id.get(page_id)
    if record is None:
        raise CorrectionsError(f"unknown page_id {page_id!r} (no matching page record)")
    if record.review_status not in (
        ReviewStatus.REVIEWED,
        ReviewStatus.REJECTED,
        ReviewStatus.SKIPPED,
    ):
        raise CorrectionsError(
            f"page_id {page_id!r} is not reviewed "
            f"({record.review_status.value}); nothing to reset"
        )

    previous_type = record.document_type

    # Prefer the immutable original snapshot: it restores EVERY classification
    # field (type, family, confidence, alternatives, exception/routing reason,
    # needs_review status, cleared reviewer fields) exactly as first produced.
    restored_from_snapshot = False
    original_path = out_dir / PAGE_RECORDS_ORIGINAL_JSONL
    if original_path.is_file():
        originals = {
            _page_id(r.source_file_id, r.source_page_number): r
            for r in load_records(original_path)
        }
        original = originals.get(page_id)
        if original is not None:
            records[records.index(record)] = original
            record = original
            restored_from_snapshot = True

    writer = open_run_audit(out_dir)
    store = CorrectionsStore(out_dir / CORRECTIONS_DB)
    try:
        if not restored_from_snapshot:
            # Fallback for a run made before snapshots existed: recover the
            # pre-correction type from the E-2 store (a ``correct`` kept it;
            # ``confirm``/``reject`` never changed the type), then re-route.
            taxonomy = taxonomy or load_taxonomy()
            stored = store.get(page_id)
            if stored is not None and stored.original_type:
                family_of = {
                    t.name.casefold(): fam.name
                    for fam in taxonomy.families
                    for t in fam.types
                }
                record.document_type = stored.original_type
                fam = family_of.get(stored.original_type.casefold())
                if fam is not None:
                    record.document_family = fam
            record.reviewer_id = None
            record.review_timestamp = None
            route(record, settings)

        # Drop the undone label from the E-2 store so the exported dataset no
        # longer teaches a correction the reviewer took back.
        store.delete(page_id)

        writer.append(
            AuditEvent(
                timestamp=review_ts,
                source_file_id=record.source_file_id,
                source_page_number=record.source_page_number,
                action=AuditAction.RESET,
                from_value=previous_type,
                to_value=record.document_type,
                actor=reviewer_id,
                confidence=record.classification_confidence,
            )
        )
        chain_ok = writer.verify_chain()
        # Refresh the portable copy so the downloadable audit.db includes the reset
        # that was just appended (S-3).
        writer.export_to_file(out_dir / AUDIT_DB)
    finally:
        writer.close()
        store.close()

    # Restoring the type can change instance grouping, so re-derive it and re-route
    # the pages still awaiting review (human-final pages keep their disposition; the
    # page just reset is back to needs_review and so participates again).
    resegment_records(records)
    _HUMAN_FINAL = (ReviewStatus.REVIEWED, ReviewStatus.REJECTED)
    for r in records:
        if r.review_status not in _HUMAN_FINAL:
            route(r, settings)

    outputs = write_record_outputs(records, out_dir, settings.output.formats)
    outputs["audit_db"] = out_dir / AUDIT_DB
    outputs["corrections_db"] = out_dir / CORRECTIONS_DB
    result = CorrectionsResult(
        records=records,
        reviewed=0,
        corrected=0,
        rejected=0,
        needs_review_remaining=sum(
            1 for r in records if r.review_status is ReviewStatus.NEEDS_REVIEW
        ),
        outputs=outputs,
        audit_chain_verified=chain_ok,
    )
    log_event(logger, logging.INFO, "review.reset", stage="review",
              page_id=page_id, review_status=record.review_status.value,
              chain_verified=chain_ok)
    return result


def export_corrections(
    output_dir: Path | str,
    dest: Path | str | None = None,
) -> tuple[Path, int]:
    """Export a run's corrections store to a labelled CSV dataset (E-2 Task 2).

    Reads ``corrections.db`` from ``output_dir`` (populated by :func:`apply_corrections`)
    and writes ``corrections.csv`` — the ``page_id``/``text_snippet``/``true_type``
    dataset that feeds classifier tuning. Writes ``dest`` if given, else
    ``output_dir/corrections.csv``. An empty/absent store yields a headers-only
    file (no error). Returns ``(path, row_count)``.
    """
    out_dir = Path(output_dir)
    dest_path = Path(dest) if dest is not None else out_dir / CORRECTIONS_CSV
    store = CorrectionsStore(out_dir / CORRECTIONS_DB)
    try:
        rows = store.export_csv(dest_path)
    finally:
        store.close()
    log_event(logger, logging.INFO, "review.corrections.exported", rows=rows)
    return dest_path, rows
