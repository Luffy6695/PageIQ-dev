"""Per-page worker unit of work (K-1).

A worker's job for one page mirrors the sequential orchestrator's inner loop
(:meth:`backend.orchestrator.Pipeline.run`): extract -> classify -> tag -> route,
producing one validated :class:`~backend.models.PageRecord`. K-1 parallelizes this
per page (AC8); segmentation (per-blob, AC9) is intentionally NOT run per page —
each page is filed independently and the batch's page_records.jsonl can be
re-segmented downstream if grouping is needed, exactly as the corrections path does.

:class:`PageProcessor` holds the expensive, shared, read-only collaborators
(classifier + OCR engines, built once) so every worker thread reuses them rather
than rebuilding a model per page. It is used by :class:`~backend.batch.coordinator.BatchCoordinator`.

O-6: the tag stage also fingerprints the page and checks it against every previously
recorded instance, and the exception-precedence decision is delegated to the shared
:func:`backend.tag.resolve_exception` — so this path and the sequential one cannot
disagree page-for-page about which reason a multiply-flagged page records (AC-O6-7).

Every stage runs inside :func:`_stage`, so a failure anywhere in the page's path
leaves this boundary as a :class:`~backend.batch.quarantine.PageProcessingError`
tagged with the stage that raised it (O-5 Task 1). That is the whole reason the
stages are wrapped: the coordinator can then file the page to quarantine with a
*specific* reason and stage rather than a generic "failed", and the wave keeps
moving.
"""
from __future__ import annotations

import json
import logging
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime, timezone

from backend.batch.quarantine import PageProcessingError, PipelineStage
from backend.classify import DocumentClassifier, build_classifier, make_ocr_selector
from backend.config import Settings, Taxonomy, load_settings, load_taxonomy
from backend.extract import extract_page, flag_low_quality
from backend.models import PageHandle, PageRecord, page_id_of
from backend.ocr import build_handwriting_engine, build_ocr_engine
from backend.pii import PIIExtractor
from backend.route import route
from backend.tag import apply_duplicate_link, build_record, resolve_exception

logger = logging.getLogger(__name__)


@contextmanager
def _stage(stage: PipelineStage) -> Iterator[None]:
    """Run a pipeline stage, re-raising any failure as a stage-tagged error (O-5).

    Only :class:`Exception` is wrapped — a ``KeyboardInterrupt``/``SystemExit`` is
    an operator stopping the run, not a bad page, and must propagate untouched so
    the pool shuts down rather than quarantining whatever page was in flight. An
    already-tagged :class:`PageProcessingError` passes through unchanged, so the
    innermost (most specific) stage attribution is the one that survives.
    """
    try:
        yield
    except PageProcessingError:
        raise
    except Exception as exc:  # noqa: BLE001 — re-raised, tagged with its stage
        raise PageProcessingError(stage, exc) from exc


class PageProcessor:
    """Classify a single page end-to-end, reusing pipeline stages (thread-safe).

    Built once per run; its collaborators (classifier, OCR engines, PII extractor)
    are read-only after construction and safe to share across worker threads — the
    same objects the sequential :class:`~backend.orchestrator.Pipeline` builds once
    and reuses across pages.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        taxonomy: Taxonomy | None = None,
        classifier: DocumentClassifier | None = None,
        *,
        wave_id: str | None = None,
        run_id: str | None = None,
        fingerprint_store_path: str | None = None,
    ) -> None:
        self.settings = settings or load_settings()
        self.taxonomy = taxonomy or load_taxonomy()
        # O-6 provenance recorded on each fingerprint, so a later duplicate can name
        # the wave and run its original came from (AC-O6-4/AC-O6-5). Both None for a
        # wave-less run — duplicate detection still works, it simply reports the match
        # as coming from "an earlier run".
        self.wave_id = wave_id
        self.run_id = run_id
        # O-6: the fingerprint store is built lazily (see _fingerprint_store) and
        # shared across worker threads. An explicit path keeps tests isolated on their
        # own database, exactly as CheckpointStore(path) does.
        self._fp_store_path = fingerprint_store_path
        self._fp_store = None
        self._fp_unavailable = False
        self._fp_lock = threading.Lock()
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
            vision_config=self.settings.vision,
            # R-1: the parallel path builds the SAME engine as the sequential one,
            # gate and fallback included — a batch run must never quietly run a
            # different classifier from `docsort run`.
            ml_config=self.settings.ml,
            settings_impl=classify_cfg.impl,
            fuzzy_keywords=classify_cfg.fuzzy_keywords,
            fuzzy_threshold=classify_cfg.fuzzy_threshold,
        )
        # OCR engines built once (TrOCR loads weights lazily; a per-page rebuild
        # would reload the model each page) — same rationale as the orchestrator.
        self.ocr_engine = build_ocr_engine(self.settings.extract)
        self.handwriting_engine = build_handwriting_engine(self.settings.extract)
        self._select_ocr_candidate = make_ocr_selector(self.classifier)
        self._pii = PIIExtractor(self.settings.pii)

    def process(
        self,
        handle: PageHandle,
        *,
        classified_at: datetime | None = None,
        text_sink: Callable[[str, str], None] | None = None,
    ) -> PageRecord:
        """Extract, classify, tag, and route one page; return its validated record.

        A single page has no document-instance context (segmentation is per-blob and
        out of this per-page unit), so it is tagged as a standalone one-page instance
        (``document_instance_id`` = its own page id, ``page_of_document`` = "1 of 1").
        The record is fully routed (review_status + routing_reason set) exactly as
        the sequential pipeline would set it for that page in isolation.

        Raises :class:`~backend.batch.quarantine.PageProcessingError` when any
        stage fails, carrying the stage and failure category the caller quarantines
        the page with (O-5). The stage logic itself is untouched — the *same*
        extract/classify/tag/route calls a normal page makes, which is also what a
        retried page re-enters (O-5 §4: no separate retry pipeline).

        ``text_sink`` (S-4) receives ``(page_id, text)`` for the E-2 page-text
        sidecar as soon as the text exists, *before* the page's result is committed
        — see :class:`~backend.batch.artifacts.PageTextSidecar` for why that
        ordering is the safe one. ``None`` disables it.
        """
        run_ts = classified_at or datetime.now(timezone.utc)
        page_key = page_id_of(handle.source_file_id, handle.source_page_number)
        with _stage(PipelineStage.EXTRACT):
            extracted = extract_page(
                handle,
                self.settings.extract,
                ocr_select=self._select_ocr_candidate,
                ocr_engine=self.ocr_engine,
                handwriting_engine=self.handwriting_engine,
            )
        if text_sink is not None:
            # Outside _stage: the sidecar is a convenience artifact for correction
            # snippets, so a failure to record the text must not quarantine a page
            # that extracted and will classify perfectly well without it.
            try:
                text_sink(page_key, extracted.text)
            except Exception:  # noqa: BLE001 — never fail a page on its sidecar
                logger.warning("batch: page-text sidecar write failed for %s", page_key,
                               exc_info=True)
        with _stage(PipelineStage.CLASSIFY):
            result = self.classifier.classify(extracted)

        page_key = page_id_of(handle.source_file_id, handle.source_page_number)

        # O-6: cross-wave duplicate detection, using the SAME detector call and the
        # SAME precedence resolver as the sequential path (AC-O6-7). Inside the TAG
        # stage so a detection failure is attributed like any other tag-stage problem
        # — though detect_and_record never raises, by design (it degrades to "not
        # checked"), so a fingerprint-store outage cannot quarantine a good page.
        with _stage(PipelineStage.TAG):
            duplicate = self._detect_duplicate(page_key, handle, extracted)

            # Per-page exception precedence is resolved by the shared
            # backend.tag.resolve_exception, minus the segmenter's structural signals
            # (blank/separator/boundary) which need cross-page context this per-page
            # unit does not have. An unreadable page that still classified keeps its
            # type (F-5) — that refinement lives in the resolver, so both paths get it.
            override = resolve_exception(
                classifier_reason=result.exception_reason,
                low_quality=flag_low_quality(extracted, self.settings.extract) is not None,
                is_duplicate=duplicate is not None,
            )

            record = build_record(
                extracted,
                result,
                document_instance_id=page_key,
                page_of_document="1 of 1",
                classifier_version=self.taxonomy.classifier_version,
                settings=self.settings,
                classified_at=run_ts,
                exception_reason=override,
            )
            pii_result = self._pii.extract(extracted)
            if pii_result.member_identifier is not None:
                record.member_identifier = pii_result.member_identifier
            if pii_result.member_name is not None:
                record.member_name = pii_result.member_name

        with _stage(PipelineStage.ROUTE):
            route(record, self.settings)
            # After Route, so a duplicate's explanation does not overwrite a more
            # specific routing detail — same ordering as the sequential path.
            apply_duplicate_link(record, duplicate)
        return record

    def _detect_duplicate(self, page_key: str, handle: PageHandle, extracted):
        """Look this page's content up against every prior instance (O-6).

        Returns the :class:`~backend.batch.fingerprints.DuplicateMatch` or ``None``.
        ``None`` both when detection is disabled and when nothing matched — the caller
        treats them identically, which is what makes ``enabled: false`` behave exactly
        as the pre-O-6 pipeline did (AC-O6-10).

        The store is created lazily and cached per processor (one per run, shared
        read-only across worker threads — SQLAlchemy sessions are created per call
        inside it, so this is thread-safe the same way the checkpoint store is).
        """
        if not self.settings.duplicates.enabled:
            return None
        store = self._fingerprint_store()
        if store is None:
            return None
        from backend.batch.fingerprints import detect_and_record

        decision = detect_and_record(
            store,
            page_key,
            extracted.page_text,
            source_file_id=handle.source_file_id,
            source_page_number=handle.source_page_number,
            source_file_name=handle.source_file_name,
            document_instance_id=page_key,
            # getattr defaults for the same reason as _fingerprint_store below: a
            # processor built without __init__ still records a usable fingerprint,
            # just without wave/run provenance.
            wave_id=getattr(self, "wave_id", None),
            run_id=getattr(self, "run_id", None),
            scope=self.settings.duplicates.scope,
            near_enabled=self.settings.duplicates.near_enabled,
            near_threshold=self.settings.duplicates.near_threshold,
        )
        return decision.match

    def _fingerprint_store(self):
        """The shared fingerprint store, built once per processor (``None`` on failure).

        A store that cannot be opened is remembered as unavailable so a DB outage
        costs one failed construction rather than one per page at archive scale.

        Read through ``getattr`` defaults rather than assuming the O-6 attributes
        exist: a :class:`PageProcessor` can legitimately be built bypassing
        ``__init__`` (``object.__new__``, as the O-5 stage-attribution tests do to
        avoid loading classifier weights), and duplicate detection must degrade to
        "off" for such an instance rather than raising an AttributeError that would
        quarantine a perfectly good page under a misattributed stage.
        """
        if getattr(self, "_fp_unavailable", False):
            return None
        if getattr(self, "_fp_store", None) is None:
            lock = getattr(self, "_fp_lock", None)
            if lock is None:  # constructed without __init__ — nothing to share
                return None
            with lock:
                if self._fp_store is None and not self._fp_unavailable:
                    try:
                        from backend.batch.fingerprints import FingerprintStore

                        self._fp_store = FingerprintStore(self._fp_store_path)
                    except Exception as exc:  # noqa: BLE001 - never fail a page
                        self._fp_unavailable = True
                        logger.error(
                            "duplicates: fingerprint store unavailable (%s); "
                            "duplicate detection is off for this run",
                            type(exc).__name__,
                        )
        return self._fp_store


def record_to_json(record: PageRecord) -> str:
    """Serialize a PageRecord to a single JSON line (round-trips via model_validate)."""
    return record.model_dump_json()


def record_from_json(line: str) -> PageRecord:
    """Rebuild a PageRecord from a stored JSON line."""
    return PageRecord.model_validate(json.loads(line))
