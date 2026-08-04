"""O-5 — Quarantine failed pages with reasons + bulk retry. TC-O5-01 … TC-O5-08.

Covers the story's test matrix:

===========  ====================================================================
TC-O5-01     Page failure quarantines cleanly, with a specific reason
TC-O5-02     The rest of the wave is unaffected
TC-O5-03     Bulk retry — all quarantined pages
TC-O5-04     Bulk retry — a selected subset only
TC-O5-05     Retry success clears quarantine and the page proceeds normally
TC-O5-06     A repeated failure stays visibly quarantined, record updated
TC-O5-07     Reconciliation closes: pages in = tagged + review + quarantine
TC-O5-08     Quarantine and retry events appear in the audit log
===========  ====================================================================

Plus the unit-level checks O-5 §3 Task 6 asks for: a failure at **each** relevant
pipeline stage produces the right stage + category, and the invalid-target /
nothing-to-retry rejections that keep a retry from succeeding by doing nothing.

**Why the stage tests drive the real ``PageProcessor``.** The mapping "a failure in
stage X becomes a quarantine entry naming X" is only worth anything if the *actual*
per-page code path is the one being wrapped. These tests therefore build a real
:class:`~backend.batch.worker.PageProcessor` with its expensive collaborators stubbed
(no OCR binary, no classifier weights) and break one real stage call at a time, so a
future refactor that moves a stage out from under :func:`_stage` fails here.
"""
from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path

import pytest
from pypdf import PdfReader, PdfWriter

from backend.audit import AuditWriter
from backend.auth.actor import SYSTEM_ACTOR
from backend.batch.audit import audit_db_path
from backend.batch.config import BatchConfig
from backend.batch.coordinator import BatchCoordinator
from backend.batch.quarantine import (
    PageProcessingError,
    PipelineStage,
    QuarantineReason,
    failure_record,
)
from backend.batch.runner import main as batch_cli
from backend.batch.store import (
    CheckpointStore,
    CheckpointStoreError,
    PageStatus,
    RunStatus,
    page_id_of,
)
from backend.batch.worker import PageProcessor, _stage
from backend.delivery.reconcile import reconcile_pages, reconcile_run
from backend.errors import RecordValidationError
from backend.ingest import PDFPageStreamer
from backend.models import AuditAction, PageHandle, PageRecord, ReviewStatus

from tests.test_extract_documents import _valid_text_pdf

#: Pages in the fixture corpus (2 blobs). Enough that "one page failed" leaves an
#: obvious majority still flowing (TC-O5-02).
FIXTURE_PAGES = 6


# --------------------------------------------------------------------------- #
# Fixtures + stubs
# --------------------------------------------------------------------------- #
def _blob(path: Path, pages: int, scratch: Path, *, salt: str = "") -> Path:
    """A multi-page text-layer PDF (deterministic, no OCR binary needed)."""
    writer = PdfWriter()
    for i in range(pages):
        single = _valid_text_pdf(
            scratch / f".{path.stem}-{salt}-{i}.pdf",
            f"service retirement application page {i} {salt}",
        )
        writer.append(PdfReader(str(single)))
    with open(path, "wb") as fh:
        writer.write(fh)
    return path


@pytest.fixture()
def input_dir(tmp_path: Path) -> Path:
    d = tmp_path / "input"
    d.mkdir()
    _blob(d / "a.pdf", 4, tmp_path)
    _blob(d / "b.pdf", 2, tmp_path, salt="b")
    return d


class ScriptedProcessor(PageProcessor):
    """A PageProcessor whose per-page outcome is scripted, not classified.

    ``fail_pages`` maps a page id to the exception to raise for it; ``review_pages``
    marks page ids that should come back needing review (so the reconciliation
    equation has a real ``review`` term). ``heal()`` empties the failure map, which
    is how TC-O5-05 models "the underlying issue is now resolved" without touching
    the pipeline.

    A scripted failure is raised **through** :func:`~backend.batch.worker._stage`, so
    it reaches the coordinator stage-tagged exactly as a real stage failure would.
    Raising it bare would test a path production never takes (and would land every
    failure under stage ``unknown``).

    Deliberately does NOT call ``super().__init__`` — no models are needed and
    loading them would make these tests slow and environment-dependent.
    """

    def __init__(
        self,
        *,
        fail_pages: dict[str, BaseException] | None = None,
        fail_stage: PipelineStage = PipelineStage.EXTRACT,
        review_pages: set[str] | None = None,
    ) -> None:
        self.calls: dict[str, int] = {}
        self._lock = threading.Lock()
        self._fail = dict(fail_pages or {})
        self._fail_stage = fail_stage
        self._review = set(review_pages or set())

    def heal(self) -> None:
        """Stop failing: the operator fixed whatever was wrong with the input."""
        with self._lock:
            self._fail.clear()

    def process(
        self,
        handle: PageHandle,
        *,
        classified_at: datetime | None = None,
        text_sink=None,
    ) -> PageRecord:
        pid = page_id_of(handle.source_file_id, handle.source_page_number)
        with self._lock:
            self.calls[pid] = self.calls.get(pid, 0) + 1
            failure = self._fail.get(pid)
        if failure is not None:
            with _stage(self._fail_stage):
                raise failure
        # Mirrors the real processor (S-4): the sidecar line lands before the result
        # is committed, so a quarantined page contributes no text and a page that
        # succeeds always does.
        if text_sink is not None:
            text_sink(pid, f"scripted text for {pid}")
        needs_review = pid in self._review
        return PageRecord(
            source_file_id=handle.source_file_id,
            source_file_name=handle.source_file_name,
            source_page_number=handle.source_page_number,
            document_instance_id=pid,
            page_of_document="1 of 1",
            document_family="Retirement",
            document_type="Service Retirement Application",
            classification_confidence=0.42 if needs_review else 0.95,
            review_status=(
                ReviewStatus.NEEDS_REVIEW if needs_review else ReviewStatus.AUTO_APPROVED
            ),
            classified_at=classified_at or datetime.now(timezone.utc),
            classifier_version="test-v1",
        )


def _store(tmp_path: Path, name: str = "state.db") -> CheckpointStore:
    return CheckpointStore(tmp_path / name)


def _coordinator(
    store: CheckpointStore, tmp_path: Path, *, workers: int = 2, processor=None
) -> BatchCoordinator:
    return BatchCoordinator(
        store,
        config=BatchConfig(worker_count=workers, run_dir=tmp_path / "runs"),
        processor=processor if processor is not None else ScriptedProcessor(),
    )


def _page_ids(input_dir: Path, name: str) -> list[str]:
    """Every page id of one blob, in page order."""
    return [
        page_id_of(h.source_file_id, h.source_page_number)
        for h in PDFPageStreamer(input_dir / name).pages()
    ]


def _reconciliation(run_dir: Path) -> dict:
    return json.loads((run_dir / "reconciliation.json").read_text(encoding="utf-8"))


def _audit(run_dir: Path, action: AuditAction) -> list:
    writer = AuditWriter(audit_db_path(run_dir))
    try:
        return writer.query(action=action.value)
    finally:
        writer.close()


# --------------------------------------------------------------------------- #
# Unit — the failure taxonomy: each stage, and each recognised cause
# --------------------------------------------------------------------------- #
def _bare_processor(**overrides) -> PageProcessor:
    """A real PageProcessor with its expensive collaborators stubbed out.

    Instantiated without ``__init__`` so no classifier weights or OCR engines load;
    ``process()`` itself is the genuine article, which is the point — the stage
    wrapping under test is the one production uses.
    """
    from backend.config import load_settings, load_taxonomy

    proc = object.__new__(PageProcessor)
    proc.settings = load_settings()
    proc.taxonomy = load_taxonomy()
    proc.classifier = overrides.get("classifier")
    proc.ocr_engine = None
    proc.handwriting_engine = None
    proc._select_ocr_candidate = None
    proc._pii = overrides.get("pii")
    return proc


class _StubClassifier:
    def __init__(self, exc: BaseException | None = None) -> None:
        self._exc = exc

    def classify(self, extracted):
        if self._exc is not None:
            raise self._exc
        raise AssertionError("unreachable in these tests")


@pytest.mark.parametrize(
    ("stage", "target", "exc", "expected_reason"),
    [
        # Extract: the specific, recognisable causes O-5 names by example.
        (PipelineStage.EXTRACT, "extract_page",
         TimeoutError("tesseract timed out after 30s"), QuarantineReason.OCR_TIMEOUT),
        (PipelineStage.EXTRACT, "extract_page",
         OSError("cannot identify image file"), QuarantineReason.CORRUPT_IMAGE_DATA),
        (PipelineStage.EXTRACT, "extract_page",
         FileNotFoundError("/gone/a.pdf"), QuarantineReason.SOURCE_FILE_MISSING),
        # An unrecognised extract failure still names its stage.
        (PipelineStage.EXTRACT, "extract_page",
         ValueError("something odd"), QuarantineReason.EXTRACT_FAILED),
        # Tag: a record that fails the D-1 completeness check.
        (PipelineStage.TAG, "build_record",
         RecordValidationError(None, "missing document_type"),
         QuarantineReason.INVALID_PAGE_RECORD),
        (PipelineStage.TAG, "build_record",
         ValueError("bad tag"), QuarantineReason.TAGGING_FAILED),
        (PipelineStage.ROUTE, "route",
         ValueError("bad threshold"), QuarantineReason.ROUTING_FAILED),
    ],
)
def test_unit_each_stage_failure_is_tagged_with_its_stage_and_reason(
    monkeypatch, tmp_path, stage, target, exc, expected_reason
):
    """O-5 Task 6: a failure at each relevant stage yields the right stage + reason."""
    pdf = _valid_text_pdf(tmp_path / "one.pdf", "service retirement application")
    handle = next(iter(PDFPageStreamer(pdf).pages()))

    def _boom(*args, **kwargs):
        raise exc

    # Stages before the one under test must succeed, so the failure is attributed to
    # the stage that actually raised rather than to an earlier short-circuit.
    monkeypatch.setattr(f"backend.batch.worker.{target}", _boom)
    if stage is not PipelineStage.EXTRACT:
        monkeypatch.setattr(
            "backend.batch.worker.extract_page", lambda *a, **k: object()
        )
        monkeypatch.setattr(
            "backend.batch.worker.flag_low_quality", lambda *a, **k: None
        )
    proc = _bare_processor()
    if stage is not PipelineStage.EXTRACT:
        proc.classifier = type(
            "_Ok", (), {"classify": lambda self, e: type("_R", (), {"exception_reason": None})()}
        )()
    if stage is PipelineStage.ROUTE:
        monkeypatch.setattr("backend.batch.worker.build_record", lambda *a, **k: object())
        proc._pii = type(
            "_P", (), {"extract": lambda self, e: type(
                "_R", (), {"member_identifier": None, "member_name": None})()}
        )()

    with pytest.raises(PageProcessingError) as caught:
        proc.process(handle)
    assert caught.value.stage is stage
    assert caught.value.reason is expected_reason
    assert caught.value.original is exc
    # The detail names the exception type, and is what the checkpoint row stores.
    assert type(exc).__name__ in caught.value.failure.detail


def test_unit_classify_stage_failure_is_attributed_to_classify(monkeypatch, tmp_path):
    """The classify stage is broken via the classifier itself, not a patched module."""
    pdf = _valid_text_pdf(tmp_path / "one.pdf", "service retirement application")
    handle = next(iter(PDFPageStreamer(pdf).pages()))
    monkeypatch.setattr("backend.batch.worker.extract_page", lambda *a, **k: object())
    proc = _bare_processor(classifier=_StubClassifier(RuntimeError("model exploded")))

    with pytest.raises(PageProcessingError) as caught:
        proc.process(handle)
    assert caught.value.stage is PipelineStage.CLASSIFY
    assert caught.value.reason is QuarantineReason.CLASSIFIER_FAILED


def test_unit_untagged_exception_still_gets_a_reason():
    """A bare exception (no stage attribution) is still categorised, never blank."""
    record = failure_record(ValueError("boom"))
    assert record.stage is PipelineStage.UNKNOWN
    assert record.reason is QuarantineReason.UNEXPECTED_ERROR
    assert record.detail == "ValueError: boom"


def test_unit_reason_is_read_through_the_cause_chain():
    """A wrapped library error keeps its specific category (`raise ... from exc`)."""
    try:
        try:
            raise FileNotFoundError("/gone/a.pdf")
        except FileNotFoundError as exc:
            raise RuntimeError("extract failed") from exc
    except RuntimeError as exc:
        record = failure_record(exc, stage=PipelineStage.EXTRACT)
    assert record.reason is QuarantineReason.SOURCE_FILE_MISSING


def test_unit_keyboard_interrupt_is_not_quarantined(monkeypatch, tmp_path):
    """An operator stopping the run must not be filed as a bad page."""
    pdf = _valid_text_pdf(tmp_path / "one.pdf", "service retirement application")
    handle = next(iter(PDFPageStreamer(pdf).pages()))

    def _stop(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr("backend.batch.worker.extract_page", _stop)
    with pytest.raises(KeyboardInterrupt):
        _bare_processor().process(handle)


# --------------------------------------------------------------------------- #
# TC-O5-01 / TC-O5-02 — a bad page is quarantined; the wave keeps moving
# --------------------------------------------------------------------------- #
def test_tc_o5_01_page_failure_quarantines_with_a_specific_reason(tmp_path, input_dir):
    doomed = _page_ids(input_dir, "a.pdf")[1]
    store = _store(tmp_path)
    try:
        proc = ScriptedProcessor(fail_pages={doomed: TimeoutError("ocr timed out")})
        coord = _coordinator(store, tmp_path, workers=2, processor=proc)
        summary = coord.start("q1", input_dir)

        assert summary.quarantined == 1
        # The batch CONTINUED and reached a terminal state despite the bad page.
        assert summary.status == RunStatus.COMPLETED.value

        pages = coord.quarantined("q1")
        assert [p.page_id for p in pages] == [doomed]
        entry = pages[0]
        # A specific reason and stage — not a generic "failed" with no detail.
        assert entry.reason == QuarantineReason.OCR_TIMEOUT.value
        assert entry.stage == PipelineStage.EXTRACT.value
        assert entry.attempts == 1
        assert entry.quarantined_at is not None
        assert "TimeoutError" in (entry.detail or "")
        # The source reference an operator (and a retry) needs.
        assert entry.source_file_name == "a.pdf"
        assert entry.source_page_number == 2
        # Grouped counts, which is what makes the list actionable at scale.
        assert store.quarantine_reason_counts("q1") == {
            QuarantineReason.OCR_TIMEOUT.value: 1
        }
    finally:
        store.close()


def test_tc_o5_02_rest_of_the_wave_processes_normally(tmp_path, input_dir):
    doomed = _page_ids(input_dir, "a.pdf")[0]
    store = _store(tmp_path)
    try:
        proc = ScriptedProcessor(fail_pages={doomed: ValueError("corrupt page")})
        coord = _coordinator(store, tmp_path, workers=3, processor=proc)
        summary = coord.start("q2", input_dir)

        assert summary.total_pages == FIXTURE_PAGES
        assert summary.done == FIXTURE_PAGES - 1
        assert summary.quarantined == 1
        assert summary.remaining == 0
        assert summary.status == RunStatus.COMPLETED.value
        # Every other page was processed exactly once and reached the outputs.
        assert len(proc.calls) == FIXTURE_PAGES
        records = [
            json.loads(line)
            for line in (tmp_path / "runs" / "q2" / "page_records.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
        assert len(records) == FIXTURE_PAGES - 1
        # The quarantined page produced no record — which is exactly why it has to be
        # its own term in the reconciliation report (TC-O5-07).
        assert doomed not in {
            page_id_of(r["source_file_id"], r["source_page_number"]) for r in records
        }
    finally:
        store.close()


def test_quarantining_one_page_does_not_stall_a_multi_page_blob(tmp_path, input_dir):
    """Pages after the failure in the SAME blob still process (no per-blob abort)."""
    ids = _page_ids(input_dir, "a.pdf")
    store = _store(tmp_path)
    try:
        proc = ScriptedProcessor(fail_pages={ids[1]: ValueError("bad page")})
        coord = _coordinator(store, tmp_path, workers=1, processor=proc)
        coord.start("q3", input_dir)
        done = {
            row.page_id
            for row in _rows(store, "q3")
            if row.status == PageStatus.DONE.value
        }
        assert ids[2] in done and ids[3] in done
    finally:
        store.close()


def _rows(store: CheckpointStore, run_id: str) -> list:
    from backend.batch.models_db import BatchCheckpointRow

    with store._Session() as s:
        return list(s.query(BatchCheckpointRow).filter_by(run_id=run_id).all())


# --------------------------------------------------------------------------- #
# TC-O5-03 / TC-O5-04 — bulk retry, all and selected
# --------------------------------------------------------------------------- #
def test_tc_o5_03_bulk_retry_all_reattempts_every_quarantined_page(tmp_path, input_dir):
    ids = _page_ids(input_dir, "a.pdf")
    doomed = {ids[0], ids[1], ids[2]}
    store = _store(tmp_path)
    try:
        proc = ScriptedProcessor(
            fail_pages={pid: ValueError("transient") for pid in doomed}
        )
        coord = _coordinator(store, tmp_path, workers=2, processor=proc)
        coord.start("r-all", input_dir)
        assert len(coord.quarantined("r-all")) == 3
        first_pass = dict(proc.calls)

        summary = coord.retry_quarantined("r-all", actor=None)

        # One action re-attempted all three: each doomed page was processed again.
        for pid in doomed:
            assert proc.calls[pid] == first_pass[pid] + 1
        # Pages that already succeeded were NOT reprocessed (F-3 idempotency holds).
        for pid, count in first_pass.items():
            if pid not in doomed:
                assert proc.calls[pid] == count
        assert summary.quarantined == 3  # still failing -> still quarantined
    finally:
        store.close()


def test_tc_o5_04_bulk_retry_selected_leaves_the_others_quarantined(tmp_path, input_dir):
    ids = _page_ids(input_dir, "a.pdf")
    doomed = [ids[0], ids[1], ids[2]]
    store = _store(tmp_path)
    try:
        proc = ScriptedProcessor(
            fail_pages={pid: ValueError("transient") for pid in doomed}
        )
        coord = _coordinator(store, tmp_path, workers=1, processor=proc)
        coord.start("r-sel", input_dir)
        first_pass = dict(proc.calls)

        chosen = doomed[0]
        coord.retry_quarantined("r-sel", page_ids=[chosen], actor=None)

        # Only the selection re-attempted...
        assert proc.calls[chosen] == first_pass[chosen] + 1
        for pid in doomed[1:]:
            assert proc.calls[pid] == first_pass[pid]
        # ...and the unselected pages are untouched: still quarantined, still attempt 1.
        remaining = {q.page_id: q for q in coord.quarantined("r-sel")}
        assert set(remaining) == set(doomed)
        assert remaining[chosen].attempts == 2
        assert all(remaining[pid].attempts == 1 for pid in doomed[1:])
    finally:
        store.close()


def test_retry_rejects_a_page_that_is_not_quarantined_without_retrying_anything(
    tmp_path, input_dir
):
    """A partially-valid selection is refused whole — never "the good half" silently."""
    ids = _page_ids(input_dir, "a.pdf")
    store = _store(tmp_path)
    try:
        proc = ScriptedProcessor(fail_pages={ids[0]: ValueError("bad")})
        coord = _coordinator(store, tmp_path, workers=1, processor=proc)
        coord.start("r-bad", input_dir)
        calls_before = dict(proc.calls)

        with pytest.raises(CheckpointStoreError) as exc:
            coord.retry_quarantined("r-bad", page_ids=[ids[0], ids[3]], actor=None)
        assert ids[3] in str(exc.value)
        assert "nothing was retried" in str(exc.value)
        assert proc.calls == calls_before
        # The valid page is still quarantined at its original attempt count.
        assert coord.quarantined("r-bad")[0].attempts == 1
    finally:
        store.close()


def test_retry_rejects_a_run_with_nothing_quarantined(tmp_path, input_dir):
    """Retry never "succeeds" by doing nothing (the O-2 invalid-target contract)."""
    store = _store(tmp_path)
    try:
        coord = _coordinator(store, tmp_path, workers=1)
        coord.start("clean", input_dir)
        with pytest.raises(CheckpointStoreError, match="no quarantined pages"):
            coord.retry_quarantined("clean", actor=None)
    finally:
        store.close()


def test_retry_rejects_unknown_and_running_runs(tmp_path, input_dir):
    store = _store(tmp_path)
    try:
        coord = _coordinator(store, tmp_path, workers=1)
        with pytest.raises(CheckpointStoreError, match="unknown run_id"):
            coord.retry_quarantined("nope", actor=None)

        ids = _page_ids(input_dir, "a.pdf")
        proc = ScriptedProcessor(fail_pages={ids[0]: ValueError("bad")})
        coord = _coordinator(store, tmp_path, workers=1, processor=proc)
        coord.start("held", input_dir)
        store.mark_running("held")
        with pytest.raises(CheckpointStoreError, match="marked running"):
            coord.retry_quarantined("held", actor=None)
    finally:
        store.close()


# --------------------------------------------------------------------------- #
# TC-O5-05 / TC-O5-06 — retry outcomes: healed vs still broken
# --------------------------------------------------------------------------- #
def test_tc_o5_05_retry_success_clears_quarantine_and_page_proceeds(tmp_path, input_dir):
    doomed = _page_ids(input_dir, "a.pdf")[2]
    store = _store(tmp_path)
    try:
        proc = ScriptedProcessor(fail_pages={doomed: OSError("cannot identify image")})
        coord = _coordinator(store, tmp_path, workers=2, processor=proc)
        coord.start("healed", input_dir)
        assert [q.page_id for q in coord.quarantined("healed")] == [doomed]

        proc.heal()  # the operator fixed the input
        summary = coord.retry_quarantined("healed", actor=None)

        assert coord.quarantined("healed") == []
        assert summary.quarantined == 0
        assert summary.done == FIXTURE_PAGES
        assert summary.status == RunStatus.COMPLETED.value
        # It proceeded through the REST of the pipeline: it has a stored result and it
        # is in the run's page records like any other page.
        assert store.existing_result(doomed) is not None
        records = [
            json.loads(line)
            for line in (tmp_path / "runs" / "healed" / "page_records.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
        assert doomed in {
            page_id_of(r["source_file_id"], r["source_page_number"]) for r in records
        }
        # The attempt history survives the success — it needed two tries.
        row = next(r for r in _rows(store, "healed") if r.page_id == doomed)
        assert row.status == PageStatus.DONE.value
        assert row.quarantine_reason is None
        assert row.quarantine_attempts == 1
    finally:
        store.close()


def test_tc_o5_06_repeated_failure_stays_quarantined_with_an_updated_record(
    tmp_path, input_dir
):
    doomed = _page_ids(input_dir, "a.pdf")[0]
    store = _store(tmp_path)
    try:
        proc = ScriptedProcessor(fail_pages={doomed: TimeoutError("ocr timed out")})
        coord = _coordinator(store, tmp_path, workers=1, processor=proc)
        coord.start("stubborn", input_dir)
        first = coord.quarantined("stubborn")[0]
        assert first.attempts == 1
        assert first.reason == QuarantineReason.OCR_TIMEOUT.value

        # It fails again, and differently — the record must UPDATE, not vanish.
        proc._fail[doomed] = OSError("cannot identify image file")
        coord.retry_quarantined("stubborn", actor=None)

        second = coord.quarantined("stubborn")
        assert [q.page_id for q in second] == [doomed], "must not be silently dropped"
        assert second[0].attempts == 2
        assert second[0].reason == QuarantineReason.CORRUPT_IMAGE_DATA.value
        assert second[0].quarantined_at >= first.quarantined_at

        # A third failure keeps accumulating rather than plateauing.
        coord.retry_quarantined("stubborn", actor=None)
        assert coord.quarantined("stubborn")[0].attempts == 3
    finally:
        store.close()


# --------------------------------------------------------------------------- #
# TC-O5-07 — reconciliation closes with a quarantined page present
# --------------------------------------------------------------------------- #
def test_tc_o5_07_reconciliation_closes_with_tagged_review_and_quarantine(
    tmp_path, input_dir
):
    ids = _page_ids(input_dir, "a.pdf")
    doomed, review = ids[0], {ids[1], ids[2]}
    store = _store(tmp_path)
    try:
        proc = ScriptedProcessor(
            fail_pages={doomed: ValueError("corrupt page")}, review_pages=review
        )
        coord = _coordinator(store, tmp_path, workers=2, processor=proc)
        coord.start("recon", input_dir)

        report = _reconciliation(tmp_path / "runs" / "recon")
        # pages in = tagged + review + quarantine, with NO unaccounted pages.
        assert report["pages_in"] == FIXTURE_PAGES
        assert report["held"] == 2
        assert report["quarantined"] == 1
        assert report["pages_out"] == FIXTURE_PAGES - 3
        assert (
            report["pages_out"] + report["held"] + report["quarantined"]
            == report["pages_in"]
        )
        assert report["remainder"] == 0
        assert report["ok"] is True
        assert report["missing"] == [] and report["extra"] == []
        assert report["duplicated"] == []
        # The category names its pages, not just a count.
        assert report["quarantined_ids"] == [doomed]
        assert report["run_id"] == "recon"
    finally:
        store.close()


def test_reconciliation_without_the_quarantine_term_would_not_close(tmp_path, input_dir):
    """The regression this story fixes: omit quarantine and the page reads as LOST."""
    ids = _page_ids(input_dir, "a.pdf")
    store = _store(tmp_path)
    try:
        proc = ScriptedProcessor(fail_pages={ids[0]: ValueError("boom")})
        coord = _coordinator(store, tmp_path, workers=1, processor=proc)
        coord.start("gap", input_dir)
        from backend.batch.worker import record_from_json

        records = [record_from_json(line) for line in store.results_for_run("gap")]
        page_ids = store.page_ids_for_run("gap")

        without = reconcile_run(page_ids, records)  # no quarantined_ids passed
        assert not without.ok
        assert without.missing == [ids[0]]
        assert without.remainder == 1

        with_term = reconcile_run(page_ids, records, quarantined_ids=[ids[0]])
        assert with_term.ok and with_term.remainder == 0
    finally:
        store.close()


def test_unit_a_page_both_shipped_and_quarantined_is_caught_as_duplicated():
    """Adding a category must not let a page balance the totals twice."""
    report = reconcile_pages(
        input_ids=["f#p1", "f#p2"],
        out_ids=["f#p1", "f#p2"],
        quarantined_ids=["f#p2"],
    )
    assert not report.ok
    assert report.duplicated == ["f#p2"]


def test_unit_interrupted_run_does_not_pretend_to_close():
    """An unfinished batch reports its unprocessed pages rather than looking closed."""
    report = reconcile_pages(input_ids=["f#p1", "f#p2"], out_ids=["f#p1"])
    assert not report.ok
    assert report.missing == ["f#p2"]
    assert "quarantined" in report.to_text()


def test_delivery_reconcile_accepts_quarantined_pages(tmp_path):
    """The package path shares the calculation: quarantine closes there too."""
    from backend.delivery.reconcile import reconcile_report
    from backend.delivery.split import SplitResult

    record = PageRecord(
        source_file_id="abc",
        source_file_name="a.pdf",
        source_page_number=1,
        document_instance_id="abc#p1",
        page_of_document="1 of 1",
        document_family="Retirement",
        document_type="Service Retirement Application",
        classification_confidence=0.9,
        review_status=ReviewStatus.AUTO_APPROVED,
        classified_at=datetime.now(timezone.utc),
        classifier_version="t",
    )
    empty = SplitResult(documents=[], held_documents=[], dropped_pages=[], skipped_pages=[])
    report = reconcile_report([record], empty, quarantined_ids=["abc#p2"])
    # The one record is unaccounted (nothing was split), but the quarantined page IS.
    assert report.quarantined == 1
    assert report.pages_in == 2
    assert report.missing == ["abc#p1"]


# --------------------------------------------------------------------------- #
# TC-O5-08 — the audit trail covers quarantine and retry
# --------------------------------------------------------------------------- #
def test_tc_o5_08_quarantine_and_retry_events_are_audited(tmp_path, input_dir):
    doomed = _page_ids(input_dir, "a.pdf")[1]
    handles = list(PDFPageStreamer(input_dir / "a.pdf").pages())
    store = _store(tmp_path)
    try:
        proc = ScriptedProcessor(fail_pages={doomed: TimeoutError("ocr timed out")})
        coord = _coordinator(store, tmp_path, workers=1, processor=proc)
        coord.start("audited", input_dir)
        run_dir = tmp_path / "runs" / "audited"

        quarantines = _audit(run_dir, AuditAction.PAGE_QUARANTINED)
        assert len(quarantines) == 1
        entry = quarantines[0]
        # Page-scoped, with the stage and the failure category (never the detail).
        assert entry.page_id == doomed
        assert entry.before_value == PipelineStage.EXTRACT.value
        assert entry.after_value == QuarantineReason.OCR_TIMEOUT.value
        assert entry.outcome == "quarantined#1"
        assert entry.actor_id == SYSTEM_ACTOR
        assert entry.confidence is None
        assert "TimeoutError" not in json.dumps(
            {"a": entry.before_value, "b": entry.after_value, "c": entry.outcome}
        )

        proc.heal()
        coord.retry_quarantined("audited", actor=None)

        retries = _audit(run_dir, AuditAction.PAGE_RETRIED)
        assert len(retries) == 1
        retry = retries[0]
        assert retry.page_id == doomed
        # What was retried, and why it had been quarantined.
        assert retry.before_value == QuarantineReason.OCR_TIMEOUT.value
        assert retry.after_value == "audited"
        assert retry.outcome == "retry#1"
        assert retry.actor_id == SYSTEM_ACTOR

        # Both entries ride the standard hash-chained substrate — no one-off log.
        writer = AuditWriter(audit_db_path(run_dir))
        try:
            assert writer.verify_chain()
        finally:
            writer.close()
        assert handles  # fixture sanity: the blob really had pages
    finally:
        store.close()


def test_repeated_failure_audits_each_attempt_distinctly(tmp_path, input_dir):
    """A page that fails twice leaves two entries, ordinal-numbered (not one)."""
    doomed = _page_ids(input_dir, "a.pdf")[0]
    store = _store(tmp_path)
    try:
        proc = ScriptedProcessor(fail_pages={doomed: ValueError("boom")})
        coord = _coordinator(store, tmp_path, workers=1, processor=proc)
        coord.start("twice", input_dir)
        coord.retry_quarantined("twice", actor=None)

        entries = _audit(tmp_path / "runs" / "twice", AuditAction.PAGE_QUARANTINED)
        assert [e.outcome for e in entries] == ["quarantined#1", "quarantined#2"]
    finally:
        store.close()


# --------------------------------------------------------------------------- #
# The operator surface: `quarantine` and `retry` on the existing batch CLI
# --------------------------------------------------------------------------- #
def _common(tmp_path: Path) -> list[str]:
    return ["--state-db", str(tmp_path / "cli.db")]


class _CliRun:
    """A CLI-driven run with one deliberately broken page, plus a way to fix it.

    ``heal()`` exists because the injected failure is a patch on the REAL
    :class:`~backend.batch.worker.PageProcessor` that stays in place for the whole
    test — so a retry would otherwise re-fail. Healing models the operator resolving
    the underlying problem between the quarantine and the retry.
    """

    def __init__(self, page_id: str, broken: set[str]) -> None:
        self.page_id = page_id
        self._broken = broken

    def heal(self) -> None:
        self._broken.clear()


@pytest.fixture()
def cli_env(tmp_path, monkeypatch, input_dir) -> _CliRun:
    """A completed run with one quarantined page, driven through the real CLI."""
    monkeypatch.setenv("BATCH_WORKER_COUNT", "1")
    monkeypatch.setenv("BATCH_RUN_DIR", str(tmp_path / "runs"))
    doomed = _page_ids(input_dir, "a.pdf")[0]
    broken = {doomed}

    real_process = PageProcessor.process

    def _fail_one(self, handle, *, classified_at=None, text_sink=None):
        pid = page_id_of(handle.source_file_id, handle.source_page_number)
        if pid in broken:
            with _stage(PipelineStage.EXTRACT):
                raise TimeoutError("ocr timed out")
        return real_process(self, handle, classified_at=classified_at, text_sink=text_sink)

    monkeypatch.setattr(PageProcessor, "process", _fail_one)
    rc = batch_cli(["start", "--input", str(input_dir), "--run-id", "c1", *_common(tmp_path)])
    assert rc == 0
    return _CliRun(doomed, broken)


def test_cli_quarantine_lists_pages_with_reasons(tmp_path, cli_env, capsys):
    capsys.readouterr()
    rc = batch_cli(["quarantine", "--run-id", "c1", *_common(tmp_path)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "1 quarantined page(s)" in out
    assert QuarantineReason.OCR_TIMEOUT.value in out
    assert cli_env.page_id in out
    # The list points at its own remedy — one action for all, one for a subset.
    assert "retry all" in out and "retry selected" in out


def test_cli_quarantine_json_is_machine_readable(tmp_path, cli_env, capsys):
    capsys.readouterr()
    rc = batch_cli(["quarantine", "--run-id", "c1", "--json", *_common(tmp_path)])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["quarantined"] == 1
    assert payload["reasons"] == {QuarantineReason.OCR_TIMEOUT.value: 1}
    page = payload["pages"][0]
    assert page["page_id"] == cli_env.page_id
    assert page["reason"] == QuarantineReason.OCR_TIMEOUT.value
    assert page["stage"] == PipelineStage.EXTRACT.value
    assert page["attempts"] == 1


def test_cli_status_reports_the_quarantine_breakdown(tmp_path, cli_env, capsys):
    capsys.readouterr()
    assert batch_cli(["status", "--run-id", "c1", *_common(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "quarantined : 1" in out
    assert QuarantineReason.OCR_TIMEOUT.value in out
    assert "retry with:" in out


def test_cli_retry_requires_an_explicit_scope(tmp_path, cli_env, capsys):
    """`retry --run-id X` alone is ambiguous, so argparse refuses it."""
    with pytest.raises(SystemExit) as exc:
        batch_cli(["retry", "--run-id", "c1", *_common(tmp_path)])
    assert exc.value.code == 2


def test_cli_retry_all_reprocesses_the_quarantined_page(tmp_path, cli_env, capsys):
    cli_env.heal()  # the operator fixed the underlying problem
    capsys.readouterr()
    rc = batch_cli(["retry", "--run-id", "c1", "--all", *_common(tmp_path)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "retried all quarantined pages of run c1" in out
    assert batch_cli(["quarantine", "--run-id", "c1", *_common(tmp_path)]) == 0
    assert "0 quarantined page(s)" in capsys.readouterr().out


def test_cli_retry_selected_names_its_scope(tmp_path, cli_env, capsys):
    capsys.readouterr()
    rc = batch_cli(
        ["retry", "--run-id", "c1", "--page-id", cli_env.page_id, *_common(tmp_path)]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "1 selected page(s)" in out
    # Still broken, so it is still quarantined — with the repeat visible.
    assert "still quarantined: 1" in out


def test_cli_retry_reports_an_invalid_target_and_changes_nothing(tmp_path, cli_env, capsys):
    capsys.readouterr()
    rc = batch_cli(
        ["retry", "--run-id", "c1", "--page-id", "nosuch#p9", *_common(tmp_path)]
    )
    assert rc == 1
    assert "not quarantined" in capsys.readouterr().err
    assert batch_cli(["quarantine", "--run-id", "c1", *_common(tmp_path)]) == 0
    assert "1 quarantined page(s)" in capsys.readouterr().out


def test_cli_quarantine_rejects_an_unknown_run(tmp_path, capsys):
    rc = batch_cli(["quarantine", "--run-id", "nope", *_common(tmp_path)])
    assert rc == 1
    assert "unknown run_id" in capsys.readouterr().err
