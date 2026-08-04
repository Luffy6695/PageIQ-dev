"""K-1 integration tests — coordinator + worker pool over the real pipeline.

Two tiers:

* **Fast/deterministic** — a stub :class:`PageProcessor` that records how many
  times each page was classified. This lets the concurrency (AC1), resume (AC2),
  idempotency (AC3), single-worker-equivalence (AC7), and metrics (AC10) checks run
  without OCR binaries and without depending on classifier output.
* **End-to-end** — the REAL wired pipeline over generated text-layer PDFs, so a
  batch run produces the same page records the sequential orchestrator would (the
  regression guard on the v1 classification path).
"""
from __future__ import annotations

import threading
from datetime import datetime, timezone
from pathlib import Path

import pytest
from pypdf import PdfReader, PdfWriter

from backend.batch.config import BatchConfig
from backend.batch.coordinator import BatchCoordinator
from backend.batch.store import CheckpointStore, PageStatus, RunStatus, page_id_of
from backend.batch.worker import PageProcessor, record_from_json
from backend.models import PageHandle, PageRecord, ReviewStatus
from backend.orchestrator import Pipeline

from tests.test_extract_documents import _valid_text_pdf


# --------------------------------------------------------------------------- #
# A deterministic stub processor: counts classifications per page.
# --------------------------------------------------------------------------- #
class CountingProcessor(PageProcessor):
    """A PageProcessor that fabricates a record and counts calls per page.

    Bypasses the real classifier/OCR so the coordinator's orchestration logic can
    be tested fast and deterministically. Thread-safe call counter.
    """

    def __init__(self, *, fail_pages: set[str] | None = None, delay: float = 0.0):
        # Deliberately DO NOT call super().__init__ (no models needed).
        self.calls: dict[str, int] = {}
        self._lock = threading.Lock()
        self._fail = fail_pages or set()
        self._delay = delay

    def process(
        self,
        handle: PageHandle,
        *,
        classified_at: datetime | None = None,
        text_sink=None,
    ) -> PageRecord:
        pid = page_id_of(handle.source_file_id, handle.source_page_number)
        # Stand in for the real extractor's text so the S-4 sidecar is exercised.
        if text_sink is not None:
            text_sink(pid, f"stub text for {pid}")
        if self._delay:
            import time

            time.sleep(self._delay)
        with self._lock:
            self.calls[pid] = self.calls.get(pid, 0) + 1
        if pid in self._fail:
            raise ValueError(f"synthetic classifier failure for {pid}")
        return PageRecord(
            source_file_id=handle.source_file_id,
            source_file_name=handle.source_file_name,
            source_page_number=handle.source_page_number,
            document_instance_id=pid,
            page_of_document="1 of 1",
            document_family="Retirement",
            document_type="Service Retirement Application",
            classification_confidence=0.95,
            review_status=ReviewStatus.AUTO_APPROVED,
            classified_at=classified_at or datetime.now(timezone.utc),
            classifier_version="test-v1",
        )


def _blob(input_dir: Path, name: str, pages: int, tmp_path: Path) -> None:
    """Write a multi-page text PDF into input_dir."""
    writer = PdfWriter()
    for i in range(pages):
        single = _valid_text_pdf(tmp_path / f".{name}-{i}.pdf", f"{name} page {i} service retirement")
        writer.append(PdfReader(str(single)))
    with open(input_dir / name, "wb") as fh:
        writer.write(fh)


@pytest.fixture()
def input_dir(tmp_path: Path) -> Path:
    d = tmp_path / "input"
    d.mkdir()
    _blob(d, "a.pdf", 4, tmp_path)
    _blob(d, "b.pdf", 3, tmp_path)
    _blob(d, "c.pdf", 3, tmp_path)  # 10 pages total
    return d


def _make(tmp_path: Path, workers: int, processor: PageProcessor) -> tuple[CheckpointStore, BatchCoordinator]:
    store = CheckpointStore(tmp_path / "batch.db")
    cfg = BatchConfig(worker_count=workers, run_dir=tmp_path / "runs")
    coord = BatchCoordinator(store, config=cfg, processor=processor)
    return store, coord


# --------------------------------------------------------------------------- #
# AC1 — each page classified exactly once across N workers
# --------------------------------------------------------------------------- #
def test_ac1_each_page_classified_exactly_once(tmp_path, input_dir):
    proc = CountingProcessor()
    store, coord = _make(tmp_path, workers=4, processor=proc)
    try:
        summary = coord.start("run-ac1", input_dir)
    finally:
        store.close()
    assert summary.total_pages == 10
    assert summary.done == 10
    assert summary.status == RunStatus.COMPLETED.value
    assert all(count == 1 for count in proc.calls.values())
    assert len(proc.calls) == 10  # every page seen, none twice


# --------------------------------------------------------------------------- #
# AC2 — resume processes only the remaining unfinished pages
# --------------------------------------------------------------------------- #
def test_ac2_resume_only_processes_remaining(tmp_path, input_dir):
    # Simulate a kill after 4 of 10 pages finished: 4 pages are 'done' with saved
    # results; the other 6 never ran (checkpoint 'pending', no result row). On
    # resume, only those 6 unfinished pages are processed (AC2). The 4 finished
    # ones are neither reprocessed nor even re-touched.
    store = CheckpointStore(tmp_path / "batch.db")
    try:
        cfg = BatchConfig(worker_count=4, run_dir=tmp_path / "runs")
        coord = BatchCoordinator(store, config=cfg, processor=CountingProcessor())
        coord.start("run-ac2", input_dir)

        # Roll 6 pages back to a never-started state: pending + drop their results,
        # exactly as a crash before they were processed would leave the store.
        from backend.batch.models_db import BatchCheckpointRow, BatchPageResultRow

        with store._Session.begin() as s:
            rows = s.query(BatchCheckpointRow).filter_by(run_id="run-ac2").all()
            for row in rows[:6]:
                row.status = PageStatus.PENDING.value
                row.completed_at = None
                res = s.get(BatchPageResultRow, row.page_id)
                if res is not None:
                    s.delete(res)
        store.set_run_status("run-ac2", RunStatus.INTERRUPTED)

        proc2 = CountingProcessor()
        coord2 = BatchCoordinator(store, config=cfg, processor=proc2)
        summary = coord2.resume("run-ac2")
        # Exactly the 6 unfinished pages were (re)classified; the 4 done pages were
        # not re-run — resume touches only the remaining work.
        assert len(proc2.calls) == 6
        assert summary.done == 10
        assert summary.status == RunStatus.COMPLETED.value
    finally:
        store.close()


def test_ac2_resume_after_partial_kill_reprocesses_leftover(tmp_path, input_dir):
    """A page left 'processing' (claimed by a crashed worker) is reset + reprocessed."""
    store = CheckpointStore(tmp_path / "batch.db")
    try:
        cfg = BatchConfig(worker_count=1, run_dir=tmp_path / "runs")
        coord = BatchCoordinator(store, config=cfg, processor=CountingProcessor())
        coord.start("run-partial", input_dir)

        # Simulate one page abandoned mid-flight (claimed, crashed before saving a
        # result) + interruption: checkpoint 'processing', its result row dropped.
        from backend.batch.models_db import BatchCheckpointRow, BatchPageResultRow

        with store._Session.begin() as s:
            row = s.query(BatchCheckpointRow).filter_by(run_id="run-partial").first()
            row.status = PageStatus.PROCESSING.value
            row.worker_id = "dead"
            res = s.get(BatchPageResultRow, row.page_id)
            if res is not None:
                s.delete(res)
        store.set_run_status("run-partial", RunStatus.INTERRUPTED)

        proc2 = CountingProcessor()
        coord2 = BatchCoordinator(store, config=cfg, processor=proc2)
        summary = coord2.resume("run-partial")
        assert len(proc2.calls) == 1  # only the abandoned page reprocessed
        assert summary.done == 10
    finally:
        store.close()


# --------------------------------------------------------------------------- #
# AC3 — a page already classified is not re-run
# --------------------------------------------------------------------------- #
def test_ac3_preclassified_page_skips_classifier(tmp_path, input_dir):
    store = CheckpointStore(tmp_path / "batch.db")
    try:
        # Pre-seed a result for one page (as if a previous run classified it).
        first_pdf = sorted(input_dir.glob("*.pdf"))[0]
        from backend.ingest import PDFPageStreamer

        handle = next(iter(PDFPageStreamer(first_pdf).pages()))
        pid = page_id_of(handle.source_file_id, handle.source_page_number)
        store.save_result(
            pid,
            source_file_id=handle.source_file_id,
            source_page_number=handle.source_page_number,
            predicted_type="Preclassified",
            document_family="Retirement",
            classification_confidence=0.99,
            record_json=PageRecord(
                source_file_id=handle.source_file_id,
                source_file_name=handle.source_file_name,
                source_page_number=handle.source_page_number,
                document_instance_id=pid,
                page_of_document="1 of 1",
                document_family="Retirement",
                document_type="Preclassified",
                classification_confidence=0.99,
                review_status=ReviewStatus.AUTO_APPROVED,
                classified_at=datetime.now(timezone.utc),
                classifier_version="prior",
            ).model_dump_json(),
            classified_at=None,
            classifier_version="prior",
            run_id="prior-run",
        )

        proc = CountingProcessor()
        cfg = BatchConfig(worker_count=2, run_dir=tmp_path / "runs")
        coord = BatchCoordinator(store, config=cfg, processor=proc)
        summary = coord.start("run-ac3", input_dir)

        assert summary.done == 10
        assert summary.reused == 1  # the pre-seeded page
        assert pid not in proc.calls  # classifier NOT called for it
        assert len(proc.calls) == 9
    finally:
        store.close()


# --------------------------------------------------------------------------- #
# AC6 — all pages terminal -> run completed
# --------------------------------------------------------------------------- #
def test_ac6_completed_when_all_terminal_including_quarantined(tmp_path, input_dir):
    from backend.ingest import PDFPageStreamer

    first_pdf = sorted(input_dir.glob("*.pdf"))[0]
    handle = next(iter(PDFPageStreamer(first_pdf).pages()))
    fail_pid = page_id_of(handle.source_file_id, handle.source_page_number)

    proc = CountingProcessor(fail_pages={fail_pid})
    store, coord = _make(tmp_path, workers=3, processor=proc)
    try:
        summary = coord.start("run-ac6", input_dir)
        assert summary.quarantined == 1
        assert summary.done == 9
        assert summary.status == RunStatus.COMPLETED.value  # quarantined is terminal
    finally:
        store.close()


# --------------------------------------------------------------------------- #
# AC7 — single-worker output matches multi-worker (order-independent equivalence)
# --------------------------------------------------------------------------- #
def test_ac7_single_worker_matches_parallel(tmp_path, input_dir):
    fixed_ts = datetime(2026, 7, 22, 12, 0, 0, tzinfo=timezone.utc)

    def run(workers: int, run_id: str) -> set[str]:
        store = CheckpointStore(tmp_path / f"batch-{run_id}.db")
        try:
            cfg = BatchConfig(worker_count=workers, run_dir=tmp_path / f"runs-{run_id}")
            coord = BatchCoordinator(store, config=cfg, processor=CountingProcessor())
            coord.start(run_id, input_dir, run_timestamp=fixed_ts)
            jsonl = (tmp_path / f"runs-{run_id}" / run_id / "page_records.jsonl").read_text()
        finally:
            store.close()
        return {line for line in jsonl.splitlines() if line.strip()}

    one = run(1, "single")
    many = run(8, "octo")
    assert one == many  # same records regardless of parallelism


# --------------------------------------------------------------------------- #
# AC10 — pages/hour computed and stored with run history
# --------------------------------------------------------------------------- #
def test_ac10_pages_per_hour_stored(tmp_path, input_dir):
    proc = CountingProcessor()
    store, coord = _make(tmp_path, workers=4, processor=proc)
    try:
        summary = coord.start("run-ac10", input_dir)
        assert summary.pages_per_hour > 0
        run = store.get_run("run-ac10")
        assert run.pages_per_hour is not None and run.pages_per_hour > 0
        assert run.duration_seconds is not None
        assert run.total_pages == 10
        assert run.worker_count == 4  # worker count stored in run history
    finally:
        store.close()


# --------------------------------------------------------------------------- #
# Error handling — start for an already-running run is rejected
# --------------------------------------------------------------------------- #
def test_start_rejects_already_running_run(tmp_path, input_dir):
    store = CheckpointStore(tmp_path / "batch.db")
    try:
        from backend.batch.store import CheckpointStoreError

        store.create_run("busy", "b", worker_count=1)
        store.mark_running("busy")
        cfg = BatchConfig(worker_count=1, run_dir=tmp_path / "runs")
        coord = BatchCoordinator(store, config=cfg, processor=CountingProcessor())
        with pytest.raises(CheckpointStoreError):
            coord.start("busy", input_dir)
    finally:
        store.close()


# --------------------------------------------------------------------------- #
# End-to-end — REAL pipeline; batch records match the sequential orchestrator
# --------------------------------------------------------------------------- #
def test_end_to_end_batch_matches_sequential_records(tmp_path, input_dir):
    # Sequential baseline: the orchestrator over the same input.
    seq = Pipeline().run(input_dir, tmp_path / "seq_out")
    seq_by_page = {
        (r.source_file_id, r.source_page_number): r.document_type for r in seq.records
    }

    store = CheckpointStore(tmp_path / "batch.db")
    try:
        cfg = BatchConfig(worker_count=4, run_dir=tmp_path / "runs")
        coord = BatchCoordinator(store, config=cfg)  # real PageProcessor
        summary = coord.start("run-e2e", input_dir)
        assert summary.done == 10

        records = [
            record_from_json(line)
            for line in (tmp_path / "runs" / "run-e2e" / "page_records.jsonl")
            .read_text()
            .splitlines()
            if line.strip()
        ]
        batch_by_page = {
            (r.source_file_id, r.source_page_number): r.document_type for r in records
        }
        # Same per-page classification as the sequential path (v1 regression guard).
        assert batch_by_page == seq_by_page
    finally:
        store.close()
