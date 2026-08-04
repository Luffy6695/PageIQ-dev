"""K-1 unit tests — the checkpoint store's concurrency-critical primitives.

Exercises the store in isolation (no pipeline, no PDFs): atomic page claim under
concurrent threads, idempotency lookup, stale-worker reclaim, resume reset, run
state machine, and progress aggregation. A per-test SQLite file (``tmp_path``)
gives isolation, matching tests/test_auth_session.py.
"""
from __future__ import annotations

import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from backend.batch.quarantine import FailureRecord, PipelineStage, QuarantineReason
from backend.batch.store import (
    CheckpointStore,
    CheckpointStoreError,
    ClaimedPage,
    RunStatus,
    page_id_of,
)


def _failure(
    reason: QuarantineReason = QuarantineReason.CLASSIFIER_FAILED,
    stage: PipelineStage = PipelineStage.CLASSIFY,
) -> FailureRecord:
    return FailureRecord(stage=stage, reason=reason, detail="ValueError: boom")


def _pages(run_id: str, n: int) -> list[ClaimedPage]:
    return [
        ClaimedPage(
            run_id=run_id,
            page_id=page_id_of(f"file{i:03d}", 1),
            source_file_id=f"file{i:03d}",
            source_file_name=f"file{i:03d}.pdf",
            source_file_path=f"/in/file{i:03d}.pdf",
            source_page_number=1,
        )
        for i in range(n)
    ]


@pytest.fixture()
def store(tmp_path: Path) -> CheckpointStore:
    s = CheckpointStore(tmp_path / "batch.db")
    try:
        yield s
    finally:
        s.close()


# --------------------------------------------------------------------------- #
# Run state machine
# --------------------------------------------------------------------------- #
def test_create_run_and_reject_duplicate(store: CheckpointStore):
    run = store.create_run("r1", "batch-A", worker_count=4)
    assert run.status == RunStatus.PENDING.value
    assert run.worker_count == 4
    with pytest.raises(CheckpointStoreError):
        store.create_run("r1", "batch-A", worker_count=4)


def test_run_status_transitions_stamp_completed(store: CheckpointStore):
    store.create_run("r1", "b", worker_count=1)
    store.mark_running("r1")
    assert store.get_run("r1").status == RunStatus.RUNNING.value
    store.set_run_status("r1", RunStatus.COMPLETED)
    done = store.get_run("r1")
    assert done.status == RunStatus.COMPLETED.value
    assert done.completed_at is not None


# --------------------------------------------------------------------------- #
# Atomic claim — each page claimed exactly once (AC1)
# --------------------------------------------------------------------------- #
def test_claim_hands_each_page_out_once(store: CheckpointStore):
    store.create_run("r1", "b", worker_count=1)
    store.enqueue_pages("r1", _pages("r1", 5))
    claimed = []
    while (c := store.claim_next_page("r1", "w0")) is not None:
        claimed.append(c.page_id)
    assert len(claimed) == 5
    assert len(set(claimed)) == 5  # no page handed out twice
    # Queue is now drained.
    assert store.claim_next_page("r1", "w0") is None


def test_concurrent_claims_never_double_assign(tmp_path: Path):
    """4 threads hammer claim_next_page over 100 pages -> each claimed exactly once."""
    store = CheckpointStore(tmp_path / "batch.db")
    try:
        store.create_run("r1", "b", worker_count=4)
        store.enqueue_pages("r1", _pages("r1", 100))

        claimed: list[str] = []
        lock = threading.Lock()
        start = threading.Barrier(4)

        def worker(wid: str) -> None:
            start.wait()
            while (c := store.claim_next_page("r1", wid)) is not None:
                with lock:
                    claimed.append(c.page_id)

        threads = [threading.Thread(target=worker, args=(f"w{i}",)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(claimed) == 100
        assert len(set(claimed)) == 100  # AC1: exactly once, no duplicates
    finally:
        store.close()


def test_enqueue_is_idempotent(store: CheckpointStore):
    store.create_run("r1", "b", worker_count=1)
    pages = _pages("r1", 3)
    assert store.enqueue_pages("r1", pages) == 3
    # Re-enqueuing the same pages inserts nothing new (no reset).
    assert store.enqueue_pages("r1", pages) == 0


# --------------------------------------------------------------------------- #
# Idempotency (AC3)
# --------------------------------------------------------------------------- #
def test_existing_result_backs_idempotency(store: CheckpointStore):
    pid = page_id_of("file000", 1)
    assert store.existing_result(pid) is None
    store.save_result(
        pid,
        source_file_id="file000",
        source_page_number=1,
        predicted_type="Retirement Application",
        document_family="Retirement",
        classification_confidence=0.9,
        record_json="{}",
        classified_at=None,
        classifier_version="v1",
        run_id="r0",
    )
    got = store.existing_result(pid)
    assert got is not None
    assert got.predicted_type == "Retirement Application"


# --------------------------------------------------------------------------- #
# Stale reclaim (AC4) + resume reset (AC2)
# --------------------------------------------------------------------------- #
def test_reclaim_stale_resets_only_expired_processing(store: CheckpointStore):
    store.create_run("r1", "b", worker_count=1)
    store.enqueue_pages("r1", _pages("r1", 2))
    now = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    # Claim both, one long ago (stale), one just now (fresh).
    old = now - timedelta(seconds=600)
    c1 = store.claim_next_page("r1", "w0", now=old)
    c2 = store.claim_next_page("r1", "w1", now=now)
    assert c1 is not None and c2 is not None

    reclaimed = store.reclaim_stale("r1", timeout_seconds=300, now=now)
    assert reclaimed == 1  # only the 600s-old claim is stale
    prog = store.progress("r1", now=now)
    assert prog.processing == 1  # the fresh one still held
    assert prog.pending == 1  # the stale one is claimable again


def test_reset_processing_to_pending_on_resume(store: CheckpointStore):
    store.create_run("r1", "b", worker_count=1)
    store.enqueue_pages("r1", _pages("r1", 3))
    store.claim_next_page("r1", "w0")
    store.claim_next_page("r1", "w0")
    reset = store.reset_processing_to_pending("r1")
    assert reset == 2
    prog = store.progress("r1")
    assert prog.pending == 3 and prog.processing == 0


# --------------------------------------------------------------------------- #
# Progress aggregation (AC5) + terminal detection (AC6)
# --------------------------------------------------------------------------- #
def test_progress_counts_and_terminal(store: CheckpointStore):
    store.create_run("r1", "b", worker_count=2)
    store.enqueue_pages("r1", _pages("r1", 4))
    c1 = store.claim_next_page("r1", "w0")
    c2 = store.claim_next_page("r1", "w1")
    store.mark_done("r1", c1.page_id)
    store.quarantine_page("r1", c2.page_id, _failure())

    prog = store.progress("r1")
    assert prog.total == 4
    assert prog.done == 1
    assert prog.quarantined == 1
    assert prog.pending == 2
    assert prog.worker_count == 2
    assert not prog.remaining_terminal()  # 2 still pending

    # Drain the rest -> all terminal (AC6 condition).
    while (c := store.claim_next_page("r1", "w0")) is not None:
        store.mark_done("r1", c.page_id)
    assert store.progress("r1").remaining_terminal()


def test_metrics_persist_with_run_history(store: CheckpointStore):
    store.create_run("r1", "b", worker_count=8)
    store.record_metrics("r1", total_pages=1000, duration_seconds=100.0, pages_per_hour=36000.0)
    run = store.get_run("r1")
    assert run.total_pages == 1000
    assert run.pages_per_hour == pytest.approx(36000.0)
    assert run.duration_seconds == pytest.approx(100.0)
