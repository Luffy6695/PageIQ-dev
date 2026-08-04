"""O-4 — wave management: schema, state machine, accounting, throughput, archive.

Mapped to the story's acceptance criteria (docs/V11_STORIES_R1_O4_O5_O6.md):

* AC-O4-1  a wave is durable, enrols its blobs, and reports its size before running
* AC-O4-2  the status machine permits only legal transitions, and audits each one
* AC-O4-3  page accounting closes exactly, quarantine bucket included
* AC-O4-4  throughput is stored and aggregated across the wave's runs
* AC-O4-5  the CLI surface, including --json
* AC-O4-6  archive reclaims bulk but NEVER the manifest/reconciliation/audit
* AC-O4-7  the read API matches the CLI payload and is role-gated
* AC-O4-8  status/list are constant-work reads — no scan of batch_checkpoint
* AC-O4-9  a run started without a wave still works and leaves wave_id NULL
* AC-O4-10 migration round-trips; the audit chain still verifies
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from backend.batch.models_db import BatchCheckpointRow, BatchPageResultRow, BatchRunRow
from backend.batch.store import CheckpointStore, PageStatus, RunStatus
from backend.batch.wave_service import (
    RETAINED_ARTIFACTS,
    archive_wave,
    create_wave,
    scan_blobs,
    transition_wave,
)
from backend.batch.waves import WaveBlob, WaveError, WaveStatus, WaveStore

FIXTURES = Path(__file__).resolve().parent.parent / "test.docs"


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
@pytest.fixture()
def db(tmp_path) -> str:
    """A dedicated SQLite file so each test gets an isolated wave + batch store."""
    return str(tmp_path / "waves.db")


@pytest.fixture()
def store(db):
    s = WaveStore(db)
    yield s
    s.close()


def _blob(wave_id: str, n: int, pages: int = 5) -> WaveBlob:
    return WaveBlob(
        wave_id=wave_id,
        source_file_id=f"hash{n}",
        source_file_name=f"blob_{n}.pdf",
        source_file_path=f"/in/blob_{n}.pdf",
        page_count=pages,
        status="pending",
    )


def _seed_run(db: str, wave_id: str, run_id: str, *, done: int, error: int, pending: int):
    """Create a run bound to ``wave_id`` with a known checkpoint distribution."""
    cp = CheckpointStore(db)
    cp.create_run(run_id, wave_id, worker_count=2, input_dir="/in")
    rows = []
    idx = 0
    for status, count in (
        (PageStatus.DONE, done),
        (PageStatus.ERROR, error),
        (PageStatus.PENDING, pending),
    ):
        for _ in range(count):
            rows.append((f"p{idx}", status))
            idx += 1
    with cp._Session.begin() as s:  # direct seeding: we are testing accounting, not the pool
        for page_id, status in rows:
            s.add(
                BatchCheckpointRow(
                    run_id=run_id,
                    page_id=page_id,
                    status=status.value,
                    source_file_id="hash1",
                    source_file_name="blob_1.pdf",
                    source_file_path="/in/blob_1.pdf",
                    source_page_number=1,
                )
            )
        run = s.get(BatchRunRow, run_id)
        run.wave_id = wave_id
        run.total_pages = done + error + pending
        run.duration_seconds = 10.0
        run.status = RunStatus.COMPLETED.value
    cp.close()


# --------------------------------------------------------------------------- #
# AC-O4-1 — a wave is durable and knows its size up front
# --------------------------------------------------------------------------- #
def test_create_enrols_blobs_and_totals_pages(store):
    state = store.create(
        "w1", "fixture wave", blobs=[_blob("w1", 1, 5), _blob("w1", 2, 7)]
    )
    assert state.status == WaveStatus.QUEUED.value
    assert state.pages_total == 12          # known BEFORE anything runs
    assert state.pages_remaining == 12
    assert len(store.blobs("w1")) == 2


def test_wave_survives_a_new_store_instance(db):
    s1 = WaveStore(db)
    s1.create("w1", "persisted", blobs=[_blob("w1", 1)])
    s1.close()
    s2 = WaveStore(db)
    assert s2.require("w1").name == "persisted"
    s2.close()


def test_duplicate_wave_id_is_refused(store):
    store.create("w1", "first")
    with pytest.raises(WaveError, match="already exists"):
        store.create("w1", "second")


def test_unknown_wave_raises_a_named_error(store):
    with pytest.raises(WaveError, match="unknown wave_id"):
        store.require("nope")


def test_scan_blobs_reads_real_page_counts_from_the_fixture_corpus():
    blobs = scan_blobs(FIXTURES, "w1")
    assert len(blobs) == 4                       # blob_01..blob_04
    assert all(b.page_count > 0 for b in blobs)
    assert sum(b.page_count for b in blobs) == 37


def test_create_wave_refuses_an_empty_directory(store, tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(WaveError, match="no readable PDF blobs"):
        create_wave(store, "empty wave", empty)


def test_byte_identical_duplicates_collapse_at_enrolment(store, tmp_path):
    """The same document delivered twice must enrol once, not crash the wave.

    Regression guard for a real defect: duplicated blobs share a content hash, so
    the content-addressed primary key rejected the second insert and `wave create`
    died with a raw IntegrityError. Collapsing is also the CORRECT accounting: the
    pipeline derives one page_id per page from that same hash (F-3 idempotency), so
    enrolling both copies would inflate pages_total and the accounting could never
    close.
    """
    corpus = tmp_path / "dupes"
    corpus.mkdir()
    original = FIXTURES / "blob_01.pdf"
    for name in ("a.pdf", "b.pdf", "c.pdf"):
        (corpus / name).write_bytes(original.read_bytes())

    state = create_wave(store, "dupe wave", corpus)
    assert len(store.blobs(state.wave_id)) == 1
    # pages_total reflects the ONE document that will actually be processed.
    assert state.pages_total == 8
    assert state.accounting_closes


def test_distinct_documents_are_all_enrolled(store, tmp_path):
    """The dedup must key on CONTENT, not on filename similarity."""
    corpus = tmp_path / "mixed"
    corpus.mkdir()
    for i, src in enumerate(sorted(FIXTURES.glob("blob_0*.pdf"))):
        (corpus / f"renamed_{i}.pdf").write_bytes(src.read_bytes())
    state = create_wave(store, "mixed wave", corpus)
    assert len(store.blobs(state.wave_id)) == 4
    assert state.pages_total == 37


# --------------------------------------------------------------------------- #
# AC-O4-2 — the status machine
# --------------------------------------------------------------------------- #
def test_the_full_legal_path_walks_end_to_end(store):
    store.create("w1", "w")
    for target in (
        WaveStatus.PROCESSING,
        WaveStatus.REVIEW,
        WaveStatus.PACKAGED,
        WaveStatus.ARCHIVED,
    ):
        assert store.transition("w1", target).status == target.value


@pytest.mark.parametrize(
    "start,target",
    [
        (WaveStatus.QUEUED, WaveStatus.PACKAGED),    # cannot skip processing
        (WaveStatus.QUEUED, WaveStatus.ARCHIVED),
        (WaveStatus.PROCESSING, WaveStatus.ARCHIVED),
        (WaveStatus.PACKAGED, WaveStatus.PROCESSING),  # no going back
    ],
)
def test_illegal_transitions_name_both_states_and_the_legal_successors(
    store, start, target
):
    store.create("w1", "w")
    # Walk to `start` legally first.
    path = {
        WaveStatus.QUEUED: [],
        WaveStatus.PROCESSING: [WaveStatus.PROCESSING],
        WaveStatus.PACKAGED: [WaveStatus.PROCESSING, WaveStatus.PACKAGED],
    }[start]
    for step in path:
        store.transition("w1", step)

    with pytest.raises(WaveError) as exc:
        store.transition("w1", target)
    message = str(exc.value)
    assert start.value in message and target.value in message
    assert "legal from" in message


def test_archived_is_terminal(store):
    store.create("w1", "w")
    for step in (WaveStatus.PROCESSING, WaveStatus.PACKAGED, WaveStatus.ARCHIVED):
        store.transition("w1", step)
    with pytest.raises(WaveError, match="terminal"):
        store.transition("w1", WaveStatus.PROCESSING)


def test_re_asserting_the_current_status_is_a_no_op(store):
    store.create("w1", "w")
    store.transition("w1", WaveStatus.PROCESSING)
    assert store.transition("w1", WaveStatus.PROCESSING).status == "processing"


def test_review_can_return_to_processing_for_a_second_run(store):
    """A wave often needs another pass after review; that is not a regression."""
    store.create("w1", "w")
    store.transition("w1", WaveStatus.PROCESSING)
    store.transition("w1", WaveStatus.REVIEW)
    assert store.transition("w1", WaveStatus.PROCESSING).status == "processing"


def test_transitions_set_their_timestamps(store):
    store.create("w1", "w")
    assert store.require("w1").started_at is None
    store.transition("w1", WaveStatus.PROCESSING)
    assert store.require("w1").started_at is not None
    store.transition("w1", WaveStatus.PACKAGED)
    assert store.require("w1").completed_at is not None
    store.transition("w1", WaveStatus.ARCHIVED)
    assert store.require("w1").archived_at is not None


def test_every_transition_writes_one_audit_entry(store, tmp_path, monkeypatch):
    from backend.audit import AuditWriter, reset_audit_writer
    from backend.models import AuditAction

    writer = AuditWriter(tmp_path / "audit.db")
    monkeypatch.setattr("backend.audit.get_audit_writer", lambda *a, **k: writer)
    reset_audit_writer()

    store.create("w1", "w")
    transition_wave(store, "w1", WaveStatus.PROCESSING, actor="operator1")
    transition_wave(store, "w1", WaveStatus.PACKAGED, actor="operator1")

    actions = [e.action for e in writer.all_entries()]
    assert actions.count(AuditAction.WAVE_STATUS_CHANGED.value) == 2
    assert writer.verify_chain()          # AC-O4-10: chain still verifies
    writer.close()


# --------------------------------------------------------------------------- #
# AC-O4-3 — page accounting closes, quarantine included
# --------------------------------------------------------------------------- #
def test_accounting_closes_with_nothing_run(store):
    store.create("w1", "w", blobs=[_blob("w1", 1, 10)])
    state = store.require("w1")
    assert state.pages_total == 10 and state.pages_remaining == 10
    assert state.accounting_closes


def test_accounting_closes_on_a_partial_run(db, store):
    store.create("w1", "w", blobs=[_blob("w1", 1, 10)])
    _seed_run(db, "w1", "r1", done=4, error=0, pending=6)
    state = store.refresh_accounting("w1")
    assert (state.pages_done, state.pages_quarantined, state.pages_remaining) == (4, 0, 6)
    assert state.accounting_closes


def test_accounting_closes_with_a_quarantined_page(db, store):
    """The O-5 bucket, sourced today from batch_checkpoint 'error'."""
    store.create("w1", "w", blobs=[_blob("w1", 1, 10)])
    _seed_run(db, "w1", "r1", done=7, error=1, pending=2)
    state = store.refresh_accounting("w1")
    assert state.pages_quarantined == 1
    assert state.pages_done == 7
    assert state.pages_remaining == 2
    assert state.accounting_closes
    assert (
        state.pages_done
        + state.pages_in_review
        + state.pages_quarantined
        + state.pages_remaining
        == state.pages_total
    )


def test_accounting_closes_when_fully_processed(db, store):
    store.create("w1", "w", blobs=[_blob("w1", 1, 10)])
    _seed_run(db, "w1", "r1", done=9, error=1, pending=0)
    state = store.refresh_accounting("w1")
    assert state.pages_remaining == 0
    assert state.accounting_closes


def test_accounting_spans_multiple_runs_in_one_wave(db, store):
    store.create("w1", "w", blobs=[_blob("w1", 1, 10), _blob("w1", 2, 10)])
    _seed_run(db, "w1", "r1", done=8, error=0, pending=2)
    _seed_run(db, "w1", "r2", done=9, error=1, pending=0)
    state = store.refresh_accounting("w1")
    assert state.pages_done == 17
    assert state.pages_quarantined == 1
    assert state.accounting_closes


def test_total_never_reports_fewer_pages_than_actually_queued(db, store):
    """Enrolment is the plan; checkpoint rows are the fact. Never hide work."""
    store.create("w1", "w", blobs=[_blob("w1", 1, 2)])   # under-enrolled on purpose
    _seed_run(db, "w1", "r1", done=10, error=0, pending=0)
    state = store.refresh_accounting("w1")
    assert state.pages_total == 10
    assert state.accounting_closes


def _seed_results(db: str, run_id: str, statuses: list[str]) -> None:
    cp = CheckpointStore(db)
    with cp._Session.begin() as s:
        for i, status in enumerate(statuses):
            s.add(
                BatchPageResultRow(
                    page_id=f"{run_id}-pr{i}",
                    source_file_id="hash1",
                    source_page_number=i + 1,
                    predicted_type="T",
                    record_json=json.dumps({"review_status": status}),
                    run_id=run_id,
                )
            )
    cp.close()


def test_in_review_is_carved_out_of_done_not_added_to_it(db, store):
    """The buckets must PARTITION the pages, never overlap.

    Regression guard for a real defect: checkpoint status ('done') and review
    status ('needs_review') are different axes, so a finished page awaiting a human
    was counted in BOTH buckets and a 37-page wave reported 67 accounted pages.
    """
    store.create("w1", "w", blobs=[_blob("w1", 1, 3)])
    _seed_run(db, "w1", "r1", done=3, error=0, pending=0)
    _seed_results(db, "r1", ["needs_review", "needs_review", "auto_approved"])

    state = store.refresh_accounting("w1")
    assert state.pages_in_review == 2
    assert state.pages_done == 1              # 3 finished - 2 awaiting review
    assert state.pages_total == 3
    assert state.accounting_closes


def test_accounting_closes_when_every_page_needs_review(db, store):
    """The degenerate case the fixture corpus actually produces."""
    store.create("w1", "w", blobs=[_blob("w1", 1, 4)])
    _seed_run(db, "w1", "r1", done=4, error=0, pending=0)
    _seed_results(db, "r1", ["needs_review"] * 4)

    state = store.refresh_accounting("w1")
    assert (state.pages_done, state.pages_in_review) == (0, 4)
    assert state.pages_remaining == 0
    assert state.accounting_closes


def test_review_and_quarantine_and_done_partition_together(db, store):
    store.create("w1", "w", blobs=[_blob("w1", 1, 10)])
    _seed_run(db, "w1", "r1", done=7, error=2, pending=1)
    _seed_results(db, "r1", ["needs_review", "needs_review", "needs_review"] + ["auto_approved"] * 4)

    state = store.refresh_accounting("w1")
    assert (state.pages_done, state.pages_in_review, state.pages_quarantined,
            state.pages_remaining) == (4, 3, 2, 1)
    assert state.accounting_closes


# --------------------------------------------------------------------------- #
# AC-O4-4 — stored throughput
# --------------------------------------------------------------------------- #
def test_throughput_is_stored_and_aggregated_across_runs(db, store):
    store.create("w1", "w", blobs=[_blob("w1", 1, 20)])
    _seed_run(db, "w1", "r1", done=10, error=0, pending=0)   # 10 pages / 10s
    _seed_run(db, "w1", "r2", done=10, error=0, pending=0)   # 10 pages / 10s
    state = store.refresh_accounting("w1")
    assert state.elapsed_seconds == pytest.approx(20.0)
    assert state.pages_per_hour == pytest.approx(20 / 20.0 * 3600.0)
    # Stored, not recomputed: a plain read returns the same numbers.
    assert store.require("w1").pages_per_hour == state.pages_per_hour


def test_projection_is_none_when_there_is_nothing_left_or_no_rate(db, store):
    store.create("w1", "w", blobs=[_blob("w1", 1, 10)])
    assert store.require("w1").projected_completion_seconds is None   # no rate yet
    _seed_run(db, "w1", "r1", done=10, error=0, pending=0)
    assert store.refresh_accounting("w1").projected_completion_seconds is None  # nothing left


def test_projection_uses_the_observed_rate(db, store):
    store.create("w1", "w", blobs=[_blob("w1", 1, 20)])
    _seed_run(db, "w1", "r1", done=10, error=0, pending=10)
    state = store.refresh_accounting("w1")
    # 20 pages in 10s = 7200 pph; 10 remaining -> 5s.
    assert state.projected_completion_seconds == pytest.approx(5.0, rel=0.01)


# --------------------------------------------------------------------------- #
# AC-O4-8 — constant-work reads
# --------------------------------------------------------------------------- #
def test_status_read_does_not_scan_the_checkpoint_table(db, store):
    """A wave status read must be a single-row hit, whatever the archive size."""
    store.create("w1", "w", blobs=[_blob("w1", 1, 1)])
    _seed_run(db, "w1", "r1", done=1, error=0, pending=0)
    store.refresh_accounting("w1")

    seen: list[str] = []
    from sqlalchemy import event

    engine = store._engine

    def _before(conn, cursor, statement, params, context, executemany):
        seen.append(statement)

    event.listen(engine, "before_cursor_execute", _before)
    try:
        store.require("w1")
        store.list_waves()
    finally:
        event.remove(engine, "before_cursor_execute", _before)

    joined = " ".join(seen).lower()
    assert "batch_checkpoint" not in joined, (
        "wave status/list must read stored counters, not aggregate the "
        f"page table: {seen}"
    )


def test_list_waves_filters_and_orders(store):
    store.create("w1", "first")
    store.create("w2", "second")
    store.transition("w2", WaveStatus.PROCESSING)
    assert {w.wave_id for w in store.list_waves()} == {"w1", "w2"}
    assert [w.wave_id for w in store.list_waves(status="processing")] == ["w2"]


# --------------------------------------------------------------------------- #
# AC-O4-9 — a run without a wave is still valid
# --------------------------------------------------------------------------- #
def test_run_without_a_wave_leaves_wave_id_null(db):
    cp = CheckpointStore(db)
    cp.create_run("solo", "batch", worker_count=1, input_dir="/in")
    with cp._Session() as s:
        assert s.get(BatchRunRow, "solo").wave_id is None
    cp.close()


def test_attach_run_binds_an_existing_run(db, store):
    store.create("w1", "w")
    cp = CheckpointStore(db)
    cp.create_run("r1", "b", worker_count=1)
    cp.close()
    store.attach_run("w1", "r1")
    assert store.runs("w1") == ["r1"]


def test_attach_refuses_unknown_ids(db, store):
    store.create("w1", "w")
    with pytest.raises(WaveError, match="unknown run_id"):
        store.attach_run("w1", "ghost")


def test_create_run_binds_the_wave_in_the_same_transaction(db, store):
    """A killed run must STILL be attributable to its wave.

    Regression guard for a real defect: the wave was attached in a ``finally``
    block, which a SIGKILL — the ordinary way a long archive run ends — skips
    entirely. The run then had wave_id NULL, so the wave reported 0 done for pages
    it had demonstrably processed. Binding at row creation is what makes an
    interrupted run's progress visible.
    """
    store.create("w1", "w", blobs=[_blob("w1", 1, 5)])
    cp = CheckpointStore(db)
    cp.create_run("r1", "w1", worker_count=1, input_dir="/in", wave_id="w1")
    cp.close()
    # No attach_run call anywhere — the binding came from create_run itself.
    assert store.runs("w1") == ["r1"]


def test_interrupted_run_progress_is_visible_in_the_wave(db, store):
    """An interrupted run's completed pages must count toward the wave."""
    store.create("w1", "w", blobs=[_blob("w1", 1, 10)])
    cp = CheckpointStore(db)
    cp.create_run("r1", "w1", worker_count=1, input_dir="/in", wave_id="w1")
    with cp._Session.begin() as s:
        for i in range(10):
            s.add(
                BatchCheckpointRow(
                    run_id="r1",
                    page_id=f"p{i}",
                    status=(PageStatus.DONE if i < 4 else PageStatus.PENDING).value,
                    source_file_id="hash1",
                    source_file_name="b.pdf",
                    source_file_path="/in/b.pdf",
                    source_page_number=i + 1,
                )
            )
        run = s.get(BatchRunRow, "r1")
        run.status = RunStatus.INTERRUPTED.value
        run.total_pages = 10
    cp.close()

    state = store.refresh_accounting("w1")
    assert state.pages_done == 4          # not 0 — the work is visible
    assert state.pages_remaining == 6
    assert state.accounting_closes


# --------------------------------------------------------------------------- #
# AC-O4-6 — archive reclaims bulk, never evidence
# --------------------------------------------------------------------------- #
def _packaged_wave(store, tmp_path) -> Path:
    store.create("w1", "w", blobs=[_blob("w1", 1, 1)])
    store.transition("w1", WaveStatus.PROCESSING)
    store.transition("w1", WaveStatus.PACKAGED)
    run_dir = tmp_path / "w1"
    (run_dir / "package").mkdir(parents=True)
    # Bulk (reclaimable)
    (run_dir / "page_records.jsonl").write_text("x" * 100, encoding="utf-8")
    (run_dir / "package" / "doc1.pdf").write_text("y" * 500, encoding="utf-8")
    # Evidence (must survive)
    for name in ("manifest.json", "reconciliation.json", "audit.db"):
        (run_dir / name).write_text("keep", encoding="utf-8")
    return run_dir


def test_archive_reclaims_bulk_and_retains_all_evidence(store, tmp_path):
    run_dir = _packaged_wave(store, tmp_path)
    state, removed, reclaimed = archive_wave(store, "w1", run_dir=run_dir)

    assert state.status == WaveStatus.ARCHIVED.value
    assert reclaimed == 600
    assert not (run_dir / "page_records.jsonl").exists()
    assert not (run_dir / "package" / "doc1.pdf").exists()
    for name in ("manifest.json", "reconciliation.json", "audit.db"):
        assert (run_dir / name).exists(), f"{name} must never be deleted"
    assert {p.name for p in removed} == {"page_records.jsonl", "doc1.pdf"}


def test_archived_wave_still_answers_status_with_full_accounting(store, tmp_path):
    run_dir = _packaged_wave(store, tmp_path)
    archive_wave(store, "w1", run_dir=run_dir)
    state = store.require("w1")
    assert state.status == "archived"
    assert state.accounting_closes
    assert state.archived_bytes == 600


def test_archive_dry_run_touches_nothing(store, tmp_path):
    run_dir = _packaged_wave(store, tmp_path)
    state, removed, reclaimed = archive_wave(store, "w1", run_dir=run_dir, dry_run=True)
    assert reclaimed == 600 and len(removed) == 2
    assert (run_dir / "page_records.jsonl").exists()      # still there
    assert state.status == WaveStatus.PACKAGED.value      # not transitioned


def test_archive_refuses_a_wave_that_is_not_packaged(store, tmp_path):
    store.create("w1", "w")
    with pytest.raises(WaveError, match="only a packaged wave"):
        archive_wave(store, "w1", run_dir=tmp_path)


def test_retained_artifacts_list_covers_the_evidence_trio():
    for name in ("manifest.json", "reconciliation.json", "audit.db"):
        assert name in RETAINED_ARTIFACTS


def test_archive_writes_an_audit_entry_with_bytes_reclaimed(store, tmp_path, monkeypatch):
    from backend.audit import AuditWriter, reset_audit_writer
    from backend.models import AuditAction

    writer = AuditWriter(tmp_path / "audit_trail.db")
    monkeypatch.setattr("backend.audit.get_audit_writer", lambda *a, **k: writer)
    reset_audit_writer()

    run_dir = _packaged_wave(store, tmp_path)
    archive_wave(store, "w1", run_dir=run_dir, actor="operator1")

    entries = [e for e in writer.all_entries() if e.action == AuditAction.WAVE_ARCHIVED.value]
    assert len(entries) == 1
    assert "600 byte(s) reclaimed" in (entries[0].outcome or "")
    assert writer.verify_chain()
    writer.close()


# --------------------------------------------------------------------------- #
# AC-O4-5 / AC-O4-7 — CLI and API share one payload
# --------------------------------------------------------------------------- #
def _cli(*args, db: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "backend.batch.runner", *args, "--state-db", db],
        capture_output=True,
        text=True,
        cwd=Path(__file__).resolve().parent.parent,
    )


def test_cli_create_status_and_json_round_trip(db, tmp_path):
    created = _cli(
        "wave", "create", "--name", "cli wave", "--input", str(FIXTURES), "--json", db=db
    )
    assert created.returncode == 0, created.stderr
    payload = json.loads(created.stdout)
    wave_id = payload["wave_id"]
    assert payload["accounting"]["pages_total"] == 37
    assert payload["status"] == "queued"

    listed = _cli("wave", "list", "--json", db=db)
    assert listed.returncode == 0
    assert wave_id in {w["wave_id"] for w in json.loads(listed.stdout)}

    status = _cli("wave", "status", "--wave-id", wave_id, "--json", db=db)
    assert status.returncode == 0
    assert json.loads(status.stdout)["wave_id"] == wave_id


def test_cli_status_on_unknown_wave_exits_one(db):
    result = _cli("wave", "status", "--wave-id", "ghost", db=db)
    assert result.returncode == 1
    assert "unknown wave_id" in result.stderr


def test_cli_human_output_reports_the_accounting(db):
    created = _cli(
        "wave", "create", "--name", "human", "--input", str(FIXTURES), "--json", db=db
    )
    wave_id = json.loads(created.stdout)["wave_id"]
    status = _cli("wave", "status", "--wave-id", wave_id, db=db)
    assert "accounting closes: True" in status.stdout
    assert "pages quarantined" in status.stdout


def test_cli_package_then_archive_transitions(db, tmp_path):
    created = _cli(
        "wave", "create", "--name", "pkg", "--input", str(FIXTURES), "--json", db=db
    )
    wave_id = json.loads(created.stdout)["wave_id"]
    # queued -> packaged is illegal; the CLI must say so and exit 1.
    bad = _cli("wave", "package", "--wave-id", wave_id, db=db)
    assert bad.returncode == 1
    assert "legal from queued" in bad.stderr


def test_cli_and_api_return_the_identical_payload(db, store, monkeypatch):
    """The dashboard and the terminal must never disagree about a wave."""
    from fastapi.testclient import TestClient

    from backend.api.app import create_app
    from tests.conftest import login

    store.create("w1", "shared", blobs=[_blob("w1", 1, 4)])

    # Point the API's process-wide store at this test's database.
    monkeypatch.setattr("backend.api.waves._store", lambda: WaveStore(db))

    client = TestClient(create_app())
    login(client, "admin", "admin-pass-123")
    resp = client.get("/api/waves/w1")
    assert resp.status_code == 200
    api_payload = resp.json()

    cli_payload = store.require("w1").to_dict()
    for key in ("wave_id", "name", "status", "accounting", "throughput"):
        assert api_payload[key] == cli_payload[key], f"{key} drifted between CLI and API"


def test_api_requires_authentication():
    from fastapi.testclient import TestClient

    from backend.api.app import create_app

    client = TestClient(create_app())
    assert client.get("/api/waves").status_code == 401
    assert client.get("/api/waves/anything").status_code == 401


def test_api_detail_404s_on_unknown_wave(db, monkeypatch):
    from fastapi.testclient import TestClient

    from backend.api.app import create_app
    from tests.conftest import login

    monkeypatch.setattr("backend.api.waves._store", lambda: WaveStore(db))
    client = TestClient(create_app())
    login(client, "admin", "admin-pass-123")
    assert client.get("/api/waves/ghost").status_code == 404


def test_api_detail_includes_blobs_and_runs(db, store, monkeypatch):
    from fastapi.testclient import TestClient

    from backend.api.app import create_app
    from tests.conftest import login

    store.create("w1", "detail", blobs=[_blob("w1", 1, 3), _blob("w1", 2, 4)])
    _seed_run(db, "w1", "r1", done=3, error=0, pending=4)

    monkeypatch.setattr("backend.api.waves._store", lambda: WaveStore(db))
    client = TestClient(create_app())
    login(client, "admin", "admin-pass-123")
    payload = client.get("/api/waves/w1").json()
    assert len(payload["blobs"]) == 2
    assert payload["run_ids"] == ["r1"]
    assert payload["accounting"]["closes"] is True
