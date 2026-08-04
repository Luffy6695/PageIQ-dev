"""O-2 — Checkpoint/Resume at archive scale. TC-O2-01 … TC-O2-09.

Covers the story's test matrix:

===========  ====================================================================
TC-O2-01     Checkpoint persists progress across a real process kill
TC-O2-02     Resume continues from the checkpoint, not from the beginning
TC-O2-03     Already-completed pages are never reprocessed or re-emitted
TC-O2-04     Content-hash identity holds when pages appear at different positions
TC-O2-05     Resume is a single command
TC-O2-06     Resume rejects invalid targets without corrupting state
TC-O2-07     Resume produces an audit entry (run id, timestamp, position, actor)
TC-O2-08     Killed-and-resumed run produces the same output as an uninterrupted one
TC-O2-09     Only O-2's resume path exists — no parallel K-1 implementation
===========  ====================================================================

Plus the unit-level checks O-2 §3 Task 6 asks for: checkpoint write durability and
granularity, and that the idempotency check keys on F-3's content hash.

**Why a real subprocess kill.** The pre-existing K-1 resume tests simulate an
interruption by hand-editing checkpoint rows. That verifies the resume *logic* but
cannot verify the thing O-2 actually promises — that a durable checkpoint survives a
process dying mid-transaction. TC-O2-01/02/08 therefore launch a real child process
(``tests/helpers/o2_slow_batch_run.py``), kill it hard while it is working, and
resume from whatever state the dead process left behind.

**State DB isolation matters here.** ``batch_page_result`` is keyed by the
content-addressed page id *globally*, not per run — that is the point of F-3
idempotency (a page classified in ANY prior run is not reclassified). Tests that
compare two independent runs therefore use two separate state DBs, or the second run
would legitimately reuse the first's results and prove nothing. Tests that exercise
cross-run reuse (TC-O2-04) deliberately share one.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from pypdf import PdfReader, PdfWriter

from backend.audit import AuditWriter
from backend.auth.actor import (
    SYSTEM_ACTOR,
    ActorError,
    resolve_operator_actor,
)
from backend.batch.audit import audit_db_path
from backend.batch.config import BatchConfig
from backend.batch.coordinator import BatchCoordinator
from backend.batch.models_db import BatchCheckpointRow, BatchPageResultRow
from backend.batch.runner import main as batch_cli
from backend.batch.store import (
    RESUMABLE_STATUSES,
    CheckpointStore,
    CheckpointStoreError,
    PageStatus,
    RunStatus,
)
from backend.ingest import PDFPageStreamer, compute_source_file_id
from backend.models import AuditAction, page_id_of

from tests.test_batch_coordinator import CountingProcessor
from tests.test_extract_documents import _valid_text_pdf

REPO_ROOT = Path(__file__).resolve().parent.parent

#: Pinned so a resumed run and an uninterrupted run are byte-comparable (F-3).
FROZEN_TS = "2026-07-28T09:00:00+00:00"

#: Per-page delay in the killed child. Long enough that the parent can reliably kill
#: the child mid-batch, short enough to keep the test quick.
CHILD_PAGE_DELAY = 0.45

#: Pages in the kill-test fixture. Enough that a kill lands with some pages done and
#: several still pending, so "resumed from the checkpoint" is observable.
KILL_FIXTURE_PAGES = 8


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
def _blob(path: Path, pages: int, scratch: Path, *, salt: str = "") -> Path:
    """A multi-page text-layer PDF (deterministic, no OCR binary needed).

    ``salt`` varies the page text, hence the file's SHA-256, hence every page id
    derived from it — the lever TC-O2-04 uses to control content identity
    independently of filename.
    """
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
    """A folder of PDF blobs totalling KILL_FIXTURE_PAGES pages."""
    d = tmp_path / "input"
    d.mkdir()
    _blob(d / "a.pdf", 3, tmp_path)
    _blob(d / "b.pdf", 3, tmp_path, salt="b")
    _blob(d / "c.pdf", 2, tmp_path, salt="c")
    return d


def _store(tmp_path: Path, name: str = "state.db") -> CheckpointStore:
    return CheckpointStore(tmp_path / name)


def _coordinator(
    store: CheckpointStore, tmp_path: Path, *, workers: int = 2, processor=None,
    checkpoint_interval: int = 1, run_dir: str = "runs",
) -> BatchCoordinator:
    return BatchCoordinator(
        store,
        config=BatchConfig(
            worker_count=workers,
            checkpoint_interval=checkpoint_interval,
            run_dir=tmp_path / run_dir,
        ),
        processor=processor if processor is not None else CountingProcessor(),
    )


def _records(run_dir: Path) -> list[dict]:
    """The page records a run wrote, as parsed JSON objects."""
    path = run_dir / "page_records.jsonl"
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


# --------------------------------------------------------------------------- #
# Real kill-and-resume: launch a child, kill it mid-run, resume the corpse.
# --------------------------------------------------------------------------- #
def _launch_child(
    input_dir: Path, state_db: Path, run_dir: Path, run_id: str
) -> subprocess.Popen:
    """Start the slow batch driver as a child process."""
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT), "PYTHONUNBUFFERED": "1"}
    return subprocess.Popen(
        [
            sys.executable, "-m", "tests.helpers.o2_slow_batch_run",
            str(input_dir), str(state_db), str(run_dir), run_id,
            str(CHILD_PAGE_DELAY), FROZEN_TS,
        ],
        cwd=str(REPO_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def _kill_after_partial_progress(
    proc: subprocess.Popen, state_db: Path, run_id: str, *, timeout: float = 60.0
) -> int:
    """Wait until the child has finished >=2 pages but not all, then kill it hard.

    Returns the number of pages that were durably ``done`` at the moment of the kill.
    Polls the state DB from the parent (SQLite WAL permits a concurrent reader), which
    is also what proves the checkpoint is externally visible *while* the run is live
    rather than only being flushed at the end.
    """
    reader = CheckpointStore(state_db)
    deadline = time.monotonic() + timeout
    try:
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise AssertionError(
                    "child finished before it could be killed — lower "
                    f"CHILD_PAGE_DELAY or add pages.\nstdout: {proc.stdout.read()}\n"
                    f"stderr: {proc.stderr.read()}"
                )
            try:
                progress = reader.progress(run_id)
            except CheckpointStoreError:
                time.sleep(0.05)  # run row not written yet
                continue
            if progress.done >= 2 and progress.done < KILL_FIXTURE_PAGES - 1:
                # kill(), not terminate(): SIGKILL-equivalent, so no cleanup handler
                # runs and the run row is left saying 'running' exactly as a crash
                # (or an OOM kill) would leave it.
                proc.kill()
                proc.wait(timeout=30)
                return reader.progress(run_id).done
            time.sleep(0.05)
        raise AssertionError("timed out waiting for the child to make partial progress")
    finally:
        reader.close()


@pytest.fixture()
def killed_run(tmp_path: Path, input_dir: Path):
    """A run started in a child process and killed partway through.

    Yields ``(state_db, run_dir_root, run_id, done_at_kill)``.
    """
    state_db = tmp_path / "killed-state.db"
    run_root = tmp_path / "killed-runs"
    run_id = "o2-killed"
    proc = _launch_child(input_dir, state_db, run_root, run_id)
    try:
        done_at_kill = _kill_after_partial_progress(proc, state_db, run_id)
    finally:
        if proc.poll() is None:  # pragma: no cover - safety net
            proc.kill()
            proc.wait(timeout=30)
    yield state_db, run_root, run_id, done_at_kill


# --------------------------------------------------------------------------- #
# TC-O2-01 — checkpoint persists progress up to the last committed checkpoint
# --------------------------------------------------------------------------- #
def test_tc_o2_01_checkpoint_persists_progress_after_kill(killed_run):
    state_db, _run_root, run_id, done_at_kill = killed_run
    store = CheckpointStore(state_db)
    try:
        progress = store.progress(run_id)
        run = store.get_run(run_id)

        # Partial: some pages finished, some never ran. Not zero (the checkpoint is
        # not written only at the end) and not all (the kill really did land mid-run).
        assert 2 <= progress.done <= KILL_FIXTURE_PAGES - 1
        assert progress.done == done_at_kill
        assert progress.pending + progress.processing > 0
        assert progress.total == KILL_FIXTURE_PAGES

        # The killed process never got to set a terminal status, so run state still
        # says 'running' — this is precisely the state TC-O2-06 must refuse to resume
        # blind, and why `interrupt` exists.
        assert run.status == RunStatus.RUNNING.value

        # Every done page has its result committed alongside its checkpoint: the
        # atomic-commit guarantee (O-2 Task 1) seen from the far side of a real kill.
        with store._Session() as s:
            done_rows = (
                s.query(BatchCheckpointRow)
                .filter_by(run_id=run_id, status=PageStatus.DONE.value)
                .all()
            )
            assert len(done_rows) == progress.done
            for row in done_rows:
                assert s.get(BatchPageResultRow, row.page_id) is not None, (
                    f"page {row.page_id} is checkpointed done but has no result — "
                    "the checkpoint and the result did not commit together"
                )
    finally:
        store.close()


def test_tc_o2_01_checkpoint_marker_tracks_terminal_pages(killed_run):
    """The run row's checkpoint marker reflects the progress, not a stale zero."""
    state_db, _run_root, run_id, done_at_kill = killed_run
    store = CheckpointStore(state_db)
    try:
        run = store.get_run(run_id)
        assert run.last_checkpoint_position == done_at_kill
        assert run.last_checkpoint_at is not None
        # And the authoritative count agrees with the marker (interval 1 = every page).
        assert store.checkpoint_position(run_id) == done_at_kill
    finally:
        store.close()


# --------------------------------------------------------------------------- #
# TC-O2-02 / TC-O2-03 — resume continues from the checkpoint; nothing is redone
# --------------------------------------------------------------------------- #
def test_tc_o2_02_and_03_resume_continues_and_redoes_nothing(killed_run, tmp_path):
    state_db, run_root, run_id, done_at_kill = killed_run
    store = CheckpointStore(state_db)
    try:
        # Which pages were already finished before the resume?
        with store._Session() as s:
            already_done = {
                r.page_id
                for r in s.query(BatchCheckpointRow)
                .filter_by(run_id=run_id, status=PageStatus.DONE.value)
                .all()
            }
        assert len(already_done) == done_at_kill

        # The killed run is still marked 'running'; an operator unlocks it (one
        # command) and resumes (one command).
        coord = BatchCoordinator(
            store,
            config=BatchConfig(worker_count=2, run_dir=run_root),
            processor=CountingProcessor(),
        )
        coord.mark_interrupted(run_id)
        proc = CountingProcessor()
        coord2 = BatchCoordinator(
            store,
            config=BatchConfig(worker_count=2, run_dir=run_root),
            processor=proc,
        )
        summary = coord2.resume(
            run_id,
            actor=None,
            run_timestamp=datetime.fromisoformat(FROZEN_TS),
        )

        # TC-O2-02: it continued — the run finished, and the resume only had the
        # leftover pages to do (not all KILL_FIXTURE_PAGES of them).
        assert summary.status == RunStatus.COMPLETED.value
        assert summary.done == KILL_FIXTURE_PAGES
        assert len(proc.calls) == KILL_FIXTURE_PAGES - done_at_kill

        # TC-O2-03: not one already-done page was handed to the classifier again.
        reprocessed = already_done & set(proc.calls)
        assert reprocessed == set(), f"pages reprocessed on resume: {reprocessed}"

        # ...and none was re-emitted twice into the output either.
        records = _records(run_root / run_id)
        page_ids = [
            page_id_of(r["source_file_id"], r["source_page_number"]) for r in records
        ]
        assert len(page_ids) == KILL_FIXTURE_PAGES
        assert len(set(page_ids)) == KILL_FIXTURE_PAGES
    finally:
        store.close()


# --------------------------------------------------------------------------- #
# TC-O2-04 — identity is by content hash, not by position
# --------------------------------------------------------------------------- #
def test_tc_o2_04_page_id_is_content_addressed_not_positional(tmp_path):
    """The same bytes under a different name, at a different index, are the same page.

    This is the F-3 property O-2 Task 2 depends on, asserted directly against the
    hash mechanism rather than inferred from behavior.
    """
    original = _blob(tmp_path / "original.pdf", 3, tmp_path)
    renamed = tmp_path / "zzz_renamed_last.pdf"
    renamed.write_bytes(original.read_bytes())
    different = _blob(tmp_path / "different.pdf", 3, tmp_path, salt="other")

    assert compute_source_file_id(renamed) == compute_source_file_id(original)
    assert compute_source_file_id(different) != compute_source_file_id(original)

    # And the page ids derived from them match page-for-page despite the new name.
    ids_original = [
        page_id_of(h.source_file_id, h.source_page_number)
        for h in PDFPageStreamer(original).pages()
    ]
    ids_renamed = [
        page_id_of(h.source_file_id, h.source_page_number)
        for h in PDFPageStreamer(renamed).pages()
    ]
    assert ids_original == ids_renamed


def test_tc_o2_04_reordered_input_is_recognized_as_already_processed(tmp_path):
    """Pages already processed are skipped even when their scan position changes.

    Run 1 processes ``a.pdf``/``b.pdf``. Run 2 sees the same bytes under names that
    sort differently (so every page lands at a different queue position) — and
    classifies nothing, because identity is the content hash. Both runs share one
    state DB deliberately: cross-run reuse is the behavior under test.
    """
    first = tmp_path / "first"
    first.mkdir()
    _blob(first / "a.pdf", 3, tmp_path)
    _blob(first / "b.pdf", 2, tmp_path, salt="b")

    store = _store(tmp_path)
    try:
        proc1 = CountingProcessor()
        coord1 = _coordinator(store, tmp_path, processor=proc1)
        summary1 = coord1.start("reorder-1", first)
        assert summary1.done == 5
        assert len(proc1.calls) == 5

        # Same content, names chosen to invert the scan order (z… before a…).
        second = tmp_path / "second"
        second.mkdir()
        (second / "zzz.pdf").write_bytes((first / "a.pdf").read_bytes())
        (second / "aaa.pdf").write_bytes((first / "b.pdf").read_bytes())

        proc2 = CountingProcessor()
        coord2 = _coordinator(store, tmp_path, processor=proc2)
        summary2 = coord2.start("reorder-2", second)

        assert summary2.done == 5
        assert proc2.calls == {}, "a page was reclassified despite identical content"
        assert summary2.reused == 5
    finally:
        store.close()


# --------------------------------------------------------------------------- #
# TC-O2-05 — resume is a single command
# --------------------------------------------------------------------------- #
def test_tc_o2_05_resume_is_one_command(tmp_path, input_dir, monkeypatch):
    """One invocation, one required argument, no manual pre-steps."""
    monkeypatch.setenv("BATCH_RUN_DIR", str(tmp_path / "runs"))
    monkeypatch.setenv("BATCH_WORKER_COUNT", "2")
    common = ["--state-db", str(tmp_path / "state.db")]

    assert batch_cli(["start", "--input", str(input_dir), "--run-id", "one", *common]) == 0
    assert batch_cli(["interrupt", "--run-id", "one", *common]) == 0
    # THE command: `resume --run-id <id>`. Nothing else required.
    assert batch_cli(["resume", "--run-id", "one", *common]) == 0


def test_tc_o2_05_resume_requires_only_run_id(tmp_path):
    """``--actor``/``--run-timestamp`` are optional; ``--run-id`` is the only must."""
    from backend.batch.runner import build_parser

    args = build_parser().parse_args(["resume", "--run-id", "r1"])
    assert args.run_id == "r1"
    assert args.actor is None and args.run_timestamp is None

    with pytest.raises(SystemExit):  # --run-id is required
        build_parser().parse_args(["resume"])


# --------------------------------------------------------------------------- #
# TC-O2-06 — invalid targets are rejected; no state corruption
# --------------------------------------------------------------------------- #
def test_tc_o2_06_resume_rejects_completed_run(tmp_path, input_dir):
    store = _store(tmp_path)
    try:
        coord = _coordinator(store, tmp_path)
        coord.start("done-run", input_dir)
        assert store.get_run("done-run").status == RunStatus.COMPLETED.value
        before = store.progress("done-run")

        with pytest.raises(CheckpointStoreError, match="already completed"):
            coord.resume("done-run")

        # Nothing moved: same status, same counts, and no phantom resume recorded.
        after = store.progress("done-run")
        assert (after.status, after.done, after.pending) == (
            before.status, before.done, before.pending
        )
        assert store.get_run("done-run").resume_count == 0
    finally:
        store.close()


def test_tc_o2_06_resume_rejects_running_run(tmp_path, input_dir):
    store = _store(tmp_path)
    try:
        coord = _coordinator(store, tmp_path)
        coord.start("active", input_dir)
        # Put it back into 'running' as a live process would leave it.
        store.mark_running("active")

        with pytest.raises(CheckpointStoreError, match="marked running"):
            coord.resume("active")
        assert store.get_run("active").resume_count == 0
    finally:
        store.close()


def test_tc_o2_06_resume_rejects_unknown_run(tmp_path):
    store = _store(tmp_path)
    try:
        coord = _coordinator(store, tmp_path)
        with pytest.raises(CheckpointStoreError, match="unknown run_id"):
            coord.resume("never-existed")
    finally:
        store.close()


@pytest.mark.parametrize(
    "status,expect_resumable",
    [
        (RunStatus.PENDING, True),
        (RunStatus.INTERRUPTED, True),
        (RunStatus.FAILED, True),
        (RunStatus.RUNNING, False),
        (RunStatus.COMPLETED, False),
    ],
)
def test_tc_o2_06_resumable_status_matrix(tmp_path, input_dir, status, expect_resumable):
    """Every run status is explicitly either resumable or refused — no gaps."""
    assert (status.value in RESUMABLE_STATUSES) is expect_resumable

    store = _store(tmp_path)
    try:
        coord = _coordinator(store, tmp_path)
        coord.start("matrix", input_dir)
        store.set_run_status("matrix", status)
        if expect_resumable:
            summary = coord.resume("matrix")
            assert summary.status == RunStatus.COMPLETED.value
        else:
            with pytest.raises(CheckpointStoreError):
                coord.resume("matrix")
    finally:
        store.close()


def test_tc_o2_06_cli_rejects_invalid_target_with_clear_error(
    tmp_path, input_dir, monkeypatch, capsys
):
    monkeypatch.setenv("BATCH_RUN_DIR", str(tmp_path / "runs"))
    common = ["--state-db", str(tmp_path / "state.db")]
    assert batch_cli(["start", "--input", str(input_dir), "--run-id", "cli-done", *common]) == 0
    capsys.readouterr()

    assert batch_cli(["resume", "--run-id", "cli-done", *common]) == 1
    err = capsys.readouterr().err
    assert "error:" in err and "already completed" in err

    assert batch_cli(["resume", "--run-id", "ghost", *common]) == 1
    assert "unknown run_id" in capsys.readouterr().err


# --------------------------------------------------------------------------- #
# TC-O2-07 — a resume produces an audit entry
# --------------------------------------------------------------------------- #
def _resume_audit_entries(run_dir: Path) -> list:
    writer = AuditWriter(audit_db_path(run_dir))
    try:
        return writer.query(action=AuditAction.RUN_RESUMED.value)
    finally:
        writer.close()


def test_tc_o2_07_resume_writes_audit_entry(tmp_path, input_dir):
    store = _store(tmp_path)
    try:
        coord = _coordinator(store, tmp_path, workers=1)
        coord.start("audited", input_dir)

        # Roll two pages back so the resume has real work and a real position.
        with store._Session.begin() as s:
            rows = s.query(BatchCheckpointRow).filter_by(run_id="audited").all()
            for row in rows[:2]:
                row.status = PageStatus.PENDING.value
                row.completed_at = None
                res = s.get(BatchPageResultRow, row.page_id)
                if res is not None:
                    s.delete(res)
        store.set_run_status("audited", RunStatus.INTERRUPTED)
        position_before = store.checkpoint_position("audited")
        assert position_before == KILL_FIXTURE_PAGES - 2

        before = datetime.now(timezone.utc) - timedelta(seconds=5)
        coord.resume("audited", actor=None)

        entries = _resume_audit_entries(tmp_path / "runs" / "audited")
        assert len(entries) == 1
        entry = entries[0]
        # AC: run id, timestamp, checkpoint position, and actor are all recorded.
        # (AuditRecord exposes the stored column names: the event's from_value/to_value
        # are read back as before_value/after_value.)
        assert entry.after_value == "audited"
        assert entry.before_value == str(position_before)
        assert entry.actor_id == SYSTEM_ACTOR
        assert entry.outcome == "resumed#1"
        assert datetime.fromisoformat(entry.timestamp) >= before
        # Run-scoped, not page-scoped.
        assert entry.page_id is None
        assert entry.confidence is None
    finally:
        store.close()


def test_tc_o2_07_resume_audit_entry_preserves_hash_chain(tmp_path, input_dir):
    """The resume entry rides the standard chained substrate — no one-off format."""
    store = _store(tmp_path)
    try:
        coord = _coordinator(store, tmp_path, workers=1)
        coord.start("chained", input_dir)
        store.set_run_status("chained", RunStatus.INTERRUPTED)
        coord.resume("chained")
        store.set_run_status("chained", RunStatus.INTERRUPTED)
        coord.resume("chained")

        writer = AuditWriter(audit_db_path(tmp_path / "runs" / "chained"))
        try:
            assert writer.verify_chain() is True
            resumes = writer.query(action=AuditAction.RUN_RESUMED.value)
            assert [e.outcome for e in resumes] == ["resumed#1", "resumed#2"]
        finally:
            writer.close()
    finally:
        store.close()


def test_tc_o2_07_named_actor_is_recorded_and_validated(tmp_path, input_dir, monkeypatch):
    """A supplied actor is validated against the user store and recorded verbatim."""
    from backend.auth.store import UserStore

    user_db = tmp_path / "users.db"
    store_u = UserStore(user_db)
    try:
        store_u.create_user("ops.alice", "Correct-Horse-9!", "operator")
    finally:
        store_u.close()
    monkeypatch.setenv("DOCSORT_USER_DB", str(user_db))

    assert resolve_operator_actor("ops.alice") == "ops.alice"
    with pytest.raises(ActorError, match="not a valid, active local account"):
        resolve_operator_actor("mallory")
    # No identity supplied -> the explicit system label, never a blank or a guess.
    assert resolve_operator_actor(None) == SYSTEM_ACTOR

    store = _store(tmp_path)
    try:
        coord = _coordinator(store, tmp_path, workers=1)
        coord.start("attributed", input_dir)
        store.set_run_status("attributed", RunStatus.INTERRUPTED)
        coord.resume("attributed", actor="ops.alice")

        entries = _resume_audit_entries(tmp_path / "runs" / "attributed")
        assert [e.actor_id for e in entries] == ["ops.alice"]
        # Run state carries the same provenance, queryable without the audit log.
        run = store.get_run("attributed")
        assert run.last_resumed_by == "ops.alice"
        assert run.resume_count == 1 and run.was_resumed is True
        assert run.last_resumed_at is not None
    finally:
        store.close()


def test_tc_o2_07_invalid_actor_is_rejected_before_any_state_change(
    tmp_path, input_dir, monkeypatch, capsys
):
    """A bad ``--actor`` fails the command without half-resuming the run."""
    from backend.auth.store import UserStore

    user_db = tmp_path / "users.db"
    UserStore(user_db).close()  # empty store: no account matches
    monkeypatch.setenv("DOCSORT_USER_DB", str(user_db))
    monkeypatch.setenv("BATCH_RUN_DIR", str(tmp_path / "runs"))
    common = ["--state-db", str(tmp_path / "state.db")]

    assert batch_cli(["start", "--input", str(input_dir), "--run-id", "actor-bad", *common]) == 0
    assert batch_cli(["interrupt", "--run-id", "actor-bad", *common]) == 0
    capsys.readouterr()

    assert batch_cli(
        ["resume", "--run-id", "actor-bad", "--actor", "nobody", *common]
    ) == 1
    assert "not a valid, active local account" in capsys.readouterr().err

    store = CheckpointStore(tmp_path / "state.db")
    try:
        run = store.get_run("actor-bad")
        assert run.resume_count == 0
        assert run.status == RunStatus.INTERRUPTED.value  # still awaiting a resume
    finally:
        store.close()


# --------------------------------------------------------------------------- #
# TC-O2-08 — killed+resumed output == uninterrupted output
# --------------------------------------------------------------------------- #
def test_tc_o2_08_killed_and_resumed_output_matches_uninterrupted(
    killed_run, tmp_path, input_dir
):
    """The whole point: an interruption costs time, never correctness.

    The two runs use SEPARATE state DBs so the clean run cannot inherit the killed
    run's results — otherwise this would compare a run against its own cache.

    All three processing windows (the killed child, the resume, the clean run) use
    the SAME processor class, so any surviving difference is attributable to the
    interruption rather than to two stubs labelling records differently.
    """
    from tests.helpers.o2_slow_batch_run import SlowDeterministicProcessor

    state_db, run_root, run_id, _done = killed_run
    pinned = datetime.fromisoformat(FROZEN_TS)

    # (a) finish the killed run by resuming it, with the same pinned timestamp.
    store = CheckpointStore(state_db)
    try:
        coord = BatchCoordinator(
            store,
            config=BatchConfig(worker_count=1, run_dir=run_root),
            processor=SlowDeterministicProcessor(0.0),
        )
        coord.mark_interrupted(run_id)
        resumed = coord.resume(run_id, run_timestamp=pinned)
    finally:
        store.close()

    # (b) a clean, uninterrupted run over identical input, fresh state DB.
    clean_root = tmp_path / "clean-runs"
    clean_store = CheckpointStore(tmp_path / "clean-state.db")
    try:
        clean_coord = BatchCoordinator(
            clean_store,
            config=BatchConfig(worker_count=1, run_dir=clean_root),
            processor=SlowDeterministicProcessor(0.0),
        )
        clean = clean_coord.start("o2-clean", input_dir, run_timestamp=pinned)
    finally:
        clean_store.close()

    assert resumed.done == clean.done == KILL_FIXTURE_PAGES
    assert resumed.quarantined == clean.quarantined == 0
    assert resumed.status == clean.status == RunStatus.COMPLETED.value

    # Identical final results, byte for byte, for every output artifact.
    resumed_dir, clean_dir = run_root / run_id, clean_root / "o2-clean"
    for name in (
        "page_records.jsonl",
        "page_records.csv",
        "rollup.csv",
        "rollup.jsonl",
        "review_queue.jsonl",
    ):
        assert (resumed_dir / name).is_file(), f"resumed run missing {name}"
        assert (resumed_dir / name).read_bytes() == (clean_dir / name).read_bytes(), (
            f"{name} differs between a killed+resumed run and an uninterrupted one"
        )


# --------------------------------------------------------------------------- #
# TC-O2-09 — one resume implementation, one entry point
# --------------------------------------------------------------------------- #
def test_tc_o2_09_single_resume_implementation_in_backend():
    """No parallel/duplicate resume code path survives (O-2 Task 5).

    O-2 absorbs the pilot K-1 resume rather than running beside it. Guard: exactly
    one ``def resume`` across the backend, on the coordinator. If a second resume
    implementation is ever added, this fails and forces the choice to be deliberate.
    """
    # Scan only FIRST-PARTY source. A developer with a virtualenv inside backend/
    # (backend/.venv) would otherwise have site-packages scanned — setuptools alone
    # defines a `def resume`, so the guard would fail on an unrelated third-party
    # file instead of on a real second implementation.
    skip_dirs = {".venv", "venv", "site-packages", "__pycache__", ".tox", "node_modules"}
    definitions: list[tuple[str, int]] = []
    for path in (REPO_ROOT / "backend").rglob("*.py"):
        if skip_dirs.intersection(path.parts):
            continue
        for lineno, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            stripped = line.strip()
            if stripped.startswith("def resume") or stripped.startswith(
                "async def resume"
            ):
                definitions.append((path.relative_to(REPO_ROOT).as_posix(), lineno))

    assert len(definitions) == 1, (
        f"expected exactly ONE resume implementation, found {len(definitions)}: "
        f"{definitions}. O-2 owns resume; a second path must not be reintroduced."
    )
    # And it is the coordinator's — not, say, a new one bolted onto the store or API.
    assert definitions[0][0] == "backend/batch/coordinator.py"


def test_tc_o2_09_single_resume_cli_entry_point():
    """``docsort-batch resume`` is the only command that resumes a run."""
    from backend.batch.runner import build_parser

    # The batch runner exposes exactly one resume subcommand...
    sub = [
        action for action in build_parser()._subparsers._group_actions
        if hasattr(action, "choices")
    ][0]
    assert "resume" in sub.choices
    assert [name for name in sub.choices if "resume" in name] == ["resume"]

    # ...and the main docsort CLI has none (it is the sequential G-1 entry point).
    from backend.cli import build_parser as main_parser

    main_sub = [
        action for action in main_parser()._subparsers._group_actions
        if hasattr(action, "choices")
    ][0]
    assert [name for name in main_sub.choices if "resume" in name] == []


def test_tc_o2_09_no_stale_k1_resume_references(tmp_path):
    """The batch modules describe resume as O-2's, not as a K-1-only behavior."""
    coordinator_src = (REPO_ROOT / "backend" / "batch" / "coordinator.py").read_text(
        encoding="utf-8"
    )
    # The resume docstring anchors to O-2 and says it is the single path.
    assert "O-2" in coordinator_src
    assert "supersedes" in coordinator_src


# --------------------------------------------------------------------------- #
# Unit — checkpoint durability + granularity (O-2 Task 6)
# --------------------------------------------------------------------------- #
def test_unit_result_and_checkpoint_commit_in_one_transaction(tmp_path, input_dir):
    """``commit_page_result`` is atomic: a failure leaves NEITHER row behind.

    Forced by pointing it at a page id that has no checkpoint row — it raises, and
    the result row it had already staged must be rolled back with it. If these were
    two transactions (the pre-O-2 shape), the orphan result would persist.
    """
    store = _store(tmp_path)
    try:
        coord = _coordinator(store, tmp_path, workers=1)
        coord.start("atomic", input_dir)

        with pytest.raises(CheckpointStoreError, match="unknown page"):
            store.commit_page_result(
                "atomic",
                "deadbeef#p1",
                source_file_id="deadbeef",
                source_page_number=1,
                predicted_type="Service Retirement Application",
                document_family="Retirement",
                classification_confidence=0.9,
                record_json="{}",
                classified_at=FROZEN_TS,
                classifier_version="v1",
            )
        assert store.existing_result("deadbeef#p1") is None
    finally:
        store.close()


def test_unit_checkpoint_written_per_page_not_only_at_end(tmp_path, input_dir):
    """Granularity: every page's checkpoint is durable as it completes (interval 1).

    Asserted by watching the marker advance page by page rather than jumping from 0
    to N at the end — "checkpoint once at the very end" is exactly what O-2 Task 1
    forbids.
    """
    store = _store(tmp_path)
    observed: list[int] = []

    class ObservingProcessor(CountingProcessor):
        def process(self, handle, *, classified_at=None, text_sink=None):
            # Position as seen BEFORE this page is committed.
            observed.append(store.checkpoint_position("granular"))
            return super().process(
                handle, classified_at=classified_at, text_sink=text_sink
            )

    try:
        # One worker so the sequence is deterministic.
        coord = _coordinator(store, tmp_path, workers=1, processor=ObservingProcessor())
        coord.start("granular", input_dir)
        # Each page saw the previous page's progress already committed: 0,1,2,…,N-1.
        assert observed == list(range(KILL_FIXTURE_PAGES))
        assert store.checkpoint_position("granular") == KILL_FIXTURE_PAGES
        assert store.get_run("granular").last_checkpoint_position == KILL_FIXTURE_PAGES
    finally:
        store.close()


def test_unit_checkpoint_interval_throttles_marker_not_durability(tmp_path, input_dir):
    """A larger interval refreshes the run marker less often — per-page rows stay durable.

    The tunable trades marker freshness for write volume on the shared run row; it
    must never trade away the per-page checkpoint that bounds rework.
    """
    store = _store(tmp_path)
    try:
        coord = _coordinator(
            store, tmp_path, workers=1, checkpoint_interval=4
        )
        coord.start("throttled", input_dir)

        # Every page still has its own durable checkpoint + result row...
        with store._Session() as s:
            done = (
                s.query(BatchCheckpointRow)
                .filter_by(run_id="throttled", status=PageStatus.DONE.value)
                .count()
            )
        assert done == KILL_FIXTURE_PAGES
        assert store.checkpoint_position("throttled") == KILL_FIXTURE_PAGES
        # ...and the marker is settled to the true count once the run stops, so a
        # finished run never reports a stale interval boundary.
        assert store.get_run("throttled").last_checkpoint_position == KILL_FIXTURE_PAGES
    finally:
        store.close()


def test_unit_marker_is_settled_when_a_run_stops(tmp_path, input_dir):
    """A run that stops mid-interval still reports its true position afterwards.

    7 pages with interval 4 would leave the marker on the boundary at 4; the
    settle-up on finalize corrects it to 7.
    """
    seven = tmp_path / "seven"
    seven.mkdir()
    _blob(seven / "a.pdf", 7, tmp_path, salt="seven")

    store = _store(tmp_path)
    try:
        coord = _coordinator(store, tmp_path, workers=1, checkpoint_interval=4)
        coord.start("settle", seven)
        assert store.checkpoint_position("settle") == 7
        assert store.get_run("settle").last_checkpoint_position == 7
    finally:
        store.close()


def test_unit_quarantined_pages_are_terminal_and_count_as_progress(tmp_path, input_dir):
    """A quarantined page is settled work: it counts toward the position, and a
    resume does not redo it (only an explicit O-5 retry does)."""
    store = _store(tmp_path)
    try:
        handles = list(PDFPageStreamer(input_dir / "a.pdf").pages())
        doomed = page_id_of(handles[0].source_file_id, handles[0].source_page_number)

        coord = _coordinator(
            store, tmp_path, workers=1, processor=CountingProcessor(fail_pages={doomed})
        )
        summary = coord.start("errored", input_dir)
        assert summary.quarantined == 1
        assert summary.done == KILL_FIXTURE_PAGES - 1
        # done + quarantined are both terminal -> full position, run completed.
        assert store.checkpoint_position("errored") == KILL_FIXTURE_PAGES
        assert summary.status == RunStatus.COMPLETED.value
    finally:
        store.close()


def test_unit_idempotency_lookup_uses_f3_content_hash(tmp_path, input_dir):
    """The "already processed?" check keys on F-3's content hash, and is a PK lookup.

    Guards Task 2's "reuse F-3's mechanism, don't invent one": the stored result's key
    is exactly ``page_id_of(compute_source_file_id(file), page_no)``.
    """
    store = _store(tmp_path)
    try:
        coord = _coordinator(store, tmp_path, workers=1)
        coord.start("hashed", input_dir)

        file_id = compute_source_file_id(input_dir / "a.pdf")
        expected = page_id_of(file_id, 1)
        assert store.existing_result(expected) is not None
        assert store.existing_result(page_id_of("not-a-real-hash", 1)) is None

        # The lookup column is the table's primary key -> indexed, never a scan.
        assert [c.name for c in BatchPageResultRow.__table__.primary_key] == ["page_id"]
    finally:
        store.close()
