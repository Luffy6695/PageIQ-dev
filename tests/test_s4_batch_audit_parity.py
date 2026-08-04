"""S-4 — the batch path produces the same audit trail and artifacts as the sequential one.

The review finding this covers: ``docsort run`` produced ``audit.db`` and logged
``chain_verified=True``; ``docsort-batch start`` produced page records, rollups, and a
review queue — and no audit entries at all beyond O-2's ``run_resumed`` note. The risk
was exactly inverted, because the batch path is the one used for a 2M-page archive. The
batch path also skipped ``page_records.original.jsonl`` and ``page_text.jsonl``, so the
two paths produced different artifact sets and the retention sweep (which governs both
filenames) was quietly a no-op for batch runs.

What these tests pin:

* **Audit parity** — a batch run writes one ``classified`` entry per completed page,
  with the same fields the sequential path writes, and reports ``chain_verified``.
* **Artifact parity** — the two paths produce the same set of artifact files.
* **Atomicity (AC2)** — after a REAL process kill mid-run, every page recorded as
  ``done`` has exactly one audit entry and the chain still verifies; a rolled-back
  page commit leaves no orphan audit row. This is the property that makes the trail
  trustworthy rather than merely present.
* **Idempotency interaction** — a page skipped by the F-3 idempotency check is not
  audited twice, and a resume does not duplicate entries for pages already done.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from backend.batch.audit import audit_db_path, run_scope
from backend.batch.config import BatchConfig
from backend.batch.coordinator import BatchCoordinator
from backend.batch.store import CheckpointStore, RunStatus
from backend.models import AuditAction
from tests.test_batch_coordinator import CountingProcessor, _blob

REPO_ROOT = Path(__file__).resolve().parents[1]

# Long enough that the parent can reliably kill the child mid-batch.
CHILD_PAGE_DELAY = 0.45


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
@pytest.fixture()
def input_dir(tmp_path: Path) -> Path:
    """A folder of text-layer PDF blobs (no OCR binary needed), 7 pages total."""
    d = tmp_path / "input"
    d.mkdir()
    _blob(d, "a.pdf", 4, tmp_path)
    _blob(d, "b.pdf", 3, tmp_path)
    return d


def _run_batch(tmp_path: Path, input_dir: Path, *, run_id: str = "s4",
               workers: int = 3, processor=None):
    """Run a batch to completion; return (summary, store, run output dir)."""
    store = CheckpointStore(tmp_path / "state.db")
    coord = BatchCoordinator(
        store,
        config=BatchConfig(worker_count=workers, run_dir=tmp_path / "runs"),
        processor=processor if processor is not None else CountingProcessor(),
    )
    summary = coord.start(run_id, input_dir)
    return summary, store, tmp_path / "runs" / run_id


def _audit_entries(store: CheckpointStore, run_out_dir: Path):
    """The run's audit entries, read from the system of record (the store's engine)."""
    writer = store.audit_writer(run_scope(run_out_dir))
    try:
        return writer.all_entries()
    finally:
        writer.close()


# --------------------------------------------------------------------------- #
# The core finding: the batch path writes the audit log
# --------------------------------------------------------------------------- #
def test_batch_run_writes_one_classified_entry_per_page(tmp_path, input_dir):
    """AC1: every completed page gets a ``classified`` entry — the missing trail."""
    summary, store, run_out = _run_batch(tmp_path, input_dir)
    try:
        assert summary.done == 7, summary.summary()
        entries = _audit_entries(store, run_out)

        assert len(entries) == 7, "one classified entry per completed page"
        assert {e.action for e in entries} == {AuditAction.CLASSIFIED.value}
        # One entry per DISTINCT page — not seven entries for one page.
        assert len({e.page_id for e in entries}) == 7
    finally:
        store.close()


def test_batch_audit_entry_fields_match_the_sequential_path(tmp_path, input_dir):
    """AC1: the same fields, not merely the same shape.

    The sequential pipeline records actor = classifier version, to_value = predicted
    type, confidence = the classification confidence. A batch entry that recorded, say,
    the worker id as the actor would be an audit trail of the wrong thing.
    """
    _summary, store, run_out = _run_batch(tmp_path, input_dir)
    try:
        entries = _audit_entries(store, run_out)
        records = {
            json.loads(line)["source_file_id"] + "#p" + str(json.loads(line)["source_page_number"]): json.loads(line)
            for line in (run_out / "page_records.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        for entry in entries:
            record = records[entry.page_id]
            assert entry.actor_id == record["classifier_version"]
            assert entry.after_value == record["document_type"]
            assert entry.confidence == pytest.approx(record["classification_confidence"])
            assert entry.before_value is None  # a classification has no "from"
    finally:
        store.close()


def test_batch_run_reports_and_exports_a_verified_chain(tmp_path, input_dir):
    """AC3: ``chain_verified`` in the summary, and a portable audit.db beside it."""
    summary, store, run_out = _run_batch(tmp_path, input_dir)
    try:
        assert summary.audit_chain_verified is True
        assert "chain_verified=True" in summary.summary()

        # The hand-over artifact exists and verifies on its own, independently of the
        # application database — what an auditor is actually given.
        exported = audit_db_path(run_out)
        assert exported.is_file()
        from backend.audit import AuditWriter

        copy = AuditWriter(exported)
        try:
            assert copy.verify_chain() is True
            assert copy.count() == 7
        finally:
            copy.close()
        assert summary.outputs["audit_db"] == exported
    finally:
        store.close()


# --------------------------------------------------------------------------- #
# AC4 — artifact-set parity with the sequential path
# --------------------------------------------------------------------------- #
def test_batch_emits_the_artifacts_the_sequential_path_emits(tmp_path, input_dir):
    """AC4: the two previously-missing artifacts are written, under the same names.

    Filenames come from the orchestrator's constants rather than being re-spelled
    here, so a rename cannot leave the two paths silently disagreeing — and
    ``backend.retention`` governs these exact names.
    """
    from backend.orchestrator import (
        PAGE_RECORDS_JSONL,
        PAGE_RECORDS_ORIGINAL_JSONL,
        PAGE_TEXT_JSONL,
    )

    _summary, store, run_out = _run_batch(tmp_path, input_dir)
    try:
        for filename in (PAGE_RECORDS_JSONL, PAGE_RECORDS_ORIGINAL_JSONL, PAGE_TEXT_JSONL):
            assert (run_out / filename).is_file(), f"batch run must emit {filename}"

        # The original snapshot holds every page, as classified.
        originals = [
            json.loads(line)
            for line in (run_out / PAGE_RECORDS_ORIGINAL_JSONL).read_text(
                encoding="utf-8"
            ).splitlines()
            if line.strip()
        ]
        assert len(originals) == 7

        # The E-2 sidecar is loadable by the same reader the corrections path uses.
        from backend.orchestrator import load_page_texts

        texts = load_page_texts(run_out / PAGE_TEXT_JSONL)
        assert len(texts) == 7
        assert all(isinstance(v, str) for v in texts.values())
    finally:
        store.close()


def test_sequential_and_batch_produce_the_same_artifact_set(tmp_path):
    """AC5: the artifact sets of ``docsort run`` and ``docsort-batch start`` are equal.

    The parity assertion proper. Run both paths over the same fixture and compare the
    set of files each leaves behind, ignoring artifacts that are legitimately
    path-specific (the batch store's own DB, and the sequential-only ingest manifest
    and corrections DB, which no batch run creates).
    """
    from backend.orchestrator import Pipeline

    fixture = tmp_path / "corpus"
    fixture.mkdir()
    _blob(fixture, "a.pdf", 3, tmp_path)

    # Sequential.
    seq_out = tmp_path / "seq"
    Pipeline().run(fixture, seq_out)

    # Batch, over the same input.
    _summary, store, batch_out = _run_batch(
        tmp_path, fixture, run_id="parity", workers=2
    )
    try:
        seq_files = {p.name for p in seq_out.iterdir() if p.is_file()}
        batch_files = {p.name for p in batch_out.iterdir() if p.is_file()}

        # The ONLY legitimate difference: the E-2 corrections store, which the
        # sequential path creates because its corrections step may write to it. A
        # batch run has no corrections step, so it has nothing to open one for.
        # Deliberately a one-item list — every entry here is a way the two paths can
        # diverge unnoticed, so it stays as short as the design actually requires.
        sequential_only = {"corrections.db"}

        missing_from_batch = seq_files - batch_files - sequential_only
        assert not missing_from_batch, (
            f"batch run is missing sequential artifacts: {sorted(missing_from_batch)}"
        )
        # And specifically: the artifacts S-4 is about.
        assert {
            "audit.db",
            "page_records.original.jsonl",
            "page_text.jsonl",
            "ingest_errors.json",
        } <= batch_files
    finally:
        store.close()


# --------------------------------------------------------------------------- #
# AC2 — atomicity: no page committed without its audit entry, and vice versa
# --------------------------------------------------------------------------- #
def test_rolled_back_page_commit_leaves_no_orphan_audit_row(tmp_path, input_dir):
    """A failed page commit writes neither the checkpoint nor an audit entry.

    Drives the failure directly: an unknown page id makes the commit raise after the
    audit row would have been staged. If the audit append were a separate transaction
    (the pre-S-4 shape), the entry would survive the failure as an orphan — a trail
    claiming a page was classified when it was not.
    """
    from backend.batch.audit import classified_row
    from backend.batch.store import CheckpointStoreError
    from backend.models import PageRecord, ReviewStatus
    from datetime import datetime, timezone

    store = CheckpointStore(tmp_path / "state.db")
    scope = "rollback-test"
    try:
        record = PageRecord(
            source_file_id="ghost", source_file_name="ghost.pdf",
            source_page_number=1, document_instance_id="ghost#p1",
            page_of_document="1 of 1", document_family="Retirement",
            document_type="Service Retirement Application",
            classification_confidence=0.9,
            review_status=ReviewStatus.AUTO_APPROVED,
            classified_at=datetime.now(timezone.utc), classifier_version="test-v1",
        )
        with pytest.raises(CheckpointStoreError):
            store.commit_page_result(
                "no-such-run", "ghost#p1",
                source_file_id="ghost", source_page_number=1,
                predicted_type=record.document_type,
                document_family=record.document_family,
                classification_confidence=record.classification_confidence,
                record_json=record.model_dump_json(),
                classified_at=None, classifier_version="test-v1",
                audit_scope=scope, audit_row=classified_row(record),
            )
        writer = store.audit_writer(scope)
        try:
            assert writer.count() == 0, "a failed page commit must leave no audit entry"
        finally:
            writer.close()
    finally:
        store.close()


def test_every_done_page_has_exactly_one_audit_entry_after_a_real_kill(tmp_path):
    """AC5: kill the run mid-flight; no committed page lacks an audit entry.

    A real ``proc.kill()``, not a simulated failure, because the guarantee is about
    what survives a process death: the page result, the ``done`` checkpoint, and the
    audit entry are one transaction, so a kill can land between pages but never
    *inside* one. Then resume and confirm the chain still verifies and nothing was
    double-audited.
    """
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    _blob(input_dir, "a.pdf", 4, tmp_path)
    _blob(input_dir, "b.pdf", 4, tmp_path)  # 8 pages

    state_db = tmp_path / "state.db"
    run_dir = tmp_path / "runs"
    run_id = "killed"
    run_out = run_dir / run_id

    proc = subprocess.Popen(
        [
            sys.executable, "-m", "tests.helpers.o2_slow_batch_run",
            str(input_dir), str(state_db), str(run_dir), run_id,
            str(CHILD_PAGE_DELAY), "2026-07-03T12:00:00+00:00",
        ],
        cwd=REPO_ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    killed_after = _kill_after_partial_progress(proc, state_db, run_id)
    assert 2 <= killed_after < 8, f"kill landed badly: {killed_after} pages done"

    store = CheckpointStore(state_db)
    try:
        # --- the invariant, at the moment of death ---------------------------- #
        done_pages = _done_page_ids(store, run_id)
        entries = _audit_entries(store, run_out)
        audited = [e.page_id for e in entries]

        assert len(done_pages) == killed_after
        assert set(audited) == done_pages, (
            "every done page must have an audit entry and vice versa; "
            f"done-not-audited={sorted(done_pages - set(audited))}, "
            f"audited-not-done={sorted(set(audited) - done_pages)}"
        )
        assert len(audited) == len(set(audited)), "no page audited twice"

        writer = store.audit_writer(run_scope(run_out))
        try:
            assert writer.verify_chain() is True, "chain must verify after a hard kill"
        finally:
            writer.close()

        # --- resume, then re-check the invariant ------------------------------ #
        coord = BatchCoordinator(
            store,
            config=BatchConfig(worker_count=2, run_dir=run_dir),
            processor=CountingProcessor(),
        )
        # The killed child never got to set a terminal status, so unlock resume the
        # way an operator would (`docsort-batch interrupt`).
        store.set_run_status(run_id, RunStatus.INTERRUPTED)
        summary = coord.resume(run_id, actor="tester")

        assert summary.done == 8
        assert summary.audit_chain_verified is True

        final_entries = _audit_entries(store, run_out)
        classified = [e for e in final_entries if e.action == AuditAction.CLASSIFIED.value]
        assert len(classified) == 8, "one entry per page after resume — none duplicated"
        assert len({e.page_id for e in classified}) == 8
        # The resume itself is still audited (O-2), on the same chain.
        assert any(e.action == AuditAction.RUN_RESUMED.value for e in final_entries)
    finally:
        store.close()


def _done_page_ids(store: CheckpointStore, run_id: str) -> set[str]:
    """Page ids the checkpoint table records as ``done`` for this run."""
    import sqlalchemy as sa

    from backend.batch.models_db import BatchCheckpointRow

    with store._Session() as session:
        rows = session.execute(
            sa.select(BatchCheckpointRow.page_id).where(
                BatchCheckpointRow.run_id == run_id,
                BatchCheckpointRow.status == "done",
            )
        ).scalars()
        return set(rows)


def _kill_after_partial_progress(
    proc: subprocess.Popen, state_db: Path, run_id: str, *, timeout: float = 60.0
) -> int:
    """Wait until the child has finished >=2 pages but not all, then kill it hard."""
    import time

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise AssertionError(
                "child finished before it could be killed — raise the page delay"
            )
        try:
            store = CheckpointStore(state_db)
            try:
                done = len(_done_page_ids(store, run_id))
            finally:
                store.close()
        except Exception:  # noqa: BLE001 - the child may be mid-write; retry
            done = 0
        if done >= 2:
            # kill(), not terminate(): no cleanup handler runs, so this is as abrupt
            # as a power loss or an OOM kill.
            proc.kill()
            proc.wait(timeout=30)
            return done
        time.sleep(0.05)
    proc.kill()
    raise AssertionError("child never reached 2 completed pages")


# --------------------------------------------------------------------------- #
# Idempotency interaction — a reused page must not be audited again
# --------------------------------------------------------------------------- #
def test_idempotent_reuse_does_not_write_a_second_audit_entry(tmp_path, input_dir):
    """A page skipped by the F-3 idempotency check is not re-audited.

    The audit entry belongs to the act of classifying. A second run that skips the
    classifier because the page already has a result must not claim it classified it
    again — that would inflate the trail with events that never happened.
    """
    _summary, store, first_out = _run_batch(tmp_path, input_dir, run_id="first")
    try:
        first_entries = _audit_entries(store, first_out)
        assert len(first_entries) == 7

        # A second run over the SAME input: every page is reused via idempotency.
        coord = BatchCoordinator(
            store,
            config=BatchConfig(worker_count=2, run_dir=tmp_path / "runs"),
            processor=CountingProcessor(),
        )
        second = coord.start("second", input_dir)
        assert second.reused == 7, "all pages should be reused via idempotency"

        # The first run's chain is untouched...
        assert len(_audit_entries(store, first_out)) == 7
        # ...and the second run recorded no classifications it did not perform.
        second_entries = _audit_entries(store, tmp_path / "runs" / "second")
        assert [e for e in second_entries if e.action == AuditAction.CLASSIFIED.value] == []
    finally:
        store.close()
