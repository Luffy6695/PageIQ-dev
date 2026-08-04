"""S-3 — the audit log on the shared engine, safe across processes.

The review finding this covers: the audit log was the last store still opening a raw
``sqlite3`` connection against a file path, which left two problems.

1. Backup/restore spanned two engines — Postgres for users/sessions/batch, loose
   SQLite files for the tamper-evident trail — so the S-2 restore drill had to cover
   both, and a restore that recovered the database but not the audit files would have
   looked like a success.
2. Appends were serialized by a **per-process** ``threading.Lock``: fine for one API
   process with N worker threads, useless for two worker processes or a second API
   instance, which is the natural next step at archive scale.

These tests pin the fixes:

* the writer persists through SQLAlchemy and the ``audit_log`` table is on the shared
  metadata, so one Alembic migration covers it (``0007_audit_log``);
* concurrent appends from **two real OS processes** produce one intact chain with no
  duplicated position and nothing lost — the guarantee an in-process mutex cannot give;
* UPDATE/DELETE stay blocked at the storage layer;
* a pre-S-3 ``audit.db`` file imports with its hashes preserved exactly, and an import
  is refused — loudly, before writing anything — when the source chain is broken or the
  target scope already holds a chain.
"""
from __future__ import annotations

import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest
import sqlalchemy as sa

from backend.audit import (
    ACCESS_SCOPE,
    AUDIT_LOG,
    DEFAULT_SCOPE,
    AuditImportError,
    AuditWriter,
    ChainIntegrityError,
    append_in_session,
    scope_for_output_dir,
)
from backend.models import AuditAction, AuditEvent

REPO_ROOT = Path(__file__).resolve().parents[1]


def _event(page: int = 1, *, actor: str = "system", to_value: str = "Some Form") -> AuditEvent:
    return AuditEvent(
        timestamp=datetime(2026, 7, 3, 12, 0, tzinfo=timezone.utc),
        source_file_id="blobA",
        source_page_number=page,
        action=AuditAction.CLASSIFIED,
        from_value=None,
        to_value=to_value,
        actor=actor,
        confidence=0.9,
    )


# --------------------------------------------------------------------------- #
# Storage: SQLAlchemy, shared metadata, one migration
# --------------------------------------------------------------------------- #
def test_audit_table_is_on_the_shared_metadata():
    """The table Alembic migrates is the table the writer uses (no second schema)."""
    from backend.db import Base

    assert "audit_log" in Base.metadata.tables
    assert Base.metadata.tables["audit_log"] is AUDIT_LOG


def test_writer_has_no_raw_sqlite3_connection():
    """The pre-S-3 writer held a ``sqlite3.Connection``; this one holds an Engine.

    Asserted directly because it is the actual finding — "still SQLite while
    everything else moved to Postgres" was a statement about the connection, and a
    regression here would silently reintroduce the two-engine backup problem.
    """
    import sqlite3

    writer = AuditWriter(scope="unit-test-engine")
    try:
        assert isinstance(writer._engine, sa.engine.Engine)
        assert not hasattr(writer, "_conn")
        assert not isinstance(getattr(writer, "_conn", None), sqlite3.Connection)
    finally:
        writer.close()


def test_migration_creates_audit_log(tmp_path):
    """``alembic upgrade head`` on a fresh database creates the audit table.

    This is what makes backup one drill: the audit log is created by the same
    migration run that creates users, sessions, and batch state.

    Targets ``head`` rather than a revision id on purpose: the audit revision has
    already been renumbered once (``0004`` -> ``0007``) when two branches each
    numbered from ``0003``, and a test that names the id would have to be edited
    every time the chain is linearized.
    """
    db = tmp_path / "migrated.db"
    env = {
        **_clean_env(),
        "DATABASE_URL": f"sqlite:///{db.as_posix()}",
    }
    proc = subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head"],
        cwd=REPO_ROOT, env=env, capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stderr
    engine = sa.create_engine(f"sqlite:///{db.as_posix()}")
    with engine.begin() as conn:
        tables = set(sa.inspect(conn).get_table_names())
    engine.dispose()
    assert "audit_log" in tables
    # And the other stores' tables are in the SAME database — the point of S-3.
    assert {"users", "batch_runs", "batch_checkpoint"} <= tables


def _clean_env() -> dict:
    """A subprocess environment without the suite's per-store overrides.

    The conftest sets DOCSORT_* overrides at import time to isolate tests; a child
    process asked to migrate a fresh database must not inherit them.
    """
    import os

    return {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("DOCSORT_") and k != "DATABASE_URL"
    }


# --------------------------------------------------------------------------- #
# The load-bearing fix: safe across PROCESSES, not just threads
# --------------------------------------------------------------------------- #
def test_two_processes_appending_concurrently_keep_one_intact_chain(tmp_path):
    """Two OS processes append to one scope; the chain stays intact and complete.

    The regression that matters. A per-process ``threading.Lock`` cannot order these
    writes, so if correctness depended on it we would see a duplicated chain position,
    a broken ``prev_hash`` link, or lost entries. Instead the ``(scope, log_id)``
    primary key rejects the loser of each race and it retries against the winner.
    """
    db = tmp_path / "concurrent.db"
    url = f"sqlite:///{db.as_posix()}"
    scope = "concurrent-run"
    per_process = 25

    # Create the schema first so neither child races the other on DDL — a real
    # deployment migrates before starting workers.
    AuditWriter(url, scope=scope).close()

    env = _clean_env()
    children = [
        subprocess.Popen(
            [sys.executable, "-m", "tests.helpers.s3_append_process",
             url, scope, str(per_process), tag],
            cwd=REPO_ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True,
        )
        for tag in ("alpha", "beta")
    ]
    outputs = [(c.wait(timeout=180), *c.communicate()) for c in children]
    for code, _out, err in outputs:
        assert code == 0, f"child failed: {err}"

    writer = AuditWriter(url, scope=scope)
    try:
        # 1. Nothing lost: every append from both processes is present.
        entries = writer.all_entries()
        assert len(entries) == per_process * 2

        # 2. No duplicated chain position — the primary key held.
        log_ids = [e.log_id for e in entries]
        assert log_ids == list(range(1, per_process * 2 + 1))

        # 3. The chain verifies end-to-end: every prev_hash links to its predecessor,
        #    so the two processes' entries interleaved without corrupting the chain.
        assert writer.verify_chain() is True

        # 4. BOTH processes' writes survived (a count-only check would pass even if
        #    one process had clobbered the other).
        actors = {e.actor_id for e in entries}
        assert actors == {"worker-alpha", "worker-beta"}
        for tag in ("alpha", "beta"):
            assert sum(1 for e in entries if e.actor_id == f"worker-{tag}") == per_process
    finally:
        writer.close()


def test_chain_position_is_claimed_by_the_primary_key(tmp_path):
    """Two writers cannot both commit the same chain position — the PK rejects one.

    Pins the *mechanism*, not just the outcome. The two-process test above proves the
    result is correct, but on SQLite the single-writer lock could produce that result
    even if the constraint were missing; on Postgres, where writers genuinely proceed
    in parallel, the primary key is the only thing standing between two workers and a
    forked chain. So assert it directly: a hand-rolled INSERT at an already-taken
    position must fail.
    """
    from backend.audit import event_to_row
    from backend.db import SessionLocal, build_engine

    engine = build_engine(f"sqlite:///{(tmp_path / 'pk.db').as_posix()}")
    writer = AuditWriter(bind=engine, scope="pk-test")
    try:
        first = writer.append(_event(1))
        assert first.log_id == 1

        # Simulate the loser of the race: a second writer that read the same head
        # (an empty chain) and tries to claim position 1 as well.
        with pytest.raises(sa.exc.IntegrityError):
            with SessionLocal(bind=engine) as session, session.begin():
                session.execute(
                    AUDIT_LOG.insert().values(
                        scope="pk-test", log_id=1,
                        prev_hash="0" * 64, entry_hash="deadbeef",
                        **event_to_row(_event(2)),
                    )
                )

        # The original entry is untouched and the chain still verifies.
        assert writer.count() == 1
        assert writer.verify_chain() is True
    finally:
        writer.close()
        engine.dispose()


def test_append_in_session_participates_in_the_callers_transaction(tmp_path):
    """A rolled-back caller transaction leaves NO audit row (the S-4 primitive).

    This is what makes the batch path's atomic page commit possible: the audit entry
    is written through the caller's session, so it lives and dies with the caller's
    other writes.
    """
    from backend.db import SessionLocal, build_engine

    engine = build_engine(f"sqlite:///{(tmp_path / 'txn.db').as_posix()}")
    AuditWriter(bind=engine, scope="txn").close()  # create schema

    from backend.audit import event_to_row

    # Roll back deliberately.
    with SessionLocal(bind=engine) as session:
        with session.begin():
            append_in_session(session, event_to_row(_event()), scope="txn")
            session.rollback()

    writer = AuditWriter(bind=engine, scope="txn")
    try:
        assert writer.count() == 0, "a rolled-back transaction must leave no audit row"
    finally:
        writer.close()
    engine.dispose()


# --------------------------------------------------------------------------- #
# Immutability survives the move (E-3 Task 2, on either engine)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("statement", [
    "UPDATE audit_log SET actor_id='forged' WHERE log_id=1",
    "DELETE FROM audit_log WHERE log_id=1",
])
def test_append_only_is_enforced_at_the_storage_layer(tmp_path, statement):
    """Direct SQL cannot rewrite or remove an entry — not just the Python API."""
    writer = AuditWriter(tmp_path / "immutable.db")
    try:
        writer.append(_event())
        with pytest.raises(sa.exc.DatabaseError, match="append-only"):
            with writer._engine.begin() as conn:
                conn.execute(sa.text(statement))
    finally:
        writer.close()


# --------------------------------------------------------------------------- #
# Scopes: many chains in one table, without leaking paths
# --------------------------------------------------------------------------- #
def test_scopes_are_independent_chains(tmp_path):
    """Two scopes in one table each start at genesis and verify separately."""
    url = f"sqlite:///{(tmp_path / 'scoped.db').as_posix()}"
    a = AuditWriter(url, scope="run-a")
    b = AuditWriter(url, scope="run-b")
    try:
        a.append(_event(1, to_value="A1"))
        b.append(_event(1, to_value="B1"))
        a.append(_event(2, to_value="A2"))

        assert [e.log_id for e in a.all_entries()] == [1, 2]
        assert [e.log_id for e in b.all_entries()] == [1]
        assert [e.after_value for e in a.all_entries()] == ["A1", "A2"]
        assert [e.after_value for e in b.all_entries()] == ["B1"]
        assert a.verify_chain() is True
        assert b.verify_chain() is True
    finally:
        a.close()
        b.close()


def test_scope_never_contains_the_output_path(tmp_path):
    """A derived scope is a digest, so an audit row cannot leak a member name (D-2).

    Output paths routinely embed a member name or case number, and the codebase
    already refuses to log them. The scope column would have been a new place for one
    to end up.
    """
    sensitive = tmp_path / "MEMBER-Jane-Q-Doe-case-12345"
    scope = scope_for_output_dir(sensitive)
    assert "Jane" not in scope and "12345" not in scope
    assert str(sensitive) not in scope
    assert scope.startswith("dir:")
    # Stable across calls and processes: two writers for one run must agree.
    assert scope == scope_for_output_dir(sensitive)


def test_access_scope_is_distinct_from_the_default_scope():
    """Access/account events keep their own chain (story §0.5), now as a scope."""
    assert ACCESS_SCOPE != DEFAULT_SCOPE


# --------------------------------------------------------------------------- #
# S-3 AC5 — importing a pre-S-3 audit.db, and refusing to when it is wrong
# --------------------------------------------------------------------------- #
def _legacy_audit_db(path: Path, entries: int = 4) -> Path:
    """Write an audit.db in the PRE-S-3 shape: raw sqlite3, no scope column.

    Built by hand rather than with AuditWriter because the point is to prove the
    importer reads a file the *old* code wrote.
    """
    import hashlib
    import json
    import sqlite3

    fields = ("timestamp", "action", "page_id", "actor_id",
              "before_value", "after_value", "confidence")
    conn = sqlite3.connect(str(path))
    conn.executescript(
        """
        CREATE TABLE audit_log (
            log_id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL, action TEXT NOT NULL, page_id TEXT,
            actor_id TEXT NOT NULL, before_value TEXT, after_value TEXT,
            confidence REAL, prev_hash TEXT NOT NULL, entry_hash TEXT NOT NULL);
        """
    )
    prev = "0" * 64
    for i in range(1, entries + 1):
        row = {
            "timestamp": f"2026-07-0{i}T10:00:00", "action": "classified",
            "page_id": f"legacy#p{i}", "actor_id": "baseline-0.1",
            "before_value": None, "after_value": "Service Retirement Application",
            "confidence": 0.8,
        }
        payload = prev + json.dumps(row, sort_keys=True, separators=(",", ":"))
        entry_hash = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        conn.execute(
            "INSERT INTO audit_log (timestamp,action,page_id,actor_id,before_value,"
            "after_value,confidence,prev_hash,entry_hash) VALUES "
            "(:timestamp,:action,:page_id,:actor_id,:before_value,:after_value,"
            ":confidence,:prev,:entry)",
            {**{k: row[k] for k in fields}, "prev": prev, "entry": entry_hash},
        )
        prev = entry_hash
    conn.commit()
    conn.close()
    return path


def test_legacy_file_opens_and_verifies_without_migration_rewriting_it(tmp_path):
    """A pre-S-3 file opens in place, keeps its digests, and still verifies."""
    legacy = _legacy_audit_db(tmp_path / "legacy.db")
    import sqlite3
    before = [
        r[0] for r in sqlite3.connect(str(legacy)).execute(
            "SELECT entry_hash FROM audit_log ORDER BY log_id"
        )
    ]

    writer = AuditWriter(legacy)
    try:
        assert writer.verify_chain() is True
        assert writer.count() == 4
    finally:
        writer.close()

    after = [
        r[0] for r in sqlite3.connect(str(legacy)).execute(
            "SELECT entry_hash FROM audit_log ORDER BY log_id"
        )
    ]
    assert before == after, "opening a legacy file must not rewrite its hashes"


def test_import_preserves_hashes_exactly(tmp_path):
    """The imported chain is the SAME chain — digests are copied, never recomputed.

    A migration that re-hashed the trail would produce a log that verifies against
    itself and proves nothing about what was originally recorded.
    """
    legacy = _legacy_audit_db(tmp_path / "legacy.db")
    import sqlite3
    source_rows = [
        (r[0], r[1], r[2]) for r in sqlite3.connect(str(legacy)).execute(
            "SELECT log_id, prev_hash, entry_hash FROM audit_log ORDER BY log_id"
        )
    ]

    url = f"sqlite:///{(tmp_path / 'shared.db').as_posix()}"
    target = AuditWriter(url, scope="imported-run")
    try:
        assert target.import_legacy_file(legacy) == 4
        assert target.verify_chain() is True
        imported = [(e.log_id, e.prev_hash, e.entry_hash) for e in target.all_entries()]
        assert imported == source_rows
    finally:
        target.close()


def test_import_refuses_a_broken_source_and_writes_nothing(tmp_path):
    """A tampered file is refused BEFORE anything is written to the target."""
    legacy = _legacy_audit_db(tmp_path / "legacy.db")
    import sqlite3
    conn = sqlite3.connect(str(legacy))
    # Drop the guards the way someone with direct DB access could: the chain, not the
    # trigger, is what makes the tampering detectable.
    conn.execute("DROP TRIGGER IF EXISTS audit_log_no_update")
    conn.execute("UPDATE audit_log SET after_value='Forged' WHERE log_id=2")
    conn.commit()
    conn.close()

    url = f"sqlite:///{(tmp_path / 'shared.db').as_posix()}"
    target = AuditWriter(url, scope="tainted-run")
    try:
        with pytest.raises(ChainIntegrityError) as exc:
            target.import_legacy_file(legacy)
        assert exc.value.log_id == 2
        assert target.count() == 0, "a refused import must leave the target untouched"
    finally:
        target.close()


def test_import_refuses_a_target_scope_that_already_has_a_chain(tmp_path):
    """Two chains in one scope would be irreconcilable, so the import is refused."""
    legacy = _legacy_audit_db(tmp_path / "legacy.db")
    url = f"sqlite:///{(tmp_path / 'shared.db').as_posix()}"
    target = AuditWriter(url, scope="occupied")
    try:
        target.append(_event())
        with pytest.raises(AuditImportError, match="already holds"):
            target.import_legacy_file(legacy)
        # The pre-existing chain is intact and unchanged.
        assert target.count() == 1
        assert target.verify_chain() is True
    finally:
        target.close()


def test_export_round_trips_a_scope_to_a_portable_file(tmp_path):
    """A run's chain exports to a standalone audit.db that verifies on its own.

    The hand-off artifact: an auditor with nothing but ``sqlite3`` can verify it
    independently of the application database.
    """
    url = f"sqlite:///{(tmp_path / 'shared.db').as_posix()}"
    source = AuditWriter(url, scope="exportable")
    dest = tmp_path / "handover" / "audit.db"
    try:
        for page in (1, 2, 3):
            source.append(_event(page, to_value=f"Type {page}"))
        source.export_to_file(dest)
        expected = [(e.log_id, e.entry_hash) for e in source.all_entries()]
    finally:
        source.close()

    assert dest.is_file()
    copy = AuditWriter(dest)
    try:
        assert copy.verify_chain() is True
        assert [(e.log_id, e.entry_hash) for e in copy.all_entries()] == expected
    finally:
        copy.close()


def test_re_export_replaces_rather_than_duplicating(tmp_path):
    """Exporting again after more appends refreshes the file, never appends to it."""
    url = f"sqlite:///{(tmp_path / 'shared.db').as_posix()}"
    writer = AuditWriter(url, scope="refreshed")
    dest = tmp_path / "audit.db"
    try:
        writer.append(_event(1))
        writer.export_to_file(dest)
        writer.append(_event(2))
        writer.export_to_file(dest)
        count = writer.count()
    finally:
        writer.close()

    copy = AuditWriter(dest)
    try:
        assert copy.count() == count == 2
        assert copy.verify_chain() is True
    finally:
        copy.close()
