"""O-3 — the app-global access-audit log on SQLAlchemy (follows DATABASE_URL).

The gap this closes: with the file-backed writer, pointing ``DATABASE_URL`` at
Postgres moved identity into the database but left the audit trail *for that
identity* on the app host's disk. These tests pin the three properties that make the
migrated store a safe replacement:

* **contract parity** with :class:`backend.audit.AuditWriter` — same methods, same
  :class:`~backend.audit.AuditRecord`, same filters;
* **hash-chain compatibility** — a row's digest is computed by the very helpers the
  per-run log uses, so a chain stays verifiable across the move;
* **append-only enforced in the database**, not merely in Python.

The per-run ``audit.db`` / ``corrections.db`` are intentionally NOT migrated (they are
per-run output artifacts); ``test_per_run_audit_writer_is_untouched`` guards that line.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest
import sqlalchemy
from sqlalchemy import text

from backend.audit import (
    GENESIS_HASH,
    AuditRecord,
    AuditWriter,
    ChainIntegrityError,
    _entry_hash,
)
from backend.auth.access_audit_store import AccessAuditStore
from backend.models import AuditAction, AuditEvent


def _event(
    action=AuditAction.SIGNED_IN,
    *,
    actor="root",
    outcome="success",
    ip="10.0.0.9",
    minute=0,
    file_id=None,
    page=None,
):
    return AuditEvent(
        timestamp=datetime(2026, 1, 1, 0, minute, tzinfo=timezone.utc),
        source_file_id=file_id,
        source_page_number=page,
        action=action,
        from_value=None,
        to_value=None,
        actor=actor,
        confidence=None,
        source_ip=ip,
        outcome=outcome,
    )


@pytest.fixture()
def store(tmp_path: Path):
    s = AccessAuditStore(tmp_path / "access_audit.db")
    yield s
    s.close()


# ------------------------------------------------------------------ behaviour
def test_append_returns_an_auditrecord_and_chains(store):
    first = store.append(_event())
    second = store.append(_event(AuditAction.SIGNED_OUT, minute=1))
    assert isinstance(first, AuditRecord)
    assert first.prev_hash == GENESIS_HASH
    assert second.prev_hash == first.entry_hash  # chained
    assert first.log_id < second.log_id  # autoincrement preserved
    assert store.verify_chain() is True


def test_access_events_are_not_page_scoped(store):
    rec = store.append(_event())
    assert rec.page_id is None
    assert rec.source_ip == "10.0.0.9" and rec.outcome == "success"


def test_page_scoped_event_builds_a_page_id(store):
    rec = store.append(_event(AuditAction.CLASSIFIED, file_id="abc", page=1))
    assert rec.page_id == "abc#p1"


def test_hash_matches_the_shared_helper(store):
    """The digest must come from backend.audit's helpers, not a reimplementation —
    otherwise a chain written by one substrate would not verify under the other."""
    rec = store.append(_event())
    expected = _entry_hash(
        GENESIS_HASH,
        {
            "timestamp": rec.timestamp,
            "action": rec.action,
            "page_id": None,
            "actor_id": "root",
            "before_value": None,
            "after_value": None,
            "confidence": None,
            "source_ip": "10.0.0.9",
            "outcome": "success",
        },
    )
    assert rec.entry_hash == expected


def test_empty_log_verifies(store):
    assert store.verify_chain() is True


# ---------------------------------------------------------------------- query
def test_query_filters_combine(store):
    store.append(_event(actor="alice"))
    store.append(_event(AuditAction.SIGN_IN_FAILED, actor="bob", outcome="denied", minute=1))
    store.append(_event(actor="alice", minute=2))

    assert len(store.query(actor_id="alice")) == 2
    assert len(store.query(action=AuditAction.SIGN_IN_FAILED)) == 1
    assert len(store.query(actor_id="alice", action=AuditAction.SIGNED_IN)) == 2
    assert store.query(actor_id="nobody") == []


def test_query_accepts_an_action_string_or_enum(store):
    store.append(_event())
    assert len(store.query(action="signed_in")) == len(
        store.query(action=AuditAction.SIGNED_IN)
    ) == 1


def test_query_bounds_the_date_range_inclusively(store):
    store.append(_event(minute=0))
    store.append(_event(minute=5))
    start = datetime(2026, 1, 1, 0, 5, tzinfo=timezone.utc)
    assert len(store.query(start=start)) == 1
    assert len(store.query(end=start)) == 2  # inclusive


def test_all_entries_is_insertion_ordered(store):
    for i in range(3):
        store.append(_event(actor=f"u{i}", minute=i))
    assert [r.actor_id for r in store.all_entries()] == ["u0", "u1", "u2"]


# --------------------------------------------------------------------- export
def test_export_csv_has_the_full_column_set(store, tmp_path: Path):
    store.append(_event())
    out = tmp_path / "access.csv"
    assert store.export_csv(out) == 1
    header = out.read_text(encoding="utf-8").splitlines()[0]
    for column in ("log_id", "source_ip", "outcome", "prev_hash", "entry_hash"):
        assert column in header


def test_export_csv_of_an_empty_log_writes_only_a_header(store, tmp_path: Path):
    out = tmp_path / "empty.csv"
    assert store.export_csv(out) == 0
    assert len(out.read_text(encoding="utf-8").strip().splitlines()) == 1


# ---------------------------------------------------------------- append-only
def test_update_is_blocked_by_the_database(store):
    """Immutability must hold against direct SQL, not just through this class."""
    store.append(_event())
    with pytest.raises(sqlalchemy.exc.DatabaseError, match="append-only"):
        with store._engine.begin() as conn:
            conn.execute(text("UPDATE access_audit_log SET actor_id='hacked'"))


def test_delete_is_blocked_by_the_database(store):
    store.append(_event())
    with pytest.raises(sqlalchemy.exc.DatabaseError, match="append-only"):
        with store._engine.begin() as conn:
            conn.execute(text("DELETE FROM access_audit_log"))
    assert len(store.all_entries()) == 1


def test_tampering_is_detected_once_the_guard_is_removed(store):
    """Drop the trigger (simulating an attacker with DB access) and mutate a row:
    the hash chain must still catch it — defence in depth, not one control."""
    store.append(_event())
    store.append(_event(minute=1))
    with store._engine.begin() as conn:
        conn.execute(text("DROP TRIGGER access_audit_log_no_update"))
        conn.execute(text("UPDATE access_audit_log SET actor_id='mallory' WHERE log_id=1"))
    with pytest.raises(ChainIntegrityError) as exc:
        store.verify_chain()
    assert exc.value.log_id == 1


# ------------------------------------------------------------------ wiring
def test_store_reopens_existing_data(tmp_path: Path):
    """Reopening must not re-create or wipe the table, and the chain must survive."""
    path = tmp_path / "access_audit.db"
    first = AccessAuditStore(path)
    first.append(_event())
    first.close()

    second = AccessAuditStore(path)
    try:
        assert len(second.all_entries()) == 1
        second.append(_event(minute=1))
        assert second.verify_chain() is True
    finally:
        second.close()


def test_resolution_prefers_database_url_when_set(tmp_path, monkeypatch):
    """The O-3 fix: an explicit DATABASE_URL must pull the access-audit log into the
    same engine as accounts, instead of leaving it on a local file."""
    monkeypatch.delenv("DOCSORT_ACCESS_AUDIT_DB", raising=False)
    monkeypatch.setattr("backend.auth.access_audit.DATABASE_URL_FROM_ENV", True)
    from backend.auth.access_audit import resolve_access_audit_store
    from backend.db import engine as global_engine

    store = resolve_access_audit_store()
    try:
        assert store.path == str(global_engine.url)
    finally:
        store.close()


def test_env_override_wins_over_database_url(tmp_path, monkeypatch):
    monkeypatch.setenv("DOCSORT_ACCESS_AUDIT_DB", str(tmp_path / "override.db"))
    monkeypatch.setattr("backend.auth.access_audit.DATABASE_URL_FROM_ENV", True)
    from backend.auth.access_audit import resolve_access_audit_store

    store = resolve_access_audit_store()
    try:
        assert "override.db" in store.path
    finally:
        store.close()


def test_concurrent_appends_keep_the_chain_intact(tmp_path: Path):
    """The store swapped AuditWriter's single locked connection for a pooled session
    factory, so the read-last-hash -> compute -> insert sequence must still be
    serialized: a race would fork the chain and break verify_chain()."""
    import threading

    store = AccessAuditStore(tmp_path / "concurrent.db")
    errors: list[str] = []

    def worker(worker_id: int) -> None:
        try:
            for n in range(10):
                store.append(_event(actor=f"u{worker_id}-{n}"))
        except Exception as exc:  # pragma: no cover - only on a real race
            errors.append(repr(exc))

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    try:
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert errors == []
        assert len(store.all_entries()) == 80
        assert store.verify_chain() is True
    finally:
        store.close()


def test_per_run_audit_writer_is_untouched(tmp_path: Path):
    """The per-run audit.db must remain a plain file-backed AuditWriter — it is a
    run output artifact (downloaded, retention-swept), not app-global state."""
    writer = AuditWriter(tmp_path / "audit.db")
    try:
        rec = writer.append(_event(AuditAction.CLASSIFIED, file_id="abc", page=1))
        assert rec.page_id == "abc#p1"
        assert writer.verify_chain() is True
        assert (tmp_path / "audit.db").exists()  # still a real file on disk
    finally:
        writer.close()
