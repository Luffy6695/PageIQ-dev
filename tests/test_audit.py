"""E-3 — Immutable, hash-chained audit log (AuditWriter).

Covers the E-3 acceptance criteria:
  * classify/review/correct/reject actions recorded with actor, timestamp,
    before/after value, confidence;
  * append-only — UPDATE and DELETE are blocked at the DB layer;
  * tamper-evident — a SHA-256 hash chain; verify_chain() detects a broken link;
  * queryable by page_id, actor, date range, and action type, with CSV export;
  * edge cases: empty log, genesis linkage, DB (re)initialization.
"""
from __future__ import annotations

import sqlite3
from datetime import datetime

import pytest
import sqlalchemy as sa

from backend.audit import (
    GENESIS_HASH,
    AuditWriter,
    ChainIntegrityError,
    get_audit_writer,
    reset_audit_writer,
)
from backend.models import AuditAction, AuditEvent


# --------------------------------------------------------------------------- #
# Builders
# --------------------------------------------------------------------------- #
def _event(
    page: int = 1,
    action: AuditAction = AuditAction.CLASSIFIED,
    actor: str = "system",
    *,
    file_id: str = "blobA",
    minute: int = 0,
    from_value=None,
    to_value="Life Insurance Beneficiary Form",
    confidence=0.9,
) -> AuditEvent:
    return AuditEvent(
        timestamp=datetime(2026, 7, 3, 12, minute),
        source_file_id=file_id,
        source_page_number=page,
        action=action,
        from_value=from_value,
        to_value=to_value,
        actor=actor,
        confidence=confidence,
    )


@pytest.fixture
def writer(tmp_path):
    w = AuditWriter(tmp_path / "audit.db")
    yield w
    w.close()


# --------------------------------------------------------------------------- #
# Initialization
# --------------------------------------------------------------------------- #
def test_database_initializes_with_schema(tmp_path):
    db = tmp_path / "audit.db"
    AuditWriter(db).close()
    assert db.exists()
    conn = sqlite3.connect(str(db))
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    triggers = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='trigger'")}
    conn.close()
    assert "audit_log" in tables
    assert {"audit_log_no_update", "audit_log_no_delete"} <= triggers


def test_reinitialization_is_idempotent(tmp_path):
    db = tmp_path / "audit.db"
    AuditWriter(db).append(_event())
    # Re-opening the same DB must not wipe or duplicate schema.
    w2 = AuditWriter(db)
    assert len(w2.all_entries()) == 1
    w2.close()


def test_empty_log_verifies_and_queries_empty(writer):
    assert writer.verify_chain() is True
    assert writer.all_entries() == []
    assert writer.query(page_id="blobA#p1") == []


# --------------------------------------------------------------------------- #
# Append + schema fields
# --------------------------------------------------------------------------- #
def test_appended_entry_is_retrievable_with_all_fields(writer):
    rec = writer.append(_event(page=5, actor="analyst_1", from_value="A", to_value="B", confidence=0.42))
    (stored,) = writer.all_entries()
    assert stored.log_id == rec.log_id == 1
    assert stored.page_id == "blobA#p5"
    assert stored.actor_id == "analyst_1"
    assert stored.action == "classified"
    assert stored.before_value == "A"
    assert stored.after_value == "B"
    assert stored.confidence == 0.42
    assert stored.timestamp == "2026-07-03T12:00:00"


def test_all_four_action_types_recorded(writer):
    for action in (
        AuditAction.CLASSIFIED,
        AuditAction.REVIEWED,
        AuditAction.CORRECTED,
        AuditAction.REJECTED,
    ):
        writer.append(_event(action=action))
    actions = [r.action for r in writer.all_entries()]
    assert actions == ["classified", "reviewed", "corrected", "rejected"]


# --------------------------------------------------------------------------- #
# Hash chain
# --------------------------------------------------------------------------- #
def test_first_entry_links_to_genesis(writer):
    rec = writer.append(_event())
    assert rec.prev_hash == GENESIS_HASH
    assert len(rec.entry_hash) == 64  # SHA-256 hex


def test_each_entry_links_to_previous(writer):
    r1 = writer.append(_event(page=1))
    r2 = writer.append(_event(page=2))
    r3 = writer.append(_event(page=3))
    assert r2.prev_hash == r1.entry_hash
    assert r3.prev_hash == r2.entry_hash


def test_verify_chain_passes_for_intact_log(writer):
    for pg in range(1, 6):
        writer.append(_event(page=pg, minute=pg))
    assert writer.verify_chain() is True


# --------------------------------------------------------------------------- #
# Append-only enforcement (DB-layer triggers)
# --------------------------------------------------------------------------- #
def _raw_sql(writer, statement: str):
    """Run raw SQL straight at the writer's database, bypassing the Python API.

    The point of the append-only triggers is that they hold against a direct SQL
    connection, not just against :class:`AuditWriter` — so this test has to reach
    past the API deliberately (S-3 keeps the guarantee on both engines).
    """
    with writer._engine.begin() as conn:
        conn.execute(sa.text(statement))


def test_update_is_blocked_by_trigger(writer):
    writer.append(_event())
    with pytest.raises(sa.exc.DatabaseError, match="append-only"):
        _raw_sql(writer, "UPDATE audit_log SET actor_id='x' WHERE log_id=1")


def test_delete_is_blocked_by_trigger(writer):
    writer.append(_event())
    with pytest.raises(sa.exc.DatabaseError, match="append-only"):
        _raw_sql(writer, "DELETE FROM audit_log WHERE log_id=1")


# --------------------------------------------------------------------------- #
# Tamper detection
# --------------------------------------------------------------------------- #
def test_tampering_with_a_value_breaks_the_chain(tmp_path):
    db = tmp_path / "audit.db"
    w = AuditWriter(db)
    for pg in (1, 2, 3):
        w.append(_event(page=pg, minute=pg))
    w.close()

    # Simulate an attacker with raw DB access: drop the guard trigger and mutate.
    raw = sqlite3.connect(str(db))
    raw.execute("DROP TRIGGER audit_log_no_update")
    raw.execute("UPDATE audit_log SET after_value='FORGED' WHERE log_id=2")
    raw.commit()
    raw.close()

    w2 = AuditWriter(db)
    with pytest.raises(ChainIntegrityError) as exc:
        w2.verify_chain()
    assert exc.value.log_id == 2
    w2.close()


def test_tampering_by_deletion_breaks_the_chain(tmp_path):
    db = tmp_path / "audit.db"
    w = AuditWriter(db)
    for pg in (1, 2, 3):
        w.append(_event(page=pg, minute=pg))
    w.close()

    raw = sqlite3.connect(str(db))
    raw.execute("DROP TRIGGER audit_log_no_delete")
    raw.execute("DELETE FROM audit_log WHERE log_id=2")  # removes a link
    raw.commit()
    raw.close()

    w2 = AuditWriter(db)
    with pytest.raises(ChainIntegrityError) as exc:
        w2.verify_chain()
    assert exc.value.log_id == 3  # gap detected at the entry after the deleted one
    w2.close()


# --------------------------------------------------------------------------- #
# Query interface
# --------------------------------------------------------------------------- #
def _seed(writer):
    writer.append(_event(page=1, action=AuditAction.CLASSIFIED, actor="system", minute=1))
    writer.append(_event(page=2, action=AuditAction.CLASSIFIED, actor="system", minute=2))
    writer.append(_event(page=1, action=AuditAction.REVIEWED, actor="analyst_1", minute=3))
    writer.append(_event(page=1, action=AuditAction.CORRECTED, actor="analyst_2", minute=4))


def test_query_by_page_id(writer):
    _seed(writer)
    assert [r.log_id for r in writer.query(page_id="blobA#p1")] == [1, 3, 4]


def test_query_by_actor(writer):
    _seed(writer)
    assert [r.log_id for r in writer.query(actor_id="analyst_1")] == [3]


def test_query_by_action(writer):
    _seed(writer)
    assert [r.log_id for r in writer.query(action=AuditAction.CLASSIFIED)] == [1, 2]
    # Also accepts the string value.
    assert [r.log_id for r in writer.query(action="corrected")] == [4]


def test_query_by_date_range(writer):
    _seed(writer)
    got = writer.query(
        start=datetime(2026, 7, 3, 12, 2), end=datetime(2026, 7, 3, 12, 3)
    )
    assert [r.log_id for r in got] == [2, 3]


def test_query_filters_combine_with_and(writer):
    _seed(writer)
    got = writer.query(page_id="blobA#p1", action=AuditAction.CLASSIFIED)
    assert [r.log_id for r in got] == [1]


def test_export_filtered_results_as_csv(tmp_path, writer):
    import csv

    _seed(writer)
    out = tmp_path / "audit_export.csv"
    n = writer.export_csv(out, page_id="blobA#p1")
    assert n == 3
    with out.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert [int(r["log_id"]) for r in rows] == [1, 3, 4]
    assert "entry_hash" in rows[0] and "page_id" in rows[0]


# --------------------------------------------------------------------------- #
# Singleton accessor
# --------------------------------------------------------------------------- #
def test_get_audit_writer_is_singleton(tmp_path):
    reset_audit_writer()
    try:
        w1 = get_audit_writer(tmp_path / "audit.db")
        w2 = get_audit_writer(tmp_path / "other.db")  # path ignored after first call
        assert w1 is w2
    finally:
        reset_audit_writer()


# --------------------------------------------------------------------------- #
# Integration — classify + review + correct all produce audit entries
# --------------------------------------------------------------------------- #
def test_integration_classify_review_correct_produce_entries(writer):
    # A page's lifecycle: classified by the system, reviewed then corrected by a human.
    writer.append(_event(page=7, action=AuditAction.CLASSIFIED, actor="baseline-0.1",
                         to_value="Unknown", confidence=0.2, minute=1))
    writer.append(_event(page=7, action=AuditAction.REVIEWED, actor="analyst_1",
                         from_value="Unknown", to_value="Unknown", confidence=None, minute=2))
    writer.append(_event(page=7, action=AuditAction.CORRECTED, actor="analyst_1",
                         from_value="Unknown", to_value="Death Certificate", confidence=None, minute=3))

    lifecycle = writer.query(page_id="blobA#p7")
    assert [r.action for r in lifecycle] == ["classified", "reviewed", "corrected"]
    assert lifecycle[-1].after_value == "Death Certificate"
    # The full chain is still verifiable end to end.
    assert writer.verify_chain() is True
