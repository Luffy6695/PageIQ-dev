"""Epic M / T7 — generalized audit substrate + access-audit log.

Covers: the access/account events (sign-in, failed sign-in, lockout, sign-out,
permission denial, and account create/deactivate/reset) recorded on the SAME
hash-chained ``AuditWriter`` substrate (AC6), written to the app-global
access-audit DB with who / from where (source_ip) / outcome, plus the nullable
``page_id`` generalization and its backward-compatible hash chain.

Isolated DBs per test (own user + access-audit files) so lockout accounting never
leaks across tests.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.audit import GENESIS_HASH, AuditWriter, _entry_hash
from backend.models import AuditAction, AuditEvent


# --------------------------------------------------------------------------- #
# Unit: AuditWriter generalization (nullable page_id, source_ip/outcome, chain)
# --------------------------------------------------------------------------- #
def test_audit_writer_mixes_page_and_access_events_and_verifies(tmp_path: Path):
    w = AuditWriter(tmp_path / "audit.db")
    try:
        # A page-scoped classification event (legacy shape).
        page = w.append(
            AuditEvent(
                timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
                source_file_id="abc",
                source_page_number=1,
                action=AuditAction.CLASSIFIED,
                from_value=None,
                to_value="ID Proof",
                actor="baseline-0.1",
                confidence=0.9,
            )
        )
        # A non-page-scoped access event (M/T7): null page_id + source_ip/outcome.
        access = w.append(
            AuditEvent(
                timestamp=datetime(2026, 1, 1, 0, 1, tzinfo=timezone.utc),
                source_file_id=None,
                source_page_number=None,
                action=AuditAction.SIGNED_IN,
                from_value=None,
                to_value=None,
                actor="root",
                confidence=None,
                source_ip="10.0.0.9",
                outcome="success",
            )
        )
        assert page.page_id == "abc#p1" and page.source_ip is None
        assert access.page_id is None
        assert access.source_ip == "10.0.0.9" and access.outcome == "success"
        assert w.verify_chain() is True
    finally:
        w.close()


def test_pre_t7_audit_db_still_verifies_after_migration(tmp_path: Path):
    """A DB written by the pre-T7 schema (no source_ip/outcome; legacy hash) must
    keep verifying: the migration only ADDs nullable columns, and NULL optionals are
    omitted from the hash, so the original digest is unchanged (§0.5)."""
    import sqlite3

    db = tmp_path / "audit.db"
    legacy_fields = {
        "timestamp": "2026-01-01T00:00:00+00:00",
        "action": "classified",
        "page_id": "abc#p1",
        "actor_id": "baseline-0.1",
        "before_value": None,
        "after_value": "ID Proof",
        "confidence": 0.9,
    }
    entry_hash = _entry_hash(GENESIS_HASH, legacy_fields)
    conn = sqlite3.connect(str(db))
    conn.execute(
        "CREATE TABLE audit_log ("
        "log_id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT NOT NULL, "
        "action TEXT NOT NULL, page_id TEXT NOT NULL, actor_id TEXT NOT NULL, "
        "before_value TEXT, after_value TEXT, confidence REAL, "
        "prev_hash TEXT NOT NULL, entry_hash TEXT NOT NULL)"
    )
    conn.execute(
        "INSERT INTO audit_log (timestamp, action, page_id, actor_id, before_value, "
        "after_value, confidence, prev_hash, entry_hash) VALUES (?,?,?,?,?,?,?,?,?)",
        (*legacy_fields.values(), GENESIS_HASH, entry_hash),
    )
    conn.commit()
    conn.close()

    # Reopen with the T7 writer (migration adds source_ip/outcome): the legacy row
    # still verifies, and a new page-scoped event chains onto it cleanly. (Access
    # events go to the separate, fresh access-audit DB whose page_id is nullable —
    # a pre-existing per-run audit.db only ever receives page-scoped events.)
    w = AuditWriter(db)
    try:
        assert w.verify_chain() is True
        w.append(
            AuditEvent(
                timestamp=datetime(2026, 1, 2, tzinfo=timezone.utc),
                source_file_id="abc",
                source_page_number=2,
                action=AuditAction.CLASSIFIED,
                from_value=None,
                to_value="ID Proof",
                actor="baseline-0.1",
                confidence=0.8,
            )
        )
        assert w.verify_chain() is True
    finally:
        w.close()


def test_access_audit_csv_export_includes_new_columns(tmp_path: Path):
    w = AuditWriter(tmp_path / "audit.db")
    try:
        w.append(
            AuditEvent(
                timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
                source_file_id=None,
                source_page_number=None,
                action=AuditAction.SIGNED_IN,
                from_value=None,
                to_value=None,
                actor="root",
                confidence=None,
                source_ip="1.2.3.4",
                outcome="success",
            )
        )
        out = tmp_path / "access.csv"
        w.export_csv(out)
        header = out.read_text(encoding="utf-8").splitlines()[0]
        assert "source_ip" in header and "outcome" in header
    finally:
        w.close()


# --------------------------------------------------------------------------- #
# Integration: access events over the API
# --------------------------------------------------------------------------- #
@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DOCSORT_USER_DB", str(tmp_path / "users.db"))
    monkeypatch.setenv("DOCSORT_ACCESS_AUDIT_DB", str(tmp_path / "access_audit.db"))
    monkeypatch.setenv("DOCSORT_SESSION_SECRET", "test-secret")
    monkeypatch.setenv("DOCSORT_BOOTSTRAP_ADMIN", "admin")
    monkeypatch.setenv("DOCSORT_BOOTSTRAP_PASSWORD", "admin-pass-123")
    from backend.api.app import create_app

    c = TestClient(create_app())
    c.get("/api/auth/me")  # force the user store to build (bootstraps admin)
    yield c
    for attr in ("user_store", "access_auditor"):
        obj = getattr(c.app.state, attr, None)
        if obj is not None:
            obj.close()
    c.close()


def _events(client, action):
    """Access-audit rows for an action (the app's live access auditor)."""
    return client.app.state.access_auditor.query(action=action)


def test_sign_in_success_and_signout_are_logged(client):
    assert client.post(
        "/api/auth/login", json={"username": "admin", "password": "admin-pass-123"}
    ).status_code == 200
    assert client.post("/api/auth/logout").status_code == 200

    signed_in = _events(client, AuditAction.SIGNED_IN)
    assert len(signed_in) == 1
    assert signed_in[0].actor_id == "admin"
    assert signed_in[0].outcome == "success"
    assert signed_in[0].page_id is None
    assert signed_in[0].source_ip is not None  # "from where" recorded (AC6)

    assert len(_events(client, AuditAction.SIGNED_OUT)) == 1
    assert client.app.state.access_auditor.verify_chain() is True


def test_failed_sign_in_is_logged_denied(client):
    assert client.post(
        "/api/auth/login", json={"username": "admin", "password": "wrong"}
    ).status_code == 401
    failed = _events(client, AuditAction.SIGN_IN_FAILED)
    assert len(failed) == 1 and failed[0].outcome == "denied"


def test_repeated_failures_lock_the_account_and_are_logged(client):
    store = client.app.state.user_store
    store.create_user("lockme", "right-pass-123", "operator")

    # Five wrong-password attempts (default lockout_threshold) lock the account.
    for _ in range(5):
        assert client.post(
            "/api/auth/login", json={"username": "lockme", "password": "nope"}
        ).status_code == 401

    # The lockout is recorded, and now even the CORRECT password is refused.
    assert len(_events(client, AuditAction.ACCOUNT_LOCKED)) >= 1
    locked = client.post("/api/auth/login", json={"username": "lockme", "password": "right-pass-123"})
    assert locked.status_code == 401
    assert client.app.state.access_auditor.verify_chain() is True


def test_permission_denied_is_logged(client):
    client.app.state.user_store.create_user("op1", "op-pass-123", "operator")
    client.post("/api/auth/login", json={"username": "op1", "password": "op-pass-123"})

    # Operator hitting a Reviewer/Auditor-only endpoint -> 403 + permission_denied.
    assert client.get("/api/review/queue").status_code == 403
    denied = _events(client, AuditAction.PERMISSION_DENIED)
    assert len(denied) == 1
    assert denied[0].actor_id == "op1" and denied[0].outcome == "denied"
    assert "/api/review/queue" in (denied[0].after_value or "")


def test_account_lifecycle_events_are_logged(client):
    client.post("/api/auth/login", json={"username": "admin", "password": "admin-pass-123"})

    created = client.post("/api/admin/users", json={"username": "carol", "role": "reviewer"})
    assert created.status_code == 201
    user_id = created.json()["user_id"]
    assert client.post(f"/api/admin/users/{user_id}/reset").status_code == 200
    assert client.post(f"/api/admin/users/{user_id}/deactivate").status_code == 200

    assert len(_events(client, AuditAction.ACCOUNT_CREATED)) == 1
    assert len(_events(client, AuditAction.PASSWORD_RESET)) == 1
    assert len(_events(client, AuditAction.ACCOUNT_DEACTIVATED)) == 1
    # All account events name the acting admin and carry the target account.
    assert _events(client, AuditAction.ACCOUNT_CREATED)[0].actor_id == "admin"
    assert "carol" in (_events(client, AuditAction.ACCOUNT_DEACTIVATED)[0].after_value or "")
    assert client.app.state.access_auditor.verify_chain() is True
