"""Epic M / T1 — session-based auth foundation.

Covers the T1 slice of the Identity & Access epic: Argon2id password hashing
(AC2), the app-global user + server-side session store, and the login / logout /
me HTTP surface with a configurable idle timeout (AC7). The full cross-role
permission contract (AC1/AC3, every action as every role) is a later task
(tests/test_auth_contract.py) and is not attempted here.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.auth.passwords import hash_password, verify_password
from backend.auth.session import _is_expired
from backend.auth.store import UserStore, UserStoreError, ensure_bootstrap_admin


# --------------------------------------------------------------------------- #
# Passwords (AC2)
# --------------------------------------------------------------------------- #
def test_password_hash_is_not_reversible_and_verifies():
    h = hash_password("correct horse battery staple")
    assert h != "correct horse battery staple"  # never stored in the clear
    assert h.startswith("$argon2id$")           # Argon2id, per §0.3
    assert verify_password(h, "correct horse battery staple") is True
    assert verify_password(h, "wrong password") is False


def test_password_hashes_are_salted_and_unique():
    assert hash_password("same") != hash_password("same")  # random per-hash salt


def test_verify_is_false_on_garbage_hash_and_empty_inputs():
    assert verify_password("not-a-hash", "x") is False
    assert verify_password("", "x") is False
    with pytest.raises(ValueError):
        hash_password("")


# --------------------------------------------------------------------------- #
# User store
# --------------------------------------------------------------------------- #
def test_create_and_fetch_user(tmp_path: Path):
    store = UserStore(tmp_path / "users.db")
    try:
        user = store.create_user("Alice", "pw12345", "reviewer")
        assert user.role == "reviewer" and user.is_active
        # Lookup is case-insensitive; the hash is stored, never the plaintext.
        assert store.get_user_by_username("alice").user_id == user.user_id
        assert store.get_user_by_id(user.user_id).username == "Alice"
        assert "pw12345" not in user.password_hash
        assert store.count_users() == 1
    finally:
        store.close()


def test_duplicate_username_and_bad_role_rejected(tmp_path: Path):
    store = UserStore(tmp_path / "users.db")
    try:
        store.create_user("bob", "pw12345", "operator")
        with pytest.raises(UserStoreError):
            store.create_user("BOB", "other", "operator")  # case-insensitive clash
        with pytest.raises(UserStoreError):
            store.create_user("carol", "pw12345", "superuser")  # not a valid role
    finally:
        store.close()


def test_session_lifecycle_and_expiry(tmp_path: Path):
    store = UserStore(tmp_path / "users.db")
    try:
        user = store.create_user("dave", "pw12345", "auditor")
        t0 = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
        session = store.create_session(user.user_id, idle_timeout_minutes=30, now=t0)

        assert store.get_session(session.session_id) is not None
        assert _is_expired(session, t0 + timedelta(minutes=29)) is False
        assert _is_expired(session, t0 + timedelta(minutes=31)) is True

        # A touch slides the window forward from the new "now".
        store.touch_session(session.session_id, 30, now=t0 + timedelta(minutes=20))
        refreshed = store.get_session(session.session_id)
        assert _is_expired(refreshed, t0 + timedelta(minutes=45)) is False

        assert store.delete_session(session.session_id) is True
        assert store.get_session(session.session_id) is None
        assert store.delete_session(session.session_id) is False  # idempotent
    finally:
        store.close()


def test_bootstrap_admin_only_when_empty(tmp_path: Path):
    store = UserStore(tmp_path / "users.db")
    try:
        assert ensure_bootstrap_admin(store, None, "pw") is None          # no username
        admin = ensure_bootstrap_admin(store, "root", "pw12345")
        assert admin is not None and admin.role == "admin"
        # Idempotent: a second call is a no-op once an account exists.
        assert ensure_bootstrap_admin(store, "root2", "pw12345") is None
        assert store.count_users() == 1
    finally:
        store.close()


# --------------------------------------------------------------------------- #
# HTTP surface: login / me / logout (AC7)
# --------------------------------------------------------------------------- #
@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """A TestClient whose app uses an isolated user DB with a bootstrapped admin."""
    monkeypatch.setenv("DOCSORT_USER_DB", str(tmp_path / "users.db"))
    monkeypatch.setenv("DOCSORT_SESSION_SECRET", "test-secret")
    monkeypatch.setenv("DOCSORT_BOOTSTRAP_ADMIN", "admin")
    monkeypatch.setenv("DOCSORT_BOOTSTRAP_PASSWORD", "admin-pass-123")
    from backend.api.app import create_app

    return TestClient(create_app())


def test_me_requires_a_session(client: TestClient):
    assert client.get("/api/auth/me").status_code == 401


def test_login_me_logout_flow(client: TestClient):
    ok = client.post("/api/auth/login", json={"username": "admin", "password": "admin-pass-123"})
    assert ok.status_code == 200
    assert ok.json() == {"username": "admin", "role": "admin", "must_change_password": False}

    me = client.get("/api/auth/me")
    assert me.status_code == 200 and me.json()["username"] == "admin"

    assert client.post("/api/auth/logout").status_code == 200
    # Session invalidated immediately: the same client can no longer reach /me.
    assert client.get("/api/auth/me").status_code == 401


def test_login_rejects_bad_credentials(client: TestClient):
    assert client.post(
        "/api/auth/login", json={"username": "admin", "password": "wrong"}
    ).status_code == 401
    assert client.post(
        "/api/auth/login", json={"username": "ghost", "password": "whatever"}
    ).status_code == 401


def test_expired_session_is_rejected(client: TestClient):
    client.post("/api/auth/login", json={"username": "admin", "password": "admin-pass-123"})
    # Force every open session to have already expired, then re-check.
    store = client.app.state.user_store
    past = (datetime.now(timezone.utc) - timedelta(minutes=1)).isoformat()
    # Force every open session past its expiry (SQLAlchemy store; portable UPDATE).
    from sqlalchemy import update

    from backend.auth.models_db import SessionRow

    with store._Session.begin() as s:
        s.execute(update(SessionRow).values(expires_at=past))
    assert client.get("/api/auth/me").status_code == 401


def test_health_still_open_without_auth(client: TestClient):
    """T1 adds the front door but does not gate the business routers (that is a
    later task); health must remain reachable without a session (AC1 exemption)."""
    assert client.get("/api/health").status_code == 200
