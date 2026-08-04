"""Epic M / T4 — Admin account-management endpoints.

Covers the T4 slice: Admin-only create / list / deactivate / reset under
``/api/admin/*`` plus the self-service ``/api/auth/change-password`` that completes
the forced-first-login change. The account-lifecycle *audit events* are a later
task (T7); "deactivation preserves history" is verified here by the row surviving
(never deleted).
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from backend.api.app import create_app

# Ad-hoc clients created within a test (each opens its own connection to the shared
# user DB); closed after every test so connections don't accumulate over the run.
_OPEN_CLIENTS: list[TestClient] = []


@pytest.fixture(autouse=True)
def _close_adhoc_clients():
    yield
    while _OPEN_CLIENTS:
        client = _OPEN_CLIENTS.pop()
        store = getattr(client.app.state, "user_store", None)
        if store is not None:
            store.close()
        client.close()


def _fresh_client() -> TestClient:
    """A brand-new client/app (shares the conftest user DB via DOCSORT_USER_DB)."""
    client = TestClient(create_app())
    _OPEN_CLIENTS.append(client)
    return client


def _client_as(role: str) -> TestClient:
    """A fresh client signed in as a newly-seeded account of ``role``."""
    client = _fresh_client()
    client.get("/api/auth/me")  # force the lazy user store to build
    store = client.app.state.user_store
    username = f"{role}-admintest"
    if store.get_user_by_username(username) is None:
        store.create_user(username, "seed-pass-123", role)
    client.post("/api/auth/login", json={"username": username, "password": "seed-pass-123"})
    return client


# --------------------------------------------------------------------------- #
# Gating: Admin-only (AC1/AC3 applied to the admin surface)
# --------------------------------------------------------------------------- #
def test_admin_endpoints_reject_non_admins_and_anonymous():
    assert _fresh_client().get("/api/admin/users").status_code == 401  # no session
    for role in ("operator", "reviewer", "auditor"):
        client = _client_as(role)
        assert client.get("/api/admin/users").status_code == 403, role
        assert client.post(
            "/api/admin/users", json={"username": "x", "role": "operator"}
        ).status_code == 403, role


# --------------------------------------------------------------------------- #
# Create (AC4) — role + one-time credential + forced first-login change
# --------------------------------------------------------------------------- #
def test_admin_creates_account_with_one_time_password(admin_client):
    resp = admin_client.post(
        "/api/admin/users", json={"username": "op.new", "role": "operator"}
    )
    assert resp.status_code == 201
    body = resp.json()
    assert body["role"] == "operator"
    assert body["must_change_password"] is True
    assert body["is_active"] is True
    temp = body["temporary_password"]
    assert temp  # a credential was issued to hand over

    # It shows up in the admin listing.
    listing = admin_client.get("/api/admin/users").json()
    assert any(u["username"] == "op.new" for u in listing)

    # The new account can sign in with the issued password and is flagged to change it.
    newcomer = _fresh_client()
    login = newcomer.post("/api/auth/login", json={"username": "op.new", "password": temp})
    assert login.status_code == 200
    assert login.json()["must_change_password"] is True
    assert newcomer.get("/api/auth/me").json()["must_change_password"] is True


def test_create_rejects_duplicate_and_invalid_role(admin_client):
    admin_client.post("/api/admin/users", json={"username": "dup.user", "role": "reviewer"})
    dup = admin_client.post("/api/admin/users", json={"username": "DUP.USER", "role": "reviewer"})
    assert dup.status_code == 409  # case-insensitive clash
    bad = admin_client.post("/api/admin/users", json={"username": "wiz", "role": "wizard"})
    assert bad.status_code == 422  # role not one of the four


# --------------------------------------------------------------------------- #
# Deactivate (AC4) — preserves history, revokes access + sessions
# --------------------------------------------------------------------------- #
def test_deactivate_preserves_history_and_blocks_signin(admin_client):
    created = admin_client.post(
        "/api/admin/users", json={"username": "gone.user", "role": "auditor"}
    ).json()
    temp = created["temporary_password"]

    resp = admin_client.post(f"/api/admin/users/{created['user_id']}/deactivate")
    assert resp.status_code == 200
    assert resp.json()["is_active"] is False
    assert resp.json()["deactivated_at"] is not None

    # History preserved: the account is still present (deactivated, not deleted).
    listing = admin_client.get("/api/admin/users").json()
    row = next(u for u in listing if u["username"] == "gone.user")
    assert row["is_active"] is False

    # A deactivated account cannot sign in.
    assert _fresh_client().post(
        "/api/auth/login", json={"username": "gone.user", "password": temp}
    ).status_code == 401


def test_deactivate_revokes_active_sessions(admin_client):
    created = admin_client.post(
        "/api/admin/users", json={"username": "live.user", "role": "operator"}
    ).json()
    temp = created["temporary_password"]

    victim = _fresh_client()
    victim.post("/api/auth/login", json={"username": "live.user", "password": temp})
    assert victim.get("/api/auth/me").status_code == 200  # session live

    admin_client.post(f"/api/admin/users/{created['user_id']}/deactivate")
    assert victim.get("/api/auth/me").status_code == 401  # session revoked immediately


def test_deactivate_self_and_unknown_are_rejected(admin_client):
    me_id = admin_client.app.state.user_store.get_user_by_username("admin").user_id
    assert admin_client.post(f"/api/admin/users/{me_id}/deactivate").status_code == 400
    assert admin_client.post("/api/admin/users/nope/deactivate").status_code == 404


# --------------------------------------------------------------------------- #
# Reset (AC4) — new one-time credential, old one dies
# --------------------------------------------------------------------------- #
def test_reset_issues_new_credential_and_kills_old(admin_client):
    created = admin_client.post(
        "/api/admin/users", json={"username": "reset.user", "role": "reviewer"}
    ).json()
    old_temp = created["temporary_password"]

    reset = admin_client.post(f"/api/admin/users/{created['user_id']}/reset")
    assert reset.status_code == 200
    new_temp = reset.json()["temporary_password"]
    assert new_temp != old_temp
    assert reset.json()["must_change_password"] is True

    # Old credential no longer works; the freshly-issued one does.
    assert _fresh_client().post(
        "/api/auth/login", json={"username": "reset.user", "password": old_temp}
    ).status_code == 401
    assert _fresh_client().post(
        "/api/auth/login", json={"username": "reset.user", "password": new_temp}
    ).status_code == 200


def test_reset_unknown_user_is_404(admin_client):
    assert admin_client.post("/api/admin/users/nope/reset").status_code == 404


# --------------------------------------------------------------------------- #
# Self-service change-password — completes the forced-first-login change
# --------------------------------------------------------------------------- #
def test_change_password_clears_must_change_and_rotates_credential(admin_client):
    created = admin_client.post(
        "/api/admin/users", json={"username": "changer", "role": "operator"}
    ).json()
    temp = created["temporary_password"]

    user = _fresh_client()
    user.post("/api/auth/login", json={"username": "changer", "password": temp})

    # Wrong current password and reusing the same password are both rejected.
    assert user.post(
        "/api/auth/change-password",
        json={"current_password": "wrong", "new_password": "brand-new-123"},
    ).status_code == 400
    assert user.post(
        "/api/auth/change-password",
        json={"current_password": temp, "new_password": temp},
    ).status_code == 400

    ok = user.post(
        "/api/auth/change-password",
        json={"current_password": temp, "new_password": "brand-new-123"},
    )
    assert ok.status_code == 200
    assert ok.json()["must_change_password"] is False

    # The rotation took: old password fails, new one works, flag cleared.
    assert _fresh_client().post(
        "/api/auth/login", json={"username": "changer", "password": temp}
    ).status_code == 401
    after = _fresh_client()
    login = after.post(
        "/api/auth/login", json={"username": "changer", "password": "brand-new-123"}
    )
    assert login.status_code == 200
    assert login.json()["must_change_password"] is False
