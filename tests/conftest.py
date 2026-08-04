"""Shared test configuration for the auth-gated API (Epic M).

Since T2 gates every business endpoint behind a session + role, tests that drive
the HTTP surface must authenticate. This module:

  * sets the auth environment (session secret + an isolated, temp user DB with a
    bootstrapped admin) **at import time** — before any test module builds an app
    at module scope (e.g. tests/test_api.py) — so the store is seeded and login
    works everywhere; and
  * exposes fixtures that return a ``TestClient`` already signed in as a given
    role (``admin_client``, ``operator_client``, ``reviewer_client``,
    ``auditor_client``) plus an ``anon_client`` with no session.

The comprehensive "every action as every role" contract matrix is a later task
(tests/test_auth_contract.py); these fixtures are the minimum needed to keep the
suite green under gating and to test the T2 mechanism.
"""
from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path

import pytest

# --- Database isolation: NEVER let the suite touch a real database ----------- #
# backend.db loads a local `.env` (so a developer can point the app at Postgres
# without exporting variables), and it reads DATABASE_URL at import time. Without
# this, running pytest on a machine that has `.env` set to a shared/production
# Postgres would run the whole suite — including tests that create, deactivate, and
# delete accounts — against real data.
#
# Forced with `pop` + assignment rather than `setdefault`: an inherited value is
# exactly the case we must override, so honouring it would defeat the purpose. Tests
# that specifically exercise Postgres wiring set their own URL via monkeypatch, which
# still works because this runs at import time only.
_DB_DIR = tempfile.mkdtemp(prefix="docsort-test-db-")
os.environ.pop("DOCSORT_DB_SSLMODE", None)
os.environ.pop("DOCSORT_DB_SSLROOTCERT", None)
os.environ["DATABASE_URL"] = f"sqlite:///{(Path(_DB_DIR) / 'pageiq.db').as_posix()}"

# --- Auth env, set before test modules import (pytest loads conftest first) --- #
_AUTH_DIR = tempfile.mkdtemp(prefix="docsort-test-auth-")
os.environ.setdefault("DOCSORT_SESSION_SECRET", "test-secret")
os.environ.setdefault("DOCSORT_USER_DB", str(Path(_AUTH_DIR) / "users.db"))
os.environ.setdefault("DOCSORT_ACCESS_AUDIT_DB", str(Path(_AUTH_DIR) / "access_audit.db"))
os.environ.setdefault("DOCSORT_BOOTSTRAP_ADMIN", "admin")
os.environ.setdefault("DOCSORT_BOOTSTRAP_PASSWORD", "admin-pass-123")
# The pipeline runs asynchronously in prod (start -> poll status -> fetch result,
# so a slow OCR/handwritten run can't 504). Under tests run it INLINE so the run is
# complete by the time POST returns — deterministic, no thread timing. The HTTP
# contract is identical; run_pipeline() below drives the same start/poll/result flow.
os.environ.setdefault("DOCSORT_PIPELINE_SYNC", "1")

# Passwords for the per-role seed accounts created on demand by role_client.
_ROLE_PASSWORD = "role-pass-123"


def login(client, username: str, password: str) -> None:
    """Sign ``client`` in; assert it worked so a broken login fails loudly."""
    resp = client.post("/api/auth/login", json={"username": username, "password": password})
    assert resp.status_code == 200, f"login failed for {username}: {resp.status_code} {resp.text}"


def run_pipeline(client, upload_id: str, *, timeout_s: float = 30.0) -> dict:
    """Run the async pipeline to completion and return its result JSON.

    Mirrors the frontend flow: POST to start (202), poll ``.../status`` until the
    run is terminal, then GET ``.../result``. With DOCSORT_PIPELINE_SYNC the run
    completes inline so the first poll is already ``succeeded``; the loop is a
    safety net for any non-sync deployment. Asserts loudly on failure/timeout.
    """
    start = client.post(f"/api/ingest/pipeline/{upload_id}")
    assert start.status_code == 202, f"pipeline start failed: {start.status_code} {start.text}"
    deadline = time.monotonic() + timeout_s
    while True:
        st = client.get(f"/api/ingest/pipeline/{upload_id}/status")
        assert st.status_code == 200, st.text
        state = st.json()["status"]
        if state == "succeeded":
            break
        if state == "failed":
            raise AssertionError(f"pipeline failed: {st.json().get('error')}")
        if time.monotonic() > deadline:
            raise AssertionError(f"pipeline did not finish within {timeout_s}s (last={state!r})")
        time.sleep(0.05)
    res = client.get(f"/api/ingest/pipeline/{upload_id}/result")
    assert res.status_code == 200, res.text
    return res.json()


@pytest.fixture()
def anon_client():
    """A TestClient with no session (for 401 / exemption checks).

    Closes the app's lazily-built user store on teardown so per-test app instances
    don't leak SQLite connections to the shared user DB across the session.
    """
    from fastapi.testclient import TestClient

    from backend.api.app import create_app

    client = TestClient(create_app())
    yield client
    store = getattr(client.app.state, "user_store", None)
    if store is not None:
        store.close()
    auditor = getattr(client.app.state, "access_auditor", None)
    if auditor is not None:
        auditor.close()
    client.close()


@pytest.fixture()
def role_client(anon_client):
    """Factory: return a client signed in as a freshly-created user of a given role.

    Reuses the app's bootstrapped user store; creates the role account directly in
    the store (account-creation *endpoints* are a later task, T4) then logs in.
    """
    created: set[str] = set()

    def _make(role: str):
        # Force the app's lazy user store to be built (an auth-gated request does
        # it), then seed the role account directly in it.
        anon_client.get("/api/auth/me")
        store = anon_client.app.state.user_store
        username = f"{role}-user"
        if username not in created:
            if store.get_user_by_username(username) is None:
                store.create_user(username, _ROLE_PASSWORD, role)
            created.add(username)
        login(anon_client, username, _ROLE_PASSWORD)
        return anon_client

    return _make


@pytest.fixture()
def admin_client(anon_client):
    login(anon_client, "admin", "admin-pass-123")
    return anon_client


@pytest.fixture()
def operator_client(role_client):
    return role_client("operator")


@pytest.fixture()
def reviewer_client(role_client):
    return role_client("reviewer")


@pytest.fixture()
def auditor_client(role_client):
    return role_client("auditor")
