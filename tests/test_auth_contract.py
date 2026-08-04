"""Epic M — the Identity & Access contract tests (T8, §3).

The consolidated, cross-cutting contract for the whole epic: it verifies every
acceptance criterion (AC1–AC7) end-to-end against the real API, with the
centrepiece being the "**every action as every role**" permission matrix (AC3).
Where earlier per-task files (test_auth_session/roles/admin/identity/access_audit)
prove a single task in depth, this file asserts the contract holds *together*.

Each test builds a self-contained app with isolated user + access-audit DBs (so
lockout accounting and sessions never leak across tests) and one signed-in client
per role.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote

import pytest
from fastapi.testclient import TestClient

from backend.models import AuditAction
from tests.conftest import run_pipeline
from tests.test_extract_documents import _valid_text_pdf

ROLES = ("admin", "operator", "reviewer", "auditor")
ZERO = "0" * 32  # a well-formed but non-existent id (upload id / user id)
PW = "contract-pass-123"
USERNAMES = {"admin": "admin", "operator": "operator1", "reviewer": "reviewer1", "auditor": "auditor1"}


@pytest.fixture()
def app_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A fresh app with isolated DBs, a bootstrapped admin, and one account per role."""
    monkeypatch.setenv("DOCSORT_USER_DB", str(tmp_path / "users.db"))
    monkeypatch.setenv("DOCSORT_ACCESS_AUDIT_DB", str(tmp_path / "access_audit.db"))
    monkeypatch.setenv("DOCSORT_SESSION_SECRET", "test-secret")
    monkeypatch.setenv("DOCSORT_BOOTSTRAP_ADMIN", "admin")
    monkeypatch.setenv("DOCSORT_BOOTSTRAP_PASSWORD", PW)
    from backend.api.app import create_app

    app = create_app()
    boot = TestClient(app)
    boot.get("/api/auth/me")  # force the user store to build + bootstrap the admin
    store = app.state.user_store
    for role in ("operator", "reviewer", "auditor"):
        store.create_user(USERNAMES[role], PW, role)
    boot.close()
    yield app
    for attr in ("user_store", "access_auditor"):
        obj = getattr(app.state, attr, None)
        if obj is not None:
            obj.close()


@pytest.fixture()
def clients(app_env):
    """``anon`` + one client signed in per role (independent cookie jars, shared app)."""
    made = {"anon": TestClient(app_env)}
    for role, username in USERNAMES.items():
        c = TestClient(app_env)
        assert c.post("/api/auth/login", json={"username": username, "password": PW}).status_code == 200
        made[role] = c
    yield made
    for c in made.values():
        c.close()


# --------------------------------------------------------------------------- #
# The permission matrix (§4). `allowed` lists the roles that must NOT be denied;
# Admin is included everywhere ("everything below"). Payloads are shaped so an
# allowed role's only possible failure is NOT the auth gate (400/404/422 are fine).
# --------------------------------------------------------------------------- #
ACTIONS = [
    dict(name="pipeline_run", method="POST", path="/api/pipeline/run",
         json={"input_dir": "nope", "output_dir": "out"}, allowed={"admin", "operator"}),
    dict(name="upload", method="POST", path="/api/ingest/upload",
         files={"file": ("x.pdf", b"%PDF-1.4 not-a-real-pdf", "application/pdf")},
         allowed={"admin", "operator"}),
    dict(name="confirm_upload", method="POST", path=f"/api/ingest/confirm/{ZERO}",
         allowed={"admin", "operator"}),
    dict(name="run_on_upload", method="POST", path=f"/api/ingest/pipeline/{ZERO}",
         allowed={"admin", "operator"}),
    dict(name="review_queue", method="GET", path="/api/review/queue",
         allowed={"admin", "reviewer", "auditor"}),
    dict(name="review_queue_next", method="GET", path="/api/review/queue/next",
         allowed={"admin", "reviewer", "auditor"}),  # H-1 AC7: same gate as the queue
    dict(name="submit_correction", method="POST", path=f"/api/review/{quote('x#p1', safe='')}",
         json={"corrected_document_type": "Court Order"}, allowed={"admin", "reviewer"}),
    dict(name="ingest_review", method="POST", path=f"/api/ingest/review/{ZERO}",
         json={"page_id": "x#p1", "action": "confirm"}, allowed={"admin", "reviewer"}),
    dict(name="ingest_reset", method="POST", path=f"/api/ingest/review/{ZERO}/reset",
         json={"page_id": "x#p1"}, allowed={"admin", "reviewer"}),
    dict(name="taxonomy_types", method="GET", path="/api/taxonomy/types", allowed=set(ROLES)),
    dict(name="preview_meta", method="GET", path=f"/api/ingest/preview/{ZERO}", allowed=set(ROLES)),
    # H-1 security AC: the review-workbench page image requires auth — an
    # unauthenticated fetch must be rejected (401), authenticated roles allowed.
    dict(name="page_image", method="GET", path=f"/api/ingest/page/{ZERO}/1", allowed=set(ROLES)),
    dict(name="output_download", method="GET", path=f"/api/ingest/output/{ZERO}/records_csv",
         allowed=set(ROLES)),
    dict(name="admin_list", method="GET", path="/api/admin/users", allowed={"admin"}),
    dict(name="admin_create", method="POST", path="/api/admin/users",
         json={"username": "matrix-new", "role": "operator"}, allowed={"admin"}),
    dict(name="admin_deactivate", method="POST", path=f"/api/admin/users/{ZERO}/deactivate",
         allowed={"admin"}),
    dict(name="admin_reset", method="POST", path=f"/api/admin/users/{ZERO}/reset", allowed={"admin"}),
]


def _call(client: TestClient, spec: dict):
    return client.request(spec["method"], spec["path"], json=spec.get("json"), files=spec.get("files"))


# --------------------------------------------------------------------------- #
# AC3 — every action as every role (+ AC1 for the anonymous column)
# --------------------------------------------------------------------------- #
def test_every_action_as_every_role(clients):
    for spec in ACTIONS:
        for role in ROLES:
            resp = _call(clients[role], spec)
            if role in spec["allowed"]:
                assert resp.status_code not in (401, 403), \
                    f"{role} should be allowed {spec['name']} but got {resp.status_code}"
            else:
                assert resp.status_code == 403, \
                    f"{role} should be denied {spec['name']} but got {resp.status_code}"
        # AC1: no session -> 401 on every business endpoint.
        assert _call(clients["anon"], spec).status_code == 401, f"anon {spec['name']}"


def test_every_denial_is_audited_as_permission_denied(clients):
    """AC3: each out-of-role attempt is recorded as `permission_denied` (who/outcome)."""
    for spec in ACTIONS:
        for role in ROLES:
            if role not in spec["allowed"]:
                _call(clients[role], spec)

    expected = sum(len(set(ROLES) - spec["allowed"]) for spec in ACTIONS)
    auditor = clients["admin"].app.state.access_auditor
    denials = auditor.query(action=AuditAction.PERMISSION_DENIED)
    assert len(denials) == expected
    assert all(d.outcome == "denied" for d in denials)
    # Admin is never denied, so the denied actors are exactly the three non-admins,
    # and the attempted route is captured for the audit trail.
    assert {d.actor_id for d in denials} == {"operator1", "reviewer1", "auditor1"}
    assert any("/api/admin/users" in (d.after_value or "") for d in denials)
    assert auditor.verify_chain() is True


# --------------------------------------------------------------------------- #
# AC1 — health + login are the only unauthenticated-reachable routes
# --------------------------------------------------------------------------- #
def test_health_and_login_reachable_without_session(clients):
    anon = clients["anon"]
    assert anon.get("/api/health").status_code == 200
    # Login is reachable (bad creds -> 401 from verification, not the gate).
    assert anon.post("/api/auth/login", json={"username": "x", "password": "y"}).status_code == 401
    # A protected endpoint without a session is 401.
    assert anon.get("/api/auth/me").status_code == 401


# --------------------------------------------------------------------------- #
# AC2 — passwords are only ever Argon2id hashes
# --------------------------------------------------------------------------- #
def test_passwords_persisted_only_as_argon2id_hashes(app_env):
    store = app_env.state.user_store
    for username in USERNAMES.values():
        user = store.get_user_by_username(username)
        assert user.password_hash.startswith("$argon2id$")
        assert PW not in user.password_hash  # never the plaintext


# --------------------------------------------------------------------------- #
# AC4 — admin lifecycle: create / reset / deactivate; deactivation preserves history
# --------------------------------------------------------------------------- #
def test_admin_lifecycle_and_history_preserved(clients):
    admin = clients["admin"]

    created = admin.post("/api/admin/users", json={"username": "casey", "role": "reviewer"})
    assert created.status_code == 201
    body = created.json()
    user_id, temp = body["user_id"], body["temporary_password"]
    assert body["must_change_password"] is True  # forced first-login change

    fresh = TestClient(admin.app)
    try:
        assert fresh.post("/api/auth/login", json={"username": "casey", "password": temp}).status_code == 200

        # Reset issues a new one-time credential; the old one dies.
        new_temp = admin.post(f"/api/admin/users/{user_id}/reset").json()["temporary_password"]
        assert new_temp != temp
        assert fresh_login(admin.app, "casey", temp) == 401
        assert fresh_login(admin.app, "casey", new_temp) == 200

        # Deactivation preserves history (row remains, listed) and blocks sign-in.
        assert admin.post(f"/api/admin/users/{user_id}/deactivate").status_code == 200
        listed = {u["username"]: u for u in admin.get("/api/admin/users").json()}
        assert listed["casey"]["is_active"] is False  # not deleted — history preserved
        assert fresh_login(admin.app, "casey", new_temp) == 401
    finally:
        fresh.close()


def fresh_login(app, username: str, password: str) -> int:
    c = TestClient(app)
    try:
        return c.post("/api/auth/login", json={"username": username, "password": password}).status_code
    finally:
        c.close()


# --------------------------------------------------------------------------- #
# AC5 — corrections carry the SESSION actor, never a client-supplied identity
# --------------------------------------------------------------------------- #
def test_correction_records_session_actor_not_client_value(clients, tmp_path: Path):
    operator, reviewer = clients["operator"], clients["reviewer"]

    pdf = _valid_text_pdf(tmp_path / "poa.pdf", "Power of Attorney - attorney-in-fact")
    up = operator.post(
        "/api/ingest/upload",
        files={"file": ("poa.pdf", pdf.read_bytes(), "application/pdf")},
    )
    upload_id = up.json()["upload_id"]
    run = run_pipeline(operator, upload_id)
    page = run["pages"][0]
    page_id = f"{page['source_file_id']}#p{page['source_page_number']}"

    # The reviewer confirms, maliciously passing a bogus reviewer_id — it is ignored;
    # the recorded reviewer is the authenticated session user (AC5).
    resp = reviewer.post(
        f"/api/ingest/review/{upload_id}",
        json={"page_id": page_id, "action": "confirm", "reviewer_id": "attacker"},
    )
    assert resp.status_code == 200
    updated = next(p for p in resp.json()["pages"] if p["source_page_number"] == page["source_page_number"])
    assert updated["reviewer_id"] == "reviewer1"  # session identity, not "attacker"


# --------------------------------------------------------------------------- #
# AC6 — access events recorded (who / from where / outcome); chain verifies
# --------------------------------------------------------------------------- #
def test_access_events_recorded_with_source_and_outcome(clients):
    # A signed-in event already exists (fixture logins); add a failed attempt.
    assert clients["anon"].post(
        "/api/auth/login", json={"username": "operator1", "password": "wrong"}
    ).status_code == 401

    auditor = clients["admin"].app.state.access_auditor
    signed_in = auditor.query(action=AuditAction.SIGNED_IN)
    assert signed_in and all(e.outcome == "success" and e.source_ip and e.page_id is None for e in signed_in)
    failed = auditor.query(action=AuditAction.SIGN_IN_FAILED)
    assert failed and failed[-1].outcome == "denied"
    assert auditor.verify_chain() is True


def test_repeated_failures_lock_the_account(app_env):
    store = app_env.state.user_store
    store.create_user("lockme", "right-pass-123", "operator")
    anon = TestClient(app_env)
    try:
        for _ in range(5):  # default lockout_threshold
            assert anon.post(
                "/api/auth/login", json={"username": "lockme", "password": "nope"}
            ).status_code == 401
        # Locked: even the correct password is now refused, and it is audited.
        assert anon.post(
            "/api/auth/login", json={"username": "lockme", "password": "right-pass-123"}
        ).status_code == 401
        assert app_env.state.access_auditor.query(action=AuditAction.ACCOUNT_LOCKED)
        assert app_env.state.access_auditor.verify_chain() is True
    finally:
        anon.close()


# --------------------------------------------------------------------------- #
# AC7 — idle timeout expiry + immediate logout invalidation
# --------------------------------------------------------------------------- #
def test_logout_invalidates_session_immediately(clients):
    reviewer = clients["reviewer"]
    assert reviewer.get("/api/auth/me").status_code == 200
    assert reviewer.post("/api/auth/logout").status_code == 200
    assert reviewer.get("/api/auth/me").status_code == 401  # server-side row removed


def test_idle_timeout_expires_the_session(app_env):
    c = TestClient(app_env)
    try:
        assert c.post("/api/auth/login", json={"username": "operator1", "password": PW}).status_code == 200
        assert c.get("/api/auth/me").status_code == 200
        # Force the session past its idle expiry, then the next request is rejected.
        store = app_env.state.user_store
        past = (datetime.now(timezone.utc) - timedelta(minutes=1)).isoformat()
        # Force every open session past its expiry (SQLAlchemy store; portable UPDATE).
        from sqlalchemy import update

        from backend.auth.models_db import SessionRow

        with store._Session.begin() as s:
            s.execute(update(SessionRow).values(expires_at=past))
        assert c.get("/api/auth/me").status_code == 401
    finally:
        c.close()
