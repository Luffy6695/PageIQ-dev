"""Epic M / T2 — server-side role enforcement (the permission matrix, §4).

Covers the T2 slice: the ``Role`` enum, ``require_role`` (Admin-always-permitted +
the listed roles), and that every business endpoint is gated behind a session
(AC1) and the correct role (AC3, the 403 mechanism). The exhaustive
"every action as every role" contract matrix and the ``permission_denied`` audit
entry are later tasks (T8 / T7) and are not attempted here.
"""
from __future__ import annotations

from backend.auth.roles import AUTHENTICATED, PERMISSION_MATRIX, Role

_UNKNOWN_UPLOAD = "0" * 32  # well-formed but non-existent upload id


# --------------------------------------------------------------------------- #
# Role model
# --------------------------------------------------------------------------- #
def test_role_values_and_matrix_cover_all_roles():
    assert {r.value for r in Role} == {"admin", "operator", "reviewer", "auditor"}
    assert set(PERMISSION_MATRIX) == set(Role)
    # AUTHENTICATED is "any role except the implicit admin".
    assert Role.ADMIN not in AUTHENTICATED
    assert set(AUTHENTICATED) == set(Role) - {Role.ADMIN}


# --------------------------------------------------------------------------- #
# AC1 — no session, no page (health + login exempt)
# --------------------------------------------------------------------------- #
def test_health_open_and_login_reachable_without_session(anon_client):
    assert anon_client.get("/api/health").status_code == 200
    # The login route itself is reachable without a session (bad creds -> 401 from
    # verification, not from the gate).
    assert anon_client.post(
        "/api/auth/login", json={"username": "nobody", "password": "x"}
    ).status_code == 401


def test_unauthenticated_business_endpoints_are_401(anon_client):
    assert anon_client.get("/api/review/queue").status_code == 401
    assert anon_client.get("/api/taxonomy/types").status_code == 401
    assert anon_client.post(
        "/api/pipeline/run", json={"input_dir": "a", "output_dir": "b"}
    ).status_code == 401
    assert anon_client.post(f"/api/ingest/pipeline/{_UNKNOWN_UPLOAD}").status_code == 401


# --------------------------------------------------------------------------- #
# AC3 — role enforcement (403 for the wrong role, allowed for the right one)
# --------------------------------------------------------------------------- #
def test_operator_may_run_but_not_read_the_queue(operator_client):
    # Allowed to run a batch: the gate passes (400 for a missing dir, never 403/401).
    run = operator_client.post(
        "/api/pipeline/run", json={"input_dir": "does-not-exist", "output_dir": "out"}
    )
    assert run.status_code not in (401, 403)
    # The review queue is Reviewer/Auditor only.
    assert operator_client.get("/api/review/queue").status_code == 403


def test_reviewer_may_work_queue_but_not_run_batches(reviewer_client):
    assert reviewer_client.get("/api/review/queue").status_code == 200
    assert reviewer_client.post(
        "/api/pipeline/run", json={"input_dir": "x", "output_dir": "y"}
    ).status_code == 403
    # Operator-only endpoints are denied (403 fires before the unknown-upload 404).
    assert reviewer_client.post(f"/api/ingest/confirm/{_UNKNOWN_UPLOAD}").status_code == 403


def test_auditor_is_read_only(auditor_client):
    assert auditor_client.get("/api/review/queue").status_code == 200
    assert auditor_client.get("/api/taxonomy/types").status_code == 200
    # Cannot run a pipeline or upload.
    assert auditor_client.post(f"/api/ingest/pipeline/{_UNKNOWN_UPLOAD}").status_code == 403


def test_admin_is_permitted_everywhere(admin_client):
    assert admin_client.get("/api/review/queue").status_code == 200
    assert admin_client.get("/api/taxonomy/types").status_code == 200
    # Admin passes an Operator-only gate: the unknown upload 404 proves the role
    # check let it through (it was not a 403).
    assert admin_client.post(f"/api/ingest/confirm/{_UNKNOWN_UPLOAD}").status_code == 404


def test_taxonomy_types_readable_by_any_authenticated_role(operator_client):
    assert operator_client.get("/api/taxonomy/types").status_code == 200
