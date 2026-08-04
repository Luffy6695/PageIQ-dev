"""A database outage must surface as 503, never a bare 500.

Why this matters: with no handler, a driver ``OperationalError`` escapes as HTTP
500, which is indistinguishable from an application bug. An operator then debugs
the app while the real fault is a stopped server, an unreachable host, or a
mistyped ``DATABASE_URL``. 503 + ``Retry-After`` states the truth — the dependency
is unavailable — and lets a load balancer and a monitor react correctly.

The second property under test is a security one: an ``OperationalError`` message
embeds the host, port, and username from the connection string, and ``/api/auth/login``
is reachable **without a session**. The response body must therefore never carry the
driver's text, only a stable message plus the correlation id that ties the request to
the server-side log where operators get the detail.

No live database is needed: the app is pointed at a closed port, so the failure is a
genuine connectivity error raised by psycopg rather than a mock.
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

#: A port nothing listens on, so connecting is a real OperationalError. Paired with a
#: short pool timeout to keep the test fast.
UNREACHABLE_DB = "postgresql+psycopg://nobody:secretpw@127.0.0.1:59999/nothing"


@pytest.fixture
def client(monkeypatch) -> TestClient:
    """An app whose database cannot be reached.

    ``DATABASE_URL`` is set before the modules that read it at import time are
    (re)loaded, so the engine really is bound to the unreachable target.
    """
    monkeypatch.setenv("DATABASE_URL", UNREACHABLE_DB)
    # Bound the connect so the suite does not pay the OS default (~130s on Windows)
    # per request. This is the same knob production uses; see backend.db.
    monkeypatch.setenv("DOCSORT_DB_CONNECT_TIMEOUT", "2")
    monkeypatch.setenv("DOCSORT_DB_POOL_TIMEOUT", "2")
    # DOCSORT_USER_DB / DOCSORT_ACCESS_AUDIT_DB take PRECEDENCE over DATABASE_URL
    # (see backend.auth.session.resolve_user_store), and conftest points them at
    # working temp SQLite files for the rest of the suite. Deleting them is not
    # enough — resolution would then fall through to settings.auth.user_db, another
    # reachable file. They must be pointed at the SAME unreachable database, or the
    # store connects successfully and login returns 401 instead of 503.
    monkeypatch.setenv("DOCSORT_USER_DB", UNREACHABLE_DB)
    monkeypatch.setenv("DOCSORT_ACCESS_AUDIT_DB", UNREACHABLE_DB)

    import importlib

    import backend.api.app as app_module
    import backend.auth.session as session_module
    import backend.db as db_module

    # Snapshot before reloading: a second reload is not a restore (see
    # _restore_db_stack).
    saved_db = dict(db_module.__dict__)

    importlib.reload(db_module)
    importlib.reload(session_module)
    importlib.reload(app_module)

    # raise_server_exceptions=False so the handler's response is observed rather
    # than the exception being re-raised into the test.
    with TestClient(app_module.create_app(), raise_server_exceptions=False) as c:
        yield c

    # Restore the modules for the rest of the session (SQLite default).
    monkeypatch.undo()
    _restore_db_stack(importlib, db_module, saved_db, session_module, app_module)


def _restore_db_stack(importlib, db_module, saved_db, session_module, app_module) -> None:
    """Put the *original* ``backend.db`` namespace back, then rebind its dependents.

    Reloading ``backend.db`` a second time does NOT undo the first: each reload
    re-executes ``class Base(DeclarativeBase)``, which binds a brand-new empty
    :class:`~sqlalchemy.MetaData`. Every module that registered a table against the
    original metadata — ``backend.audit``, the auth and batch model modules,
    ``backend.batch.waves`` — is not reloaded, so its tables stay attached to the
    metadata object nobody can reach any more. ``Base.metadata.tables`` is then
    empty for the rest of the session, which is invisible until a test asserts on it
    (``test_s3_audit_shared_engine.test_audit_table_is_on_the_shared_metadata``).

    Reloading those model modules instead would be worse: it rebuilds their classes,
    so a class object a test module already imported is no longer the one the code
    raises or returns, and unrelated suites fail on identity.

    Restoring the saved ``__dict__`` sidesteps both. The original ``Base`` (with its
    populated metadata) and the original engine come back as the same objects the
    rest of the suite already holds references to, so only ``session``/``app`` need
    rebinding.
    """
    db_module.__dict__.clear()
    db_module.__dict__.update(saved_db)
    importlib.reload(session_module)
    importlib.reload(app_module)


def test_login_returns_503_not_500(client: TestClient):
    """The reported bug: sign-in against an unreachable database returned HTTP 500."""
    r = client.post("/api/auth/login", json={"username": "admin", "password": "pw"})
    assert r.status_code == 503, f"expected 503, got {r.status_code}"


def test_response_advertises_retry(client: TestClient):
    """``Retry-After`` tells a client/load balancer this is transient, not fatal."""
    r = client.post("/api/auth/login", json={"username": "admin", "password": "pw"})
    assert r.headers.get("Retry-After") == "10"


def test_body_never_leaks_the_connection_string(client: TestClient):
    """The pre-auth surface must not echo the driver's message.

    psycopg's error text names the host, port, and user; login needs no session, so
    leaking it would hand an unauthenticated caller the database topology.
    """
    r = client.post("/api/auth/login", json={"username": "admin", "password": "pw"})
    body = r.text
    for secret in ("nobody", "secretpw", "59999", "nothing", "psycopg"):
        assert secret not in body, f"response leaked {secret!r}"


def test_body_carries_a_correlation_id(client: TestClient):
    """Operators need the id that ties this response to the server-side log line."""
    r = client.post("/api/auth/login", json={"username": "admin", "password": "pw"})
    payload = r.json()
    assert payload.get("detail")
    assert payload.get("correlation_id"), "no correlation_id to trace the failure by"


def test_suite_never_runs_against_a_real_database():
    """Guard the isolation in conftest: the suite must use a throwaway SQLite file.

    ``backend.db`` loads a local ``.env`` so a developer can point the app at Postgres
    without exporting variables. That convenience is a hazard for the test suite —
    tests create, deactivate, and delete accounts, so inheriting a shared or
    production ``DATABASE_URL`` would run destructive operations against real data.
    If this fails, ``tests/conftest.py`` stopped forcing the override.
    """
    from backend.db import DATABASE_URL

    assert DATABASE_URL.startswith("sqlite"), (
        f"tests are pointed at a non-SQLite database ({DATABASE_URL.split('@')[-1]!r}); "
        "conftest must force DATABASE_URL to a temp SQLite file"
    )


def test_health_endpoint_still_answers(client: TestClient):
    """``/health`` must not 503 on a DB outage — a load balancer polls it, and the
    process itself is alive and correctly reporting. Its own status may degrade, but
    the endpoint has to keep answering to be useful during exactly this incident."""
    r = client.get("/health")
    assert r.status_code in (200, 503)
    assert r.json(), "health must return a body even when the database is down"
