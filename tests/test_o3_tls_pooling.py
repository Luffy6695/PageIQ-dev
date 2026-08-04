"""O-3 hardening: Postgres TLS + pool sizing, and the production CORS/cookie switch.

These lock in the two failure modes that are invisible at runtime:

* an ``sslmode`` that never reaches the driver (the connection silently runs in
  cleartext while looking configured), and
* a production deployment that keeps the localhost dev origins on a *credentialed*
  CORS allowlist.

No live PostgreSQL server is needed: the engine is built but never connected, and
the assertions read back the arguments the dialect would hand to psycopg.
"""
from __future__ import annotations

import pytest

from backend.api.app import _cors_origins, _is_production
from backend.db import _env_int, build_engine

PG_URL = "postgresql+psycopg://u:p@dbhost:5432/pageiq"

#: The DB/CORS environment variables these tests manipulate. Cleared before each
#: test so a developer's real exported settings can never change the outcome.
_MANAGED_ENV = (
    "DOCSORT_DB_SSLMODE",
    "DOCSORT_DB_SSLROOTCERT",
    "DOCSORT_DB_POOL_SIZE",
    "DOCSORT_DB_MAX_OVERFLOW",
    "DOCSORT_DB_POOL_TIMEOUT",
    "DOCSORT_DB_POOL_RECYCLE",
    "DOCSORT_ENV",
    "DOCSORT_CORS_ORIGINS",
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in _MANAGED_ENV:
        monkeypatch.delenv(name, raising=False)


def _connect_args(url: str) -> dict:
    """The kwargs the dialect would pass to psycopg for ``url`` (no connection made)."""
    engine = build_engine(url)
    try:
        return engine.dialect.create_connect_args(engine.url)[1]
    finally:
        engine.dispose()


# --------------------------------------------------------------------- TLS
def test_sslmode_env_reaches_the_driver(monkeypatch):
    """DOCSORT_DB_SSLMODE must arrive in the driver's connect args.

    Regression guard: passing sslmode via ``connect_args`` is silently DISCARDED by
    the psycopg-3 dialect, so it has to be folded into the URL query string instead.
    """
    monkeypatch.setenv("DOCSORT_DB_SSLMODE", "require")
    assert _connect_args(PG_URL).get("sslmode") == "require"


def test_url_sslmode_beats_the_environment(monkeypatch):
    """An explicit ?sslmode= in DATABASE_URL is authoritative — never overridden."""
    monkeypatch.setenv("DOCSORT_DB_SSLMODE", "require")
    args = _connect_args(f"{PG_URL}?sslmode=verify-full")
    assert args.get("sslmode") == "verify-full"


def test_sslrootcert_env_reaches_the_driver(monkeypatch):
    monkeypatch.setenv("DOCSORT_DB_SSLMODE", "verify-full")
    monkeypatch.setenv("DOCSORT_DB_SSLROOTCERT", "/etc/ssl/ca.pem")
    args = _connect_args(PG_URL)
    assert args.get("sslmode") == "verify-full"
    assert args.get("sslrootcert") == "/etc/ssl/ca.pem"


def test_no_tls_settings_leaves_the_url_untouched():
    assert "sslmode" not in _connect_args(PG_URL)


def test_tls_rewrite_preserves_credentials(monkeypatch):
    """Folding sslmode into the URL must not drop the user/password/host/port."""
    monkeypatch.setenv("DOCSORT_DB_SSLMODE", "require")
    args = _connect_args(PG_URL)
    assert (args["user"], args["password"]) == ("u", "p")
    assert (args["host"], args["port"], args["dbname"]) == ("dbhost", 5432, "pageiq")


# -------------------------------------------------------------------- pool
def test_postgres_pool_defaults_replace_the_implicit_5_plus_10():
    engine = build_engine(PG_URL)
    try:
        assert engine.pool.size() == 10
        assert engine.pool._max_overflow == 20
        assert engine.pool._recycle == 1800
    finally:
        engine.dispose()


def test_pool_size_is_env_tunable(monkeypatch):
    monkeypatch.setenv("DOCSORT_DB_POOL_SIZE", "25")
    engine = build_engine(PG_URL)
    try:
        assert engine.pool.size() == 25
    finally:
        engine.dispose()


def test_explicit_kwarg_overrides_the_env(monkeypatch):
    monkeypatch.setenv("DOCSORT_DB_POOL_SIZE", "25")
    engine = build_engine(PG_URL, pool_size=7)
    try:
        assert engine.pool.size() == 7
    finally:
        engine.dispose()


@pytest.mark.parametrize("raw", ["", "abc", "-5", "   "])
def test_malformed_pool_value_falls_back_instead_of_crashing(monkeypatch, raw):
    """A typo in a tuning variable must never take startup down."""
    monkeypatch.setenv("DOCSORT_DB_POOL_SIZE", raw)
    assert _env_int("DOCSORT_DB_POOL_SIZE", 10) == 10


def test_sqlite_gets_no_pool_sizing(tmp_path):
    """Pool sizing is Postgres-only; SQLite keeps its own wiring."""
    engine = build_engine(f"sqlite:///{(tmp_path / 'x.db').as_posix()}")
    try:
        assert engine.dialect.name == "sqlite"
        assert "sslmode" not in str(engine.url)
    finally:
        engine.dispose()


# -------------------------------------------------------------------- CORS
def test_dev_defaults_to_the_vite_origins():
    assert _cors_origins() == ["http://localhost:5173", "http://127.0.0.1:5173"]


def test_production_never_falls_back_to_localhost(monkeypatch):
    """The core O-3 fix: allow_credentials=True + a localhost origin in production
    would let a developer's local page call production with the session cookie."""
    monkeypatch.setenv("DOCSORT_ENV", "production")
    assert _is_production() is True
    assert _cors_origins() == []


def test_explicit_origins_are_parsed_and_trimmed(monkeypatch):
    monkeypatch.setenv("DOCSORT_ENV", "production")
    monkeypatch.setenv(
        "DOCSORT_CORS_ORIGINS", " https://a.example.com , https://b.example.com "
    )
    assert _cors_origins() == ["https://a.example.com", "https://b.example.com"]


def test_blank_entries_are_dropped(monkeypatch):
    monkeypatch.setenv("DOCSORT_CORS_ORIGINS", "https://a.example.com,,  ,")
    assert _cors_origins() == ["https://a.example.com"]
