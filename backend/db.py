"""Database engine + session factory — the one place the engine is chosen.

PageIQ runs on **one codebase, two engines**, selected at deploy time by the
``DATABASE_URL`` environment variable:

* **SQLite** (the default) — a plain file, no socket. This is what dev uses and,
  critically, what the air-gapped offline test (``tests/test_g2_offline.py``, run
  under ``docker run --network=none``) uses: PostgreSQL needs a socket, so it can
  never be the test/dev engine.
* **PostgreSQL** (production, on-prem) — set ``DATABASE_URL`` to a
  ``postgresql+psycopg://…`` URL and the *same code* runs against Postgres.

Because the engine is chosen here and nowhere else, application code must never
contain Postgres-only (or SQLite-only) SQL — that would break one engine or the
other. Engine-specific behaviour is confined to this module (the SQLite pragmas
below) and to Alembic migrations.

**Sync, not async.** PageIQ's endpoints and pipeline are synchronous and the
stores this replaces used a reused blocking connection, so we use synchronous
SQLAlchemy (``create_engine`` + ``Session``) — a direct match for the code being
replaced.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine, make_url
from sqlalchemy.orm import DeclarativeBase, sessionmaker
from sqlalchemy.pool import StaticPool

logger = logging.getLogger(__name__)


def _load_dotenv() -> None:
    """Load ``.env`` from the repo root into the environment, if present.

    A convenience for local development: it puts ``DATABASE_URL`` (and the other
    ``DOCSORT_*`` settings) in one editable file instead of requiring the operator to
    export variables in every new shell.

    Two deliberate properties:

    * **The real environment always wins** (``override=False``). An exported variable
      or a systemd/container ``Environment=`` entry is the deployment's explicit
      choice and must never be silently replaced by a stale file left in the
      checkout. This also keeps the test suite hermetic — ``monkeypatch.setenv``
      still decides.
    * **Entirely optional.** No ``.env`` and no ``python-dotenv`` installed are both
      normal (production sets real environment variables), so neither is an error.

    ``.env`` is git-ignored: it holds the database password and must never be
    committed. ``.env.example`` is the committed, value-free template.
    """
    env_path = Path(__file__).resolve().parent.parent / ".env"
    if not env_path.is_file():
        return
    try:
        from dotenv import load_dotenv
    except ImportError:
        logger.debug(
            "%s exists but python-dotenv is not installed; ignoring it. "
            "Install python-dotenv or set the variables in the environment.",
            env_path,
        )
        return
    load_dotenv(env_path, override=False)


# Must run BEFORE DATABASE_URL is read below, or the file would have no effect.
_load_dotenv()

#: Whether ``DATABASE_URL`` was explicitly provided by the environment. Callers
#: use this to decide "prod Postgres was configured" vs "we fell back to the dev
#: SQLite default" (see :func:`backend.auth.session.get_user_store`).
DATABASE_URL_FROM_ENV: bool = "DATABASE_URL" in os.environ

#: The active database URL. Defaults to a SQLite FILE so dev + the air-gapped
#: offline test (no socket) work with zero setup. Production sets ``DATABASE_URL``
#: to a Postgres URL, e.g. ``postgresql+psycopg://pageiq:pw@host:5432/pageiq``.
DATABASE_URL: str = os.environ.get("DATABASE_URL", "sqlite:///var/pageiq.db")


#: TLS + pool tuning, read from the environment so a deployment can harden the
#: database connection without a code change (mirrors the DATABASE_URL convention).
SSLMODE_ENV = "DOCSORT_DB_SSLMODE"
SSLROOTCERT_ENV = "DOCSORT_DB_SSLROOTCERT"

#: Postgres pool defaults. SQLAlchemy's implicit 5 + 10 is too small for a threaded
#: server plus N batch workers sharing one process; ``pool_recycle`` reconnects
#: before an idle firewall/pgbouncer silently drops a long-lived connection.
_POOL_DEFAULTS = {
    "pool_size": ("DOCSORT_DB_POOL_SIZE", 10),
    "max_overflow": ("DOCSORT_DB_MAX_OVERFLOW", 20),
    "pool_timeout": ("DOCSORT_DB_POOL_TIMEOUT", 30),
    "pool_recycle": ("DOCSORT_DB_POOL_RECYCLE", 1800),
}

#: Seconds psycopg waits for the TCP connect + handshake before giving up.
#: Without this, connecting to a host that is powered off or firewall-dropped hangs
#: on the OS default (~130s on Windows), holding a worker thread the whole time — one
#: unreachable database can exhaust the thread pool and stall requests that never
#: touch it. A bounded wait turns that into a prompt 503.
CONNECT_TIMEOUT_ENV = "DOCSORT_DB_CONNECT_TIMEOUT"
_CONNECT_TIMEOUT_DEFAULT = 10


def _is_sqlite(url: str) -> bool:
    return make_url(url).get_backend_name() == "sqlite"


def _is_memory_sqlite(url: str) -> bool:
    if not _is_sqlite(url):
        return False
    database = make_url(url).database
    return not database or database == ":memory:"


def _env_int(name: str, default: int) -> int:
    """A positive int from the environment, or ``default``.

    Tuning variables must never take startup down: a blank, non-numeric, or
    non-positive value is logged and ignored rather than raised. A typo in a pool
    size should degrade to the default, not crash the process on boot.
    """
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError:
        logger.warning("%s=%r is not an integer; using %d.", name, raw, default)
        return default
    if value <= 0:
        logger.warning("%s=%r must be positive; using %d.", name, raw, default)
        return default
    return value


def _apply_tls(url: str) -> str:
    """Fold the TLS environment settings into a Postgres URL's query string.

    **Why the query string and not ``connect_args``:** the psycopg-3 dialect builds
    its own connect kwargs and silently DISCARDS an ``sslmode`` passed via
    ``connect_args``, so a connection that looks configured for TLS would quietly
    run in cleartext. Putting it in the URL is the form psycopg actually reads.

    An ``sslmode`` already present in ``DATABASE_URL`` is authoritative and never
    overridden — the deployment's explicit choice wins over the ambient default.

    Also applies ``connect_timeout`` — same mechanism, same reason (psycopg reads it
    from the URL), bounding how long a dead host can hold a worker thread.
    """
    parsed = make_url(url)
    query = dict(parsed.query)

    sslmode = os.environ.get(SSLMODE_ENV, "").strip()
    sslrootcert = os.environ.get(SSLROOTCERT_ENV, "").strip()
    if sslmode and "sslmode" not in query:
        query["sslmode"] = sslmode
    if sslrootcert and "sslrootcert" not in query:
        query["sslrootcert"] = sslrootcert

    # Always bounded, unlike TLS which is opt-in: an unbounded connect is never the
    # right behaviour for a server handling requests. An explicit value in the URL
    # still wins.
    if "connect_timeout" not in query:
        query["connect_timeout"] = str(
            _env_int(CONNECT_TIMEOUT_ENV, _CONNECT_TIMEOUT_DEFAULT)
        )

    if query == dict(parsed.query):
        return url
    # set() returns a new URL, preserving user/password/host/port/database.
    return parsed.set(query=query).render_as_string(hide_password=False)


def build_engine(url: str, **kwargs) -> Engine:
    """Create an :class:`~sqlalchemy.engine.Engine` for ``url`` with the right
    per-engine wiring, applied in exactly one place.

    * ``pool_pre_ping`` avoids "server closed the connection" after idle periods
      (harmless on SQLite, essential on a long-lived Postgres pool).
    * **SQLite** connections get ``check_same_thread=False`` (the app is threaded),
      foreign keys turned **on** per-connection (Postgres has them always), and —
      for file databases — WAL journalling + a busy timeout so a threaded server's
      readers run concurrently with a writer instead of failing "database is
      locked". An in-memory SQLite database is pinned to a single shared connection
      (:class:`~sqlalchemy.pool.StaticPool`) so every session sees the same data.

    * **PostgreSQL** connections get TLS settings folded into the URL (see
      :func:`_apply_tls` — ``connect_args`` does not work for ``sslmode`` on
      psycopg 3) and an explicitly sized pool instead of SQLAlchemy's implicit
      5 + 10, which is too small for a threaded server plus batch workers.

    Extra ``kwargs`` (e.g. ``pool_size``) pass straight through to
    :func:`~sqlalchemy.create_engine` and override the environment defaults.
    """
    is_sqlite = _is_sqlite(url)
    is_memory = _is_memory_sqlite(url)

    engine_kwargs: dict = {"pool_pre_ping": True, "future": True}
    connect_args: dict = {}

    if not is_sqlite:
        url = _apply_tls(url)
        for kwarg, (env_name, default) in _POOL_DEFAULTS.items():
            engine_kwargs[kwarg] = _env_int(env_name, default)

    if is_sqlite:
        connect_args["check_same_thread"] = False
        if is_memory:
            # A single shared connection so an in-memory DB persists across the
            # short-lived sessions each store opens (unit tests, DATABASE_URL=sqlite://).
            engine_kwargs["poolclass"] = StaticPool
        else:
            # Ensure the parent directory of a file DB exists (e.g. var/).
            database = make_url(url).database
            if database:
                Path(database).parent.mkdir(parents=True, exist_ok=True)

    engine_kwargs.update(kwargs)
    engine = create_engine(url, connect_args=connect_args, **engine_kwargs)

    if is_sqlite:

        @event.listens_for(engine, "connect")
        def _sqlite_on_connect(dbapi_conn, _record):  # pragma: no cover - trivial pragmas
            cursor = dbapi_conn.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            if not is_memory:
                cursor.execute("PRAGMA journal_mode=WAL")
                cursor.execute("PRAGMA busy_timeout=5000")
            cursor.close()

    return engine


def resolve_store_url(target: str | os.PathLike) -> str:
    """Map a store target (path, ``":memory:"``, or a full URL) to a SQLAlchemy URL.

    Backward-compatible with the stores that were constructed with a filesystem
    path (``UserStore("var/users.db")``): a bare path becomes an **absolute**
    SQLite URL (absolute so it never depends on the process CWD). A value that
    already looks like a URL (contains ``"://"``) passes through unchanged, so a
    deployment can point a store straight at Postgres. ``":memory:"`` maps to a
    shared in-memory SQLite database.
    """
    text = str(target)
    if "://" in text:
        return text
    if text == ":memory:":
        return "sqlite://"
    return f"sqlite:///{Path(text).resolve().as_posix()}"


# The process-wide engine + session factory bound to ``DATABASE_URL``. Creating
# the engine opens no connection, so importing this module has no side effects
# and touches no database until something actually runs a query.
engine: Engine = build_engine(DATABASE_URL)

#: Session factory. ``expire_on_commit=False`` keeps attributes readable after the
#: transaction commits (the stores return detached dataclasses built from rows).
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False, future=True)


class Base(DeclarativeBase):
    """Declarative base every ORM model inherits from; holds the table metadata
    Alembic autogenerates migrations against (``target_metadata = Base.metadata``)."""


def is_sqlite_engine(bind: Engine | None = None) -> bool:
    """True when ``bind`` (default: the global engine) is a SQLite engine.

    Stores use this to auto-create their tables on SQLite (dev/test convenience)
    while leaving the Postgres schema to Alembic — never hand-creating tables on
    the production engine.
    """
    return (bind or engine).dialect.name == "sqlite"
