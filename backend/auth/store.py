"""User & session store (Epic M, T1) — SQLAlchemy repository.

Accounts and sessions are app-global, so this is the first app-level store. It is
now backed by **SQLAlchemy** (the PostgreSQL-migration abstraction layer): the
*same code* runs on SQLite (dev + the air-gapped offline test) and PostgreSQL
(production, on-prem), chosen by ``DATABASE_URL`` — see :mod:`backend.db`.

**Same public contract as before.** Every method callers use
(:mod:`backend.auth.session`, ``routes.py``, ``scripts/seed_dev_users.py``) keeps
its signature and returns the same frozen :class:`User` / :class:`Session`
dataclasses, so nothing else in the app changed. Timestamps stay ISO-8601 strings.

**What changed conceptually.** The old store kept *one* ``sqlite3`` connection
guarded by a ``threading.Lock``. With SQLAlchemy we open a **short-lived session
per operation** and let the connection pool handle concurrency — the manual lock
is gone. This is the shift from "one file, one writer" to a real database.

Construction is backward-compatible: ``UserStore(path)`` builds a dedicated engine
for that SQLite file (test isolation); ``UserStore()`` (no path) uses the global
``DATABASE_URL`` engine — this is how production points accounts at Postgres. On
SQLite the three tables are auto-created for zero-setup dev/test; on Postgres the
schema is owned by Alembic (never hand-created here).

Scope (T1): ``users`` (accounts), ``sessions`` (server-side sessions), and
``login_attempts`` (lockout accounting). The ORM models live in
:mod:`backend.auth.models_db`.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from sqlalchemy import delete, func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

from backend.auth.models_db import AUTH_TABLES, LoginAttemptRow, SessionRow, UserRow
from backend.auth.passwords import hash_password
from backend.db import (
    Base,
    SessionLocal,
    build_engine,
    engine as _global_engine,
    is_sqlite_engine,
    resolve_store_url,
)

# The four account roles (story §4 permission matrix). Kept as a plain constant
# for T1 validation; a later task formalizes this into a `Role` enum + permission
# matrix in backend/auth/roles.py. Stored/compared case-insensitively.
VALID_ROLES = ("admin", "operator", "reviewer", "auditor")


class UserStoreError(Exception):
    """A user/account operation failed (e.g. duplicate username, unknown role)."""


@dataclass(frozen=True)
class User:
    """An account row read back from the store."""

    user_id: str
    username: str
    password_hash: str
    role: str
    is_active: bool
    must_change_password: bool
    created_at: str  # ISO-8601
    deactivated_at: str | None = None


@dataclass(frozen=True)
class Session:
    """A server-side session row (the cookie holds only ``session_id``)."""

    session_id: str
    user_id: str
    created_at: str  # ISO-8601
    last_seen_at: str  # ISO-8601
    expires_at: str  # ISO-8601 — last_seen_at + idle timeout


def _iso(value: datetime) -> str:
    return value.isoformat()


class UserStore:
    """App-global SQLAlchemy store of accounts + server-side sessions (T1).

    Each operation opens a short-lived session from the store's session factory;
    the connection pool handles concurrency. Safe for the single shared instance
    the API holds on ``app.state`` (and for a threaded server on either engine).
    """

    def __init__(self, path: str | None = None) -> None:
        """Build a store.

        * ``path`` given (a filesystem path or a DB URL) → a **dedicated** engine
          for that target (the backward-compatible, test-isolating construction).
        * ``path`` omitted → the process-wide ``DATABASE_URL`` engine (production
          Postgres, or the shared dev SQLite file).
        """
        if path is None:
            self.path = str(_global_engine.url)
            self._Session = SessionLocal
            self._engine = _global_engine
            self._owns_engine = False
        else:
            self.path = str(path)
            url = resolve_store_url(path)
            self._engine = build_engine(url)
            self._Session = sessionmaker(
                bind=self._engine, expire_on_commit=False, future=True
            )
            self._owns_engine = True
        # Zero-setup dev/test on SQLite: create the auth tables if absent. On
        # Postgres the schema is owned by Alembic, so never auto-create there.
        if is_sqlite_engine(self._engine):
            Base.metadata.create_all(self._engine, tables=list(AUTH_TABLES))

    # ------------------------------------------------------------------ users
    def create_user(
        self,
        username: str,
        password: str,
        role: str,
        *,
        must_change_password: bool = False,
        now: datetime | None = None,
    ) -> User:
        """Create an account, hashing ``password`` with Argon2id (AC2).

        The shared account-creation primitive (the admin lifecycle endpoints reuse
        it). Validates the role and rejects a duplicate username (case-insensitive)
        with a clear :class:`UserStoreError`. Never stores the plaintext password.
        """
        username = username.strip()
        if not username:
            raise UserStoreError("username must be a non-empty string")
        if role.casefold() not in VALID_ROLES:
            raise UserStoreError(
                f"unknown role {role!r}; valid roles: {', '.join(VALID_ROLES)}"
            )
        user_id = uuid.uuid4().hex
        row = UserRow(
            user_id=user_id,
            username=username,
            password_hash=hash_password(password),
            role=role.casefold(),
            is_active=True,
            must_change_password=bool(must_change_password),
            created_at=_iso(now or datetime.now(timezone.utc)),
            deactivated_at=None,
        )
        try:
            with self._Session.begin() as s:
                s.add(row)
        except IntegrityError as exc:
            raise UserStoreError(f"username {username!r} already exists") from exc
        return self.get_user_by_id(user_id)

    def get_user_by_username(self, username: str) -> User | None:
        """The account with this username (case-insensitive), or ``None``."""
        target = username.strip().lower()
        with self._Session() as s:
            row = s.scalar(
                select(UserRow).where(func.lower(UserRow.username) == target)
            )
            return _to_user(row) if row is not None else None

    def get_user_by_id(self, user_id: str) -> User | None:
        """The account with this id, or ``None``."""
        with self._Session() as s:
            row = s.get(UserRow, user_id)
            return _to_user(row) if row is not None else None

    def count_users(self) -> int:
        """Number of accounts (used to decide whether to bootstrap the first admin)."""
        with self._Session() as s:
            return int(s.scalar(select(func.count()).select_from(UserRow)))

    def list_users(self) -> list[User]:
        """Every account, ordered by username (deterministic for the admin screen)."""
        with self._Session() as s:
            rows = s.scalars(
                select(UserRow).order_by(func.lower(UserRow.username).asc())
            ).all()
            return [_to_user(r) for r in rows]

    def deactivate_user(self, user_id: str, *, now: datetime | None = None) -> User:
        """Deactivate an account (T4): ``is_active=0`` + ``deactivated_at`` stamped.

        A **deactivation, never a deletion** — the row and its history stay intact
        and attributable. Also drops the account's open sessions so access is
        revoked immediately. Raises :class:`UserStoreError` if ``user_id`` is
        unknown; re-running on an already-inactive account is a harmless no-op that
        keeps the original ``deactivated_at``.
        """
        stamp = _iso(now or datetime.now(timezone.utc))
        with self._Session.begin() as s:
            row = s.get(UserRow, user_id)
            if row is None:
                raise UserStoreError(f"unknown user_id {user_id!r}")
            row.is_active = False
            if row.deactivated_at is None:  # COALESCE: keep the first stamp
                row.deactivated_at = stamp
            s.execute(delete(SessionRow).where(SessionRow.user_id == user_id))
        return self.get_user_by_id(user_id)

    def set_password(
        self, user_id: str, password_hash: str, *, must_change_password: bool
    ) -> User:
        """Replace an account's password hash and set the must-change flag (T4).

        The shared primitive behind admin *reset* (``must_change_password=True``)
        and the self-service *change* (``must_change_password=False``). Session
        invalidation is the caller's decision, so this only updates the account row.
        Raises :class:`UserStoreError` if ``user_id`` is unknown.
        """
        with self._Session.begin() as s:
            row = s.get(UserRow, user_id)
            if row is None:
                raise UserStoreError(f"unknown user_id {user_id!r}")
            row.password_hash = password_hash
            row.must_change_password = bool(must_change_password)
        return self.get_user_by_id(user_id)

    # --------------------------------------------------------------- sessions
    def create_session(
        self, user_id: str, idle_timeout_minutes: int, *, now: datetime | None = None
    ) -> Session:
        """Open a new server-side session for ``user_id`` (login).

        ``expires_at`` is set ``idle_timeout_minutes`` ahead of now; each
        authenticated request slides it forward via :meth:`touch_session` (AC7).
        """
        moment = now or datetime.now(timezone.utc)
        expires = moment + timedelta(minutes=idle_timeout_minutes)
        row = {
            "session_id": uuid.uuid4().hex,
            "user_id": user_id,
            "created_at": _iso(moment),
            "last_seen_at": _iso(moment),
            "expires_at": _iso(expires),
        }
        with self._Session.begin() as s:
            s.add(SessionRow(**row))
        return Session(**row)

    def get_session(self, session_id: str) -> Session | None:
        """The session row for ``session_id``, or ``None`` if it does not exist."""
        with self._Session() as s:
            row = s.get(SessionRow, session_id)
            return _to_session(row) if row is not None else None

    def touch_session(
        self, session_id: str, idle_timeout_minutes: int, *, now: datetime | None = None
    ) -> None:
        """Refresh activity on a session: slide ``last_seen_at``/``expires_at`` (AC7)."""
        moment = now or datetime.now(timezone.utc)
        expires = moment + timedelta(minutes=idle_timeout_minutes)
        with self._Session.begin() as s:
            s.execute(
                update(SessionRow)
                .where(SessionRow.session_id == session_id)
                .values(last_seen_at=_iso(moment), expires_at=_iso(expires))
            )

    def delete_session(self, session_id: str) -> bool:
        """Invalidate a session immediately (logout / expiry cleanup, AC7).

        Returns ``True`` if a row was removed. Idempotent — deleting an absent
        session is a harmless no-op.
        """
        with self._Session.begin() as s:
            result = s.execute(
                delete(SessionRow).where(SessionRow.session_id == session_id)
            )
            return result.rowcount > 0

    def delete_sessions_for_user(self, user_id: str) -> int:
        """Invalidate every open session for an account; return the count removed."""
        with self._Session.begin() as s:
            result = s.execute(delete(SessionRow).where(SessionRow.user_id == user_id))
            return result.rowcount

    def delete_expired_sessions(self, *, now: datetime | None = None) -> int:
        """Remove sessions whose idle timeout has passed; return the count deleted.

        Expired sessions are already *rejected* at request time
        (:func:`backend.auth.session._is_expired`), so this changes no access
        decision — it reclaims the rows. Without it the table only ever grows: every
        sign-in adds a row and nothing removes the dead ones, so a long-lived
        deployment accumulates them indefinitely and the ``idx_sessions_user`` lookup
        pays for dead weight forever.

        Comparing ISO-8601 **strings** is deliberate and correct here: the format is
        fixed-width and zero-padded, so lexicographic order is chronological order.
        That keeps the query portable across both engines (the same reason the
        timestamp columns are strings — see :mod:`backend.auth.models_db`) instead of
        needing a Postgres-only cast.
        """
        cutoff = _iso(now or datetime.now(timezone.utc))
        with self._Session.begin() as s:
            result = s.execute(delete(SessionRow).where(SessionRow.expires_at < cutoff))
            return result.rowcount

    # ------------------------------------------------------------ lockout (T7)
    def record_login_attempt(
        self,
        username: str,
        outcome: str,
        *,
        source_ip: str | None = None,
        now: datetime | None = None,
    ) -> None:
        """Record one sign-in attempt for lockout accounting (M/T7, AC6).

        ``outcome`` is ``success`` / ``failed`` / ``locked``; only ``failed`` counts
        toward a lockout (see :meth:`recent_failed_logins`).
        """
        with self._Session.begin() as s:
            s.add(
                LoginAttemptRow(
                    username=username,
                    ts=_iso(now or datetime.now(timezone.utc)),
                    outcome=outcome,
                    source_ip=source_ip,
                )
            )

    def recent_failed_logins(
        self, username: str, *, window_minutes: int, now: datetime | None = None
    ) -> int:
        """Count this account's failed sign-ins within the last ``window_minutes``.

        The login flow locks an account when this reaches the configured threshold
        (AC6). Case-insensitive on username, matching account lookup.
        """
        moment = now or datetime.now(timezone.utc)
        since = _iso(moment - timedelta(minutes=window_minutes))
        with self._Session() as s:
            count = s.scalar(
                select(func.count())
                .select_from(LoginAttemptRow)
                .where(
                    func.lower(LoginAttemptRow.username) == username.lower(),
                    LoginAttemptRow.outcome == "failed",
                    LoginAttemptRow.ts >= since,
                )
            )
            return int(count)

    def close(self) -> None:
        """Release resources. Disposes the engine only when this store owns it
        (a per-path store); the shared global engine is left for the process."""
        if self._owns_engine and self._engine is not None:
            self._engine.dispose()


def _to_user(row: UserRow) -> User:
    return User(
        user_id=row.user_id,
        username=row.username,
        password_hash=row.password_hash,
        role=row.role,
        is_active=bool(row.is_active),
        must_change_password=bool(row.must_change_password),
        created_at=row.created_at,
        deactivated_at=row.deactivated_at,
    )


def _to_session(row: SessionRow) -> Session:
    return Session(
        session_id=row.session_id,
        user_id=row.user_id,
        created_at=row.created_at,
        last_seen_at=row.last_seen_at,
        expires_at=row.expires_at,
    )


def ensure_bootstrap_admin(
    store: UserStore, username: str | None, password: str | None
) -> User | None:
    """Seed the first admin account when the store is empty (T1 scaffolding).

    Creates the account only when the store has **no** users AND both values are
    provided; otherwise it is a no-op (returns ``None``) — never a hardcoded
    default credential. The bootstrapped admin can sign in immediately
    (``must_change_password=False``).
    """
    if not username or not password:
        return None
    if store.count_users() > 0:
        return None
    return store.create_user(username, password, "admin", must_change_password=False)
