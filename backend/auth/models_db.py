"""SQLAlchemy ORM models for the auth store (users / sessions / login_attempts).

These recreate the exact schema the hand-rolled ``sqlite3`` :class:`~backend.auth.store.UserStore`
used (``store.py`` ``_SCHEMA``), so the reimplemented store is a drop-in — same
columns, same constraints, same behaviour — on **either** engine (SQLite dev/test,
Postgres prod). Two deliberate portability choices:

* **Timestamps stay ISO-8601 strings** (``String`` columns), not ``DateTime``,
  because the public ``User`` / ``Session`` dataclasses expose them as ``str`` and
  callers parse them with ``datetime.fromisoformat`` — keeping them strings means
  zero behaviour change across the migration.
* **Case-insensitive username uniqueness** is enforced with a *functional* unique
  index on ``lower(username)`` instead of SQLite's ``COLLATE NOCASE`` (which
  Postgres has no equivalent for). ``lower()`` exists on both engines, so the same
  metadata produces a working constraint everywhere and the reimplemented store
  looks accounts up with ``lower(username) = lower(:username)``.
"""
from __future__ import annotations

from sqlalchemy import Boolean, ForeignKey, Index, Integer, String, func
from sqlalchemy.orm import Mapped, mapped_column

from backend.db import Base


class UserRow(Base):
    """An account row (``users`` table)."""

    __tablename__ = "users"

    user_id: Mapped[str] = mapped_column(String, primary_key=True)
    username: Mapped[str] = mapped_column(String, nullable=False)
    password_hash: Mapped[str] = mapped_column(String, nullable=False)
    role: Mapped[str] = mapped_column(String, nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    must_change_password: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False
    )
    created_at: Mapped[str] = mapped_column(String, nullable=False)
    deactivated_at: Mapped[str | None] = mapped_column(String, nullable=True)


# Case-insensitive UNIQUE on username (portable replacement for COLLATE NOCASE):
# a functional unique index on lower(username), valid on SQLite and Postgres alike.
Index("uq_users_username_ci", func.lower(UserRow.username), unique=True)


class SessionRow(Base):
    """A server-side session row (``sessions`` table)."""

    __tablename__ = "sessions"

    session_id: Mapped[str] = mapped_column(String, primary_key=True)
    user_id: Mapped[str] = mapped_column(
        String, ForeignKey("users.user_id"), nullable=False
    )
    created_at: Mapped[str] = mapped_column(String, nullable=False)
    last_seen_at: Mapped[str] = mapped_column(String, nullable=False)
    expires_at: Mapped[str] = mapped_column(String, nullable=False)

    __table_args__ = (Index("idx_sessions_user", "user_id"),)


class LoginAttemptRow(Base):
    """One sign-in attempt for lockout accounting (``login_attempts`` table)."""

    __tablename__ = "login_attempts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    username: Mapped[str] = mapped_column(String, nullable=False)
    ts: Mapped[str] = mapped_column(String, nullable=False)
    outcome: Mapped[str] = mapped_column(String, nullable=False)
    source_ip: Mapped[str | None] = mapped_column(String, nullable=True)

    # ``idx_login_attempts_user`` alone leaves the lockout count (the query on the
    # login hot path) scanning every attempt a username ever made. The composite
    # index covers its full WHERE — lower(username) + outcome + a ts range — so the
    # count stays flat as this append-only table grows. lower(username) matches how
    # UserStore.recent_failed_logins compares, so the index is actually usable.
    __table_args__ = (
        Index("idx_login_attempts_user", "username"),
        Index(
            "idx_login_attempts_lockout",
            func.lower(username),
            "outcome",
            "ts",
        ),
    )


#: The three auth tables, for ``Base.metadata.create_all(engine, tables=AUTH_TABLES)``
#: (the store auto-creates these on SQLite; Postgres gets them from Alembic).
AUTH_TABLES = (UserRow.__table__, SessionRow.__table__, LoginAttemptRow.__table__)
