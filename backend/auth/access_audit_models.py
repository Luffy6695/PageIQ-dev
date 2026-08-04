"""SQLAlchemy ORM model for the app-global access-audit log (O-3).

The access/account audit trail (Epic M / T7 — sign-in, lockout, permission denial,
account lifecycle) is **app-global**, exactly like accounts and sessions, so it
belongs in the engine ``DATABASE_URL`` selects rather than in a local SQLite file.
That is the O-3 gap this closes: with the file-backed writer, enabling Postgres
moved identity to the database while leaving the audit trail *for that identity* on
the app host's disk.

Deliberately NOT migrated: the **per-run** ``audit.db`` / ``corrections.db``
(:class:`backend.audit.AuditWriter`, :class:`backend.corrections.CorrectionsStore`).
Those are per-run output artifacts written next to ``page_records.jsonl``, listed in
a run's ``outputs``, downloaded through the API, and swept by the retention job —
file-scoped by design, not app-global state.

Column shape mirrors :class:`backend.audit.AuditRecord` field-for-field so the two
substrates stay interchangeable and the hash-chain helpers in :mod:`backend.audit`
(``_entry_hash`` / ``_hashed_fields``) apply unchanged — an access-audit row hashes
identically whether it was written to SQLite or Postgres. Timestamps stay ISO-8601
**strings**, following :mod:`backend.auth.models_db`.
"""
from __future__ import annotations

from sqlalchemy import Float, Index, Integer, String
from sqlalchemy.orm import Mapped, mapped_column

from backend.db import Base


class AccessAuditRow(Base):
    """One access/account audit entry (``access_audit_log``).

    ``page_id`` is nullable: access events are not page-scoped (M/T7). ``source_ip``
    and ``outcome`` carry the "from where" and success/denied/locked that AC6
    requires, and are bound into the hash chain only when non-NULL — see
    :func:`backend.audit._hashed_fields`.
    """

    __tablename__ = "access_audit_log"

    log_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    timestamp: Mapped[str] = mapped_column(String, nullable=False)
    action: Mapped[str] = mapped_column(String, nullable=False)
    page_id: Mapped[str | None] = mapped_column(String, nullable=True)
    actor_id: Mapped[str] = mapped_column(String, nullable=False)
    before_value: Mapped[str | None] = mapped_column(String, nullable=True)
    after_value: Mapped[str | None] = mapped_column(String, nullable=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    source_ip: Mapped[str | None] = mapped_column(String, nullable=True)
    outcome: Mapped[str | None] = mapped_column(String, nullable=True)
    prev_hash: Mapped[str] = mapped_column(String, nullable=False)
    entry_hash: Mapped[str] = mapped_column(String, nullable=False)

    # The query filters E-3 Task 3 exposes (actor, action, date range); page_id is
    # NULL on virtually every row here, so it is not worth its own index.
    __table_args__ = (
        Index("idx_access_audit_actor", "actor_id"),
        Index("idx_access_audit_action", "action"),
        Index("idx_access_audit_timestamp", "timestamp"),
    )

#: For ``Base.metadata.create_all(engine, tables=ACCESS_AUDIT_TABLES)`` — the store
#: auto-creates this on SQLite (zero-setup dev/test); Postgres gets it from Alembic.
ACCESS_AUDIT_TABLES = (AccessAuditRow.__table__,)
