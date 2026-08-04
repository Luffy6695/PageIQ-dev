"""SQLAlchemy-backed access-audit store (O-3) — the app-global M/T7 audit trail.

Drop-in replacement for :class:`backend.audit.AuditWriter` *for the access-audit log
only*: same public surface (:meth:`append`, :meth:`query`, :meth:`all_entries`,
:meth:`verify_chain`, :meth:`export_csv`, :meth:`close`), same
:class:`~backend.audit.AuditRecord` return type, and the **same hash chain** — the
digest helpers are imported from :mod:`backend.audit` rather than reimplemented, so a
row hashes identically on either engine and a log migrated from SQLite to Postgres
still verifies.

Why this store exists: the access-audit log records who signed in, from where, and
what they were denied. That is app-global state about identity, so once
``DATABASE_URL`` points at Postgres it must live there too — otherwise enabling
Postgres silently splits identity (in the database) from its audit trail (on the app
host's disk). The per-run ``audit.db`` keeps using :class:`backend.audit.AuditWriter`;
see :mod:`backend.auth.access_audit_models` for why that separation is correct.

**Append-only.** :class:`backend.audit.AuditWriter` blocks UPDATE/DELETE with SQLite
``RAISE(ABORT)`` triggers, which have no portable Postgres equivalent. Here the
guarantee is enforced per engine by :func:`install_append_only_guard` (SQLite
triggers; PL/pgSQL trigger function on Postgres), so the log is immutable against
direct SQL on both — not merely through this class. Tamper evidence remains
independently checkable via :meth:`verify_chain`, which needs no database support at
all.
"""
from __future__ import annotations

import csv
import threading
from datetime import date, datetime
from pathlib import Path

from sqlalchemy import select, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import sessionmaker

from backend.audit import (
    _ALL_COLUMNS,
    GENESIS_HASH,
    AuditRecord,
    ChainIntegrityError,
    _entry_hash,
    _hashed_fields,
    _iso,
    _page_id,
)
from backend.auth.access_audit_models import ACCESS_AUDIT_TABLES, AccessAuditRow
from backend.db import (
    Base,
    SessionLocal,
    build_engine,
    engine as _global_engine,
    is_sqlite_engine,
    resolve_store_url,
)

#: Error text shared by both engines' guards, so callers (and tests) can match one
#: string regardless of which database raised it.
APPEND_ONLY_MESSAGE = "access_audit_log is append-only"

# SQLite: statement-level BEFORE triggers with RAISE(ABORT).
_SQLITE_GUARD = (
    f"""
    CREATE TRIGGER IF NOT EXISTS access_audit_log_no_update
    BEFORE UPDATE ON access_audit_log
    BEGIN
        SELECT RAISE(ABORT, '{APPEND_ONLY_MESSAGE}: UPDATE is forbidden');
    END;
    """,
    f"""
    CREATE TRIGGER IF NOT EXISTS access_audit_log_no_delete
    BEFORE DELETE ON access_audit_log
    BEGIN
        SELECT RAISE(ABORT, '{APPEND_ONLY_MESSAGE}: DELETE is forbidden');
    END;
    """,
)

# PostgreSQL: RAISE(ABORT) does not exist, so raise from a PL/pgSQL trigger function.
# CREATE OR REPLACE + DROP/CREATE TRIGGER keeps this idempotent (re-running an
# Alembic migration or reopening a store must not error).
_PG_GUARD = (
    f"""
    CREATE OR REPLACE FUNCTION access_audit_log_append_only()
    RETURNS TRIGGER AS $$
    BEGIN
        RAISE EXCEPTION '{APPEND_ONLY_MESSAGE}: % is forbidden', TG_OP;
    END;
    $$ LANGUAGE plpgsql
    """,
    "DROP TRIGGER IF EXISTS access_audit_log_no_update ON access_audit_log",
    """
    CREATE TRIGGER access_audit_log_no_update
    BEFORE UPDATE ON access_audit_log
    FOR EACH ROW EXECUTE FUNCTION access_audit_log_append_only()
    """,
    "DROP TRIGGER IF EXISTS access_audit_log_no_delete ON access_audit_log",
    """
    CREATE TRIGGER access_audit_log_no_delete
    BEFORE DELETE ON access_audit_log
    FOR EACH ROW EXECUTE FUNCTION access_audit_log_append_only()
    """,
)


def install_append_only_guard(bind: Engine) -> None:
    """Install the engine-appropriate UPDATE/DELETE guard on ``access_audit_log``.

    Idempotent on both engines, so it is safe to call on every store open and from
    the Alembic migration. Enforcing this in the database (not just in Python) is
    what makes the log immutable against direct SQL — the E-3 property the per-run
    audit log has, carried over to the app-global one.
    """
    statements = _SQLITE_GUARD if is_sqlite_engine(bind) else _PG_GUARD
    with bind.begin() as conn:
        for statement in statements:
            conn.execute(text(statement))


class AccessAuditStore:
    """App-global, hash-chained, append-only access-audit log on SQLAlchemy.

    Follows the construction convention of :class:`backend.auth.store.UserStore`:
    ``AccessAuditStore(path)`` builds a dedicated engine for that file/URL (test
    isolation), ``AccessAuditStore()`` uses the process-wide ``DATABASE_URL`` engine
    (production Postgres). Thread-safe: a lock serializes appends so the
    read-last-hash → compute → insert sequence stays atomic, matching
    :class:`backend.audit.AuditWriter`.
    """

    def __init__(
        self, path: str | Path | None = None, *, genesis_hash: str = GENESIS_HASH
    ) -> None:
        self.genesis_hash = genesis_hash
        self._lock = threading.Lock()
        if path is None:
            self.path = str(_global_engine.url)
            self._engine = _global_engine
            self._Session = SessionLocal
            self._owns_engine = False
        else:
            self.path = str(path)
            self._engine = build_engine(resolve_store_url(path))
            self._Session = sessionmaker(
                bind=self._engine, expire_on_commit=False, future=True
            )
            self._owns_engine = True
        # Zero-setup dev/test on SQLite; on Postgres the schema is owned by Alembic
        # (migration 0003), which installs the same guard.
        if is_sqlite_engine(self._engine):
            Base.metadata.create_all(self._engine, tables=list(ACCESS_AUDIT_TABLES))
        install_append_only_guard(self._engine)

    # ----------------------------------------------------------------- append
    def append(self, event) -> AuditRecord:  # noqa: A002 - mirrors AuditWriter.append
        """Append one event, chaining its hash to the previous entry (atomic).

        Signature and semantics match :meth:`backend.audit.AuditWriter.append`:
        ``page_id`` is NULL for a non-page-scoped event, and ``source_ip``/``outcome``
        are bound into the digest only when present.
        """
        page_id = (
            _page_id(event.source_file_id, event.source_page_number)
            if event.source_file_id is not None
            else None
        )
        row = {
            "timestamp": event.timestamp.isoformat()
            if isinstance(event.timestamp, (datetime, date))
            else str(event.timestamp),
            "action": event.action.value
            if hasattr(event.action, "value")
            else str(event.action),
            "page_id": page_id,
            "actor_id": event.actor,
            "before_value": event.from_value,
            "after_value": event.to_value,
            "confidence": event.confidence,
            "source_ip": event.source_ip,
            "outcome": event.outcome,
        }
        with self._lock, self._Session.begin() as session:
            prev_hash = self._last_hash(session)
            entry_hash = _entry_hash(prev_hash, _hashed_fields(row))
            orm_row = AccessAuditRow(
                **row, prev_hash=prev_hash, entry_hash=entry_hash
            )
            session.add(orm_row)
            session.flush()  # assign log_id before the transaction closes
            log_id = orm_row.log_id
        return AuditRecord(
            log_id=log_id, prev_hash=prev_hash, entry_hash=entry_hash, **row
        )

    def _last_hash(self, session) -> str:
        """The most recent ``entry_hash``, or the genesis hash when the log is empty."""
        value = session.scalar(
            select(AccessAuditRow.entry_hash)
            .order_by(AccessAuditRow.log_id.desc())
            .limit(1)
        )
        return value if value is not None else self.genesis_hash

    # ------------------------------------------------------------- integrity
    def verify_chain(self) -> bool:
        """Recompute every hash from the genesis; raise on the first broken link.

        Identical contract to :meth:`backend.audit.AuditWriter.verify_chain` — True
        when intact (an empty log trivially so), :class:`ChainIntegrityError` naming
        the offending ``log_id`` otherwise.
        """
        prev_hash = self.genesis_hash
        with self._Session() as session:
            rows = session.scalars(
                select(AccessAuditRow).order_by(AccessAuditRow.log_id.asc())
            ).all()
        for row in rows:
            fields = _row_mapping(row)
            if row.prev_hash != prev_hash:
                raise ChainIntegrityError(
                    row.log_id, "prev_hash does not match the previous entry_hash"
                )
            expected = _entry_hash(prev_hash, _hashed_fields(fields))
            if row.entry_hash != expected:
                raise ChainIntegrityError(
                    row.log_id, "entry_hash does not match recomputed hash"
                )
            prev_hash = row.entry_hash
        return True

    # ----------------------------------------------------------------- query
    def query(
        self,
        *,
        page_id: str | None = None,
        actor_id: str | None = None,
        action: str | None = None,
        start: datetime | date | str | None = None,
        end: datetime | date | str | None = None,
    ) -> list[AuditRecord]:
        """Matching entries ordered by ``log_id`` (E-3 Task 3 filters, AND-combined).

        ``start``/``end`` bound ``timestamp`` inclusively; ISO-8601 strings compare
        lexicographically in chronological order. ``action`` accepts an enum or its
        string value.
        """
        stmt = select(AccessAuditRow)
        if page_id is not None:
            stmt = stmt.where(AccessAuditRow.page_id == page_id)
        if actor_id is not None:
            stmt = stmt.where(AccessAuditRow.actor_id == actor_id)
        if action is not None:
            stmt = stmt.where(
                AccessAuditRow.action
                == (action.value if hasattr(action, "value") else str(action))
            )
        if start is not None:
            stmt = stmt.where(AccessAuditRow.timestamp >= _iso(start))
        if end is not None:
            stmt = stmt.where(AccessAuditRow.timestamp <= _iso(end))
        with self._Session() as session:
            rows = session.scalars(stmt.order_by(AccessAuditRow.log_id.asc())).all()
        return [_to_record(r) for r in rows]

    def all_entries(self) -> list[AuditRecord]:
        """Every entry in insertion order."""
        return self.query()

    # ---------------------------------------------------------------- export
    def export_csv(self, path: Path | str, **filters) -> int:
        """Write filtered entries to ``path`` as CSV; return the row count.

        Same columns and ordering as :meth:`backend.audit.AuditWriter.export_csv`.
        """
        records = self.query(**filters)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        columns = list(_ALL_COLUMNS)
        with path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=columns)
            writer.writeheader()
            for rec in records:
                writer.writerow({c: getattr(rec, c) for c in columns})
        return len(records)

    def close(self) -> None:
        """Release resources; disposes the engine only when this store owns it."""
        if self._owns_engine and self._engine is not None:
            self._engine.dispose()


def _row_mapping(row: AccessAuditRow) -> dict:
    """The hashed-field mapping for a row (what :func:`_hashed_fields` consumes)."""
    return {
        "timestamp": row.timestamp,
        "action": row.action,
        "page_id": row.page_id,
        "actor_id": row.actor_id,
        "before_value": row.before_value,
        "after_value": row.after_value,
        "confidence": row.confidence,
        "source_ip": row.source_ip,
        "outcome": row.outcome,
    }


def _to_record(row: AccessAuditRow) -> AuditRecord:
    return AuditRecord(
        log_id=row.log_id,
        timestamp=row.timestamp,
        action=row.action,
        page_id=row.page_id,
        actor_id=row.actor_id,
        before_value=row.before_value,
        after_value=row.after_value,
        confidence=row.confidence,
        prev_hash=row.prev_hash,
        entry_hash=row.entry_hash,
        source_ip=row.source_ip,
        outcome=row.outcome,
    )
