"""C9 / E-3 — Audit log (append-only, tamper-evident).

Immutable record of every classification and human action. Public-sector audit
requirement, not optional. See 04 §4.5 and 05_COMPONENTS.md (C9).

Two sinks live here:

* :class:`AuditLog` — the original append-only JSONL sink (D-2). Kept intact for
  backward compatibility: :mod:`backend.export`'s PII-export audit uses it.
* :class:`AuditWriter` — the E-3 hash-chained sink (``audit_log`` table): an
  append-only table guarded by UPDATE/DELETE triggers, with a SHA-256 hash chain
  (``entry_hash = SHA-256(prev_hash + JSON(entry_fields))``) for tamper evidence, a
  :meth:`AuditWriter.verify_chain` integrity check, query filters, and CSV export.

**Storage (S-3).** ``AuditWriter`` persists through SQLAlchemy, so the audit log
runs on the SAME engine as users/sessions/batch — chosen by ``DATABASE_URL`` in
:mod:`backend.db`. It was previously a raw ``sqlite3`` connection against a file
path, which had two consequences that got worse with scale:

1. Backup and restore spanned two engines (Postgres for everything else, loose
   SQLite files for the audit trail), so the restore drill had to cover both.
2. Appends were serialized by a **per-process** ``threading.Lock``. That protects
   N worker threads in one process, but not two worker processes or a second API
   instance — the natural next step at archive scale.

Both are fixed here. The write path is now safe across processes *without* relying
on an in-process mutex: ``PRIMARY KEY (scope, log_id)`` makes the chain position
unique at the database layer, so two processes that read the same predecessor
collide on INSERT and the loser retries against the winner's entry (see
:meth:`AuditWriter.append`). The thread lock is retained purely as a fast path —
correctness does not depend on it. ``tests/test_s3_audit_shared_engine.py``
proves this with two real OS processes.

**Scopes.** One table now holds what used to be many files, so every entry carries
a ``scope`` — the chain key. Hashes are chained *within* a scope and verified per
scope, so a run's trail is exactly as self-contained as its old ``audit.db`` was.
Callers never invent a scope string: :func:`scope_for_output_dir` derives it from
the run's output directory so every writer touching one run agrees, and no output
path (which routinely embeds a member name — D-2) is ever stored.

**The portable file lives on.** A run still gets an ``audit.db`` in its output
directory, written by :meth:`AuditWriter.export_to_file` — now a *derived*,
independently verifiable copy rather than the system of record. That keeps the
workbench download, the retention sweep, and operator hand-off working while
backup/restore is one drill against one engine.
"""
from __future__ import annotations

import csv
import hashlib
import json
import logging
import threading
import time
from dataclasses import asdict, dataclass
from datetime import date, datetime
from pathlib import Path

from sqlalchemy import (
    Column,
    Float,
    Index,
    Integer,
    String,
    Table,
    delete,
    func,
    insert,
    select,
    text,
)
from sqlalchemy.exc import IntegrityError, OperationalError

from backend.db import (
    Base,
    SessionLocal,
    build_engine,
    engine as _global_engine,
    is_sqlite_engine,
    resolve_store_url,
)
from backend.models import AuditEvent, page_id_of

logger = logging.getLogger(__name__)


def _json_default(value):
    """Serialize the non-JSON-native values an AuditEvent can carry (enums, dates)."""
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    # Enum members (e.g. AuditAction) — emit their plain string value.
    if hasattr(value, "value"):
        return value.value
    raise TypeError(f"cannot serialize {type(value).__name__} to audit JSON")


class AuditLog:
    """Append-only audit sink backed by a JSONL file."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def append(self, event: AuditEvent) -> None:
        """Append a single audit event as one JSON line. Never updates/deletes rows."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(asdict(event), default=_json_default, ensure_ascii=False)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(line)
            fh.write("\n")


# --------------------------------------------------------------------------- #
# E-3 — append-only, hash-chained audit log
# --------------------------------------------------------------------------- #
#: Genesis hash for the first entry's prev_hash (configurable constant, E-3).
GENESIS_HASH = "0" * 64

#: Scope for entries that belong to no particular run: the app-global access/account
#: log (Epic M) and any writer opened without an explicit scope. A legacy ``audit.db``
#: file, which predates scopes entirely, reads and imports as this scope.
DEFAULT_SCOPE = "default"

#: Scope for the app-global access & account-lifecycle log (Epic M / T7). Distinct
#: from DEFAULT_SCOPE so access events keep their own chain, exactly as they kept
#: their own file (story §0.5: "same audit substrate, not the same file").
ACCESS_SCOPE = "access"

#: Longest scope string accepted. A derived scope is a fixed-length digest, so this
#: only bounds hand-written ones (tests, ops tooling).
_SCOPE_MAX_LEN = 128


#: The audit schema's ``page_id`` is the project-wide content-addressed page
#: identity (:func:`backend.models.page_id_of`) — imported, not re-derived, so the
#: audit log and the O-2 checkpoint store can never disagree about what a page is.
_page_id = page_id_of


def scope_for_output_dir(out_dir: Path | str) -> str:
    """The audit scope for a run identified by its output directory.

    Every writer that touches one run derives its scope from the run's output
    directory, so the sequential pipeline, the corrections/reset refresh, the API's
    hand-off events, and a batch run all append to the SAME chain without threading
    a run-id parameter through call sites that never had one. Derivation is pure and
    stable, so two processes agree without coordinating.

    The digest — not the path — is stored: an on-prem archive path routinely embeds
    a member name or case number (D-2), and the audit table must not become a new
    place that leaks one. The human-navigable artifact remains the ``audit.db``
    exported into the run's own output directory.
    """
    resolved = str(Path(out_dir).resolve())
    digest = hashlib.sha256(resolved.encode("utf-8")).hexdigest()[:32]
    return f"dir:{digest}"


def _entry_hash(prev_hash: str, fields: dict) -> str:
    """SHA-256 over ``prev_hash + JSON(entry_fields)`` (E-3 chain integrity).

    Fields are serialized with ``sort_keys=True`` and no whitespace so the digest
    is canonical and reproducible by :meth:`AuditWriter.verify_chain`.
    """
    payload = prev_hash + json.dumps(fields, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class AuditRecord:
    """A row read back from the audit log (E-3 schema; M/T7 generalized).

    ``log_id`` is the entry's 1-based position **within its scope** — the same
    numbering a per-run ``audit.db`` file used to have, so it stays stable when a
    run's chain is exported to a file or imported from one.
    """

    log_id: int
    timestamp: str  # ISO-8601
    action: str
    page_id: str | None  # nullable (M/T7): access/account events are not page-scoped
    actor_id: str
    before_value: str | None
    after_value: str | None
    confidence: float | None
    prev_hash: str
    entry_hash: str
    # M/T7 (AC6) — "from where" + outcome. None/absent on classification rows.
    source_ip: str | None = None
    outcome: str | None = None


class ChainIntegrityError(Exception):
    """The audit hash chain is broken — an entry was altered, removed, or reordered."""

    def __init__(self, log_id: int, message: str) -> None:
        self.log_id = log_id
        super().__init__(f"audit chain broken at log_id={log_id}: {message}")


class AuditImportError(Exception):
    """An audit import was refused because the target is wrong for the source.

    Distinct from :class:`ChainIntegrityError` on purpose: "this file's chain is
    broken" and "this file is fine but you are importing it into the wrong place"
    need different responses from an operator, so they must not arrive as the same
    error with the same wording.
    """


class AuditAppendError(Exception):
    """An append could not be committed (contention exhausted its retries).

    Raised only after :data:`_MAX_APPEND_ATTEMPTS` losses of the chain-position
    race. It means the log is under heavier concurrent write pressure than the
    retry budget allows, not that anything was written incorrectly — nothing is
    ever partially appended, because the position is claimed by the INSERT itself.
    """


# Legacy hashed payload fields — ALWAYS included in the hash (even when None), so a
# classification row's digest is byte-for-byte what it was before M/T7.
_ENTRY_FIELDS = (
    "timestamp",
    "action",
    "page_id",
    "actor_id",
    "before_value",
    "after_value",
    "confidence",
)

# M/T7 — fields appended to the hash chain, but included ONLY when non-None. A
# classification row (source_ip/outcome NULL) therefore hashes exactly as before
# (existing rows stay verifiable); an access row includes them. See _hashed_fields.
_OPTIONAL_ENTRY_FIELDS = ("source_ip", "outcome")

# Every stored column, in order, for CSV export.
_ALL_COLUMNS = ("log_id", *_ENTRY_FIELDS, *_OPTIONAL_ENTRY_FIELDS, "prev_hash", "entry_hash")

# `scope` and `log_id` are deliberately NOT hashed. The chain binds an entry to its
# predecessor's hash, which already fixes its position; hashing the position too
# would mean a run's chain could not be exported to a file or imported from one
# without recomputing every digest — and a re-digested chain proves nothing.
_UNHASHED_COLUMNS = ("scope", "log_id")


def _hashed_fields(row) -> dict:
    """The canonical field dict fed to :func:`_entry_hash` for a row/mapping.

    The legacy fields are always present (matching the pre-M/T7 digest); the M/T7
    optional fields join the payload only when their value is not None — so rows
    written before T7 (and page-scoped rows) verify with the original formula while
    access rows bind their source_ip/outcome into the chain.
    """
    fields = {k: row[k] for k in _ENTRY_FIELDS}
    for k in _OPTIONAL_ENTRY_FIELDS:
        value = row[k]
        if value is not None:
            fields[k] = value
    return fields


# --------------------------------------------------------------------------- #
# Schema — one table, on the shared metadata so Alembic owns it (0004_audit_log)
# --------------------------------------------------------------------------- #
#: ``PRIMARY KEY (scope, log_id)`` is the load-bearing constraint, not just an
#: identity: it is what makes concurrent appends safe across PROCESSES. Two writers
#: that read the same predecessor both compute the same next log_id, so exactly one
#: INSERT can succeed and the other retries against the committed entry. An
#: in-process lock cannot provide that, which is the whole point of S-3.
AUDIT_LOG = Table(
    "audit_log",
    Base.metadata,
    Column("scope", String(_SCOPE_MAX_LEN), primary_key=True, nullable=False),
    # Explicitly NOT autoincrement: the value is the chain position, derived from
    # the scope's current head, so the application must choose it.
    Column("log_id", Integer, primary_key=True, autoincrement=False, nullable=False),
    Column("timestamp", String, nullable=False),
    Column("action", String, nullable=False),
    Column("page_id", String, nullable=True),
    Column("actor_id", String, nullable=False),
    Column("before_value", String, nullable=True),
    Column("after_value", String, nullable=True),
    Column("confidence", Float, nullable=True),
    Column("source_ip", String, nullable=True),
    Column("outcome", String, nullable=True),
    Column("prev_hash", String, nullable=False),
    Column("entry_hash", String, nullable=False),
    # The N-5 drill-down ("this page's trail") within a run's chain.
    Index("idx_audit_log_scope_page", "scope", "page_id"),
)

# Append-only enforcement at the DATABASE layer, so the log is immutable even
# against direct SQL, not just the Python API (E-3 Task 2). Both dialects are
# covered: an operator with a psql prompt is as blocked as one with sqlite3.
_SQLITE_TRIGGERS = (
    """
    CREATE TRIGGER IF NOT EXISTS audit_log_no_update
    BEFORE UPDATE ON audit_log
    BEGIN
        SELECT RAISE(ABORT, 'audit_log is append-only: UPDATE is forbidden');
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS audit_log_no_delete
    BEFORE DELETE ON audit_log
    BEGIN
        SELECT RAISE(ABORT, 'audit_log is append-only: DELETE is forbidden');
    END
    """,
)

#: Postgres equivalent of the SQLite triggers above. Kept here (not only in the
#: migration) so a Postgres database created by ``create_all`` in a test also gets
#: the immutability guarantee — the guarantee must never depend on which code path
#: created the table.
_POSTGRES_IMMUTABILITY = (
    """
    CREATE OR REPLACE FUNCTION audit_log_append_only() RETURNS trigger AS $$
    BEGIN
        RAISE EXCEPTION 'audit_log is append-only: % is forbidden', TG_OP;
    END;
    $$ LANGUAGE plpgsql
    """,
    """
    DROP TRIGGER IF EXISTS audit_log_no_update ON audit_log
    """,
    """
    CREATE TRIGGER audit_log_no_update BEFORE UPDATE ON audit_log
    FOR EACH ROW EXECUTE FUNCTION audit_log_append_only()
    """,
    """
    DROP TRIGGER IF EXISTS audit_log_no_delete ON audit_log
    """,
    """
    CREATE TRIGGER audit_log_no_delete BEFORE DELETE ON audit_log
    FOR EACH ROW EXECUTE FUNCTION audit_log_append_only()
    """,
)


def install_immutability(bind) -> None:
    """Install the append-only UPDATE/DELETE guards for ``bind``'s dialect.

    Idempotent on both engines, so it is safe to call on every writer construction
    and from the Alembic migration.
    """
    statements = (
        _SQLITE_TRIGGERS if bind.dialect.name == "sqlite" else _POSTGRES_IMMUTABILITY
    )
    with bind.begin() as conn:
        for stmt in statements:
            conn.execute(text(stmt))


def ensure_audit_schema(bind) -> None:
    """Create the audit table + immutability guards on a SQLite engine.

    SQLite gets zero-setup auto-creation (dev, tests, and the air-gapped offline
    container run); **Postgres schema is owned by Alembic and never created here** —
    the same split the auth and batch stores use. The immutability guards are
    installed on whichever engine we did create, so an auto-created database is
    never weaker than a migrated one.
    """
    if not is_sqlite_engine(bind):
        return
    Base.metadata.create_all(bind, tables=[AUDIT_LOG])
    install_immutability(bind)


# How many times an append retries after losing the chain-position race. Each loss
# means another writer committed the position we wanted, so a retry re-reads the new
# head and tries again one position later. Contention is bounded by the number of
# concurrent writers, so a small budget is ample; exceeding it is a signal worth
# raising (:class:`AuditAppendError`) rather than looping forever.
_MAX_APPEND_ATTEMPTS = 25

# Backoff between attempts. Kept tiny: the contended section is a single INSERT, so
# the winner has already committed by the time we retry.
_RETRY_BACKOFF_SECONDS = 0.005


class AuditWriter:
    """Append-only, hash-chained audit sink (E-3), on SQLite or Postgres (S-3).

    Three ways to open one:

    * ``AuditWriter()`` — the shared ``DATABASE_URL`` engine, :data:`DEFAULT_SCOPE`.
      This is production: audit rows live beside users/sessions/batch, so backup and
      restore is one drill against one engine.
    * ``AuditWriter(scope="dir:...")`` — the shared engine, one run's chain. Use
      :func:`scope_for_output_dir` to derive the scope; never hand-write one.
    * ``AuditWriter(path)`` — a standalone SQLite **file**. The portable form: what
      :meth:`export_to_file` writes, what :meth:`import_legacy_file` reads, and what
      an operator receives as a run's ``audit.db``. A file predating scopes opens
      transparently (see :meth:`_migrate_legacy`).

    Thread-safe, and safe across processes: see the module docstring and
    :meth:`append`.
    """

    def __init__(
        self,
        target: Path | str | None = None,
        *,
        scope: str = DEFAULT_SCOPE,
        genesis_hash: str = GENESIS_HASH,
        bind=None,
    ) -> None:
        if len(scope) > _SCOPE_MAX_LEN:  # pragma: no cover - defensive
            raise ValueError(f"audit scope too long ({len(scope)} > {_SCOPE_MAX_LEN})")
        self.scope = scope
        self.genesis_hash = genesis_hash
        # Retained as a fast path only: it keeps threads in ONE process from
        # burning retries on each other. Correctness comes from the (scope, log_id)
        # primary key, which is why a second process is equally safe.
        self._lock = threading.Lock()
        self._owns_engine = False

        if bind is not None:
            self._engine = bind
            self.path = None
        elif target is None:
            self._engine = _global_engine
            self.path = None
        else:
            text_target = str(target)
            self.path = None if "://" in text_target else Path(text_target)
            if self.path is not None and str(self.path) != ":memory:":
                self.path.parent.mkdir(parents=True, exist_ok=True)
            self._engine = build_engine(resolve_store_url(text_target))
            self._owns_engine = True

        ensure_audit_schema(self._engine)
        if self.path is not None:
            self._migrate_legacy()

    # -------------------------------------------------------------- legacy open
    def _migrate_legacy(self) -> None:
        """Make a pre-S-3 ``audit.db`` readable and appendable in place.

        A file written before this module moved to SQLAlchemy has no ``scope``
        column (it *was* the scope) and may predate the M/T7 ``source_ip``/
        ``outcome`` columns. All are added with ``ALTER TABLE ADD COLUMN``, never a
        table rebuild: the point of an append-only log is that nothing rewrites it,
        migrations included. Existing rows keep their stored digests and the chain
        still verifies, because ``scope``/``log_id`` are not hashed and a NULL
        optional field is omitted from the hash by :func:`_hashed_fields`.

        ``scope`` is added **with a DEFAULT** so SQLite backfills the existing rows
        as part of the DDL. That is deliberate rather than incidental: an
        ``UPDATE ... SET scope = 'default'`` would be refused by the append-only
        triggers, and the right response to that is to not issue an UPDATE — not to
        lift the guard that makes the log evidence.
        """
        with self._engine.begin() as conn:
            columns = {
                row[1]
                for row in conn.execute(text("PRAGMA table_info(audit_log)")).fetchall()
            }
            if not columns:  # pragma: no cover - create_all just made the table
                return
            for column in _OPTIONAL_ENTRY_FIELDS:
                if column not in columns:
                    conn.execute(text(f"ALTER TABLE audit_log ADD COLUMN {column} TEXT"))
            if "scope" not in columns:
                conn.execute(
                    text(
                        "ALTER TABLE audit_log ADD COLUMN scope TEXT "
                        f"NOT NULL DEFAULT '{DEFAULT_SCOPE}'"
                    )
                )

    # ----------------------------------------------------------------- append
    def append(self, event: AuditEvent) -> AuditRecord:
        """Append one event, chaining its hash to this scope's current head.

        The read-head → compute-hash → INSERT sequence runs in one transaction and
        is safe against **other processes**, not just other threads: the next chain
        position is claimed by ``PRIMARY KEY (scope, log_id)``, so a writer that
        raced and lost sees an :class:`~sqlalchemy.exc.IntegrityError`, re-reads the
        winner's entry, and chains onto it instead. Nothing is ever half-appended —
        the losing transaction rolls back entirely.

        ``page_id`` is NULL for a non-page-scoped event (M/T7): the access/account
        events pass ``source_file_id=None``. ``source_ip``/``outcome`` are stored and
        bound into the hash only when present (see :func:`_hashed_fields`).
        """
        row = self._row_for(event)
        for attempt in range(_MAX_APPEND_ATTEMPTS):
            try:
                with self._lock:
                    return self._append_once(row)
            except (IntegrityError, OperationalError):
                # IntegrityError: another writer committed this chain position.
                # OperationalError: SQLite's writer lock was still held past its
                # busy_timeout. Both mean "try again from the new head"; neither
                # leaves a partial entry behind.
                if attempt == _MAX_APPEND_ATTEMPTS - 1:
                    raise AuditAppendError(
                        f"audit append lost the chain-position race "
                        f"{_MAX_APPEND_ATTEMPTS} times for scope {self.scope!r}"
                    ) from None
                time.sleep(_RETRY_BACKOFF_SECONDS * (attempt + 1))
        raise AssertionError("unreachable")  # pragma: no cover

    def _append_once(self, row: dict) -> AuditRecord:
        """One attempt: open a transaction, chain onto the head, INSERT."""
        with SessionLocal(bind=self._engine) as session, session.begin():
            return append_in_session(
                session, row, scope=self.scope, genesis_hash=self.genesis_hash
            )

    def _row_for(self, event: AuditEvent) -> dict:
        """The stored column values for ``event`` (no chain fields yet)."""
        return event_to_row(event)

    # ------------------------------------------------------------- integrity
    def verify_chain(self) -> bool:
        """Recompute every hash in this scope from the genesis; raise on the first break.

        Returns True when the whole chain is intact (an empty log is trivially
        intact). Raises :class:`ChainIntegrityError` naming the offending ``log_id``
        when a stored ``prev_hash`` or ``entry_hash`` does not match the
        recomputation — i.e. an entry was altered, deleted, or reordered.
        """
        with SessionLocal(bind=self._engine) as session:
            return verify_chain_in_session(
                session, scope=self.scope, genesis_hash=self.genesis_hash
            )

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
        """Return matching entries in this scope (E-3 Task 3), ordered by log_id.

        Filters combine with AND. ``start``/``end`` bound ``timestamp`` inclusively
        (ISO-8601 string comparison — lexicographic order matches chronological for
        ISO timestamps). ``action`` accepts an enum or its string value.
        """
        stmt = select(AUDIT_LOG).where(AUDIT_LOG.c.scope == self.scope)
        if page_id is not None:
            stmt = stmt.where(AUDIT_LOG.c.page_id == page_id)
        if actor_id is not None:
            stmt = stmt.where(AUDIT_LOG.c.actor_id == actor_id)
        if action is not None:
            stmt = stmt.where(
                AUDIT_LOG.c.action
                == (action.value if hasattr(action, "value") else str(action))
            )
        if start is not None:
            stmt = stmt.where(AUDIT_LOG.c.timestamp >= _iso(start))
        if end is not None:
            stmt = stmt.where(AUDIT_LOG.c.timestamp <= _iso(end))
        stmt = stmt.order_by(AUDIT_LOG.c.log_id.asc())
        with SessionLocal(bind=self._engine) as session:
            return [_row_to_record(r) for r in session.execute(stmt).mappings()]

    def all_entries(self) -> list[AuditRecord]:
        """Every entry in this scope, in insertion order."""
        return self.query()

    def export_csv(self, path: Path | str, **filters) -> int:
        """Write filtered entries to ``path`` as CSV; return the row count (E-3)."""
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

    # ------------------------------------------------------- portable transfer
    def export_to_file(self, dest: Path | str) -> Path:
        """Write this scope's chain to a standalone SQLite ``audit.db`` at ``dest``.

        The hand-off artifact: a run's own audit file, openable with nothing but
        ``sqlite3``, that an auditor can verify independently of the application
        database. Rows are copied **verbatim** — ``prev_hash``/``entry_hash``/
        ``log_id`` are preserved, never recomputed — so the exported chain is the
        same chain, and :meth:`verify_chain` on the copy proves the original.

        The scope is rewritten to :data:`DEFAULT_SCOPE` in the export (a file holds
        exactly one chain, so its scope label carries no information) and the
        destination's existing rows for that scope are cleared, making a re-export
        after later appends idempotent rather than duplicative.
        """
        dest = Path(dest)
        records = self._raw_rows()
        # A fresh writer over the destination file, then a verbatim row copy. Going
        # through AuditWriter (not raw sqlite3) means the exported file gets the
        # same schema and the same append-only triggers as the source.
        sink = AuditWriter(dest, scope=DEFAULT_SCOPE, genesis_hash=self.genesis_hash)
        try:
            sink._replace_rows(records)
            # An export that cannot be verified is worse than no export: it looks
            # like evidence. Fail loudly instead of shipping it.
            sink.verify_chain()
        finally:
            sink.close()
        return dest

    def import_legacy_file(self, src: Path | str) -> int:
        """Import a standalone ``audit.db`` into this scope; return the row count.

        The one-shot migration for audit files written before S-3 (S-3 AC5). Rows
        are inserted **preserving ``prev_hash``/``entry_hash``/``log_id`` exactly**,
        because re-hashing an audit trail during a migration would destroy the only
        property that makes it evidence.

        Fails loudly, and before writing anything, when:

        * the source chain does not verify — importing a already-broken log would
          launder the break into the new store;
        * this scope already holds entries — a chain starts at the genesis hash, so
          grafting an imported one onto an existing head would silently produce two
          disjoint chains in one scope.
        """
        src = Path(src)
        if not src.is_file():
            raise FileNotFoundError(f"no audit file to import at {src}")
        source = AuditWriter(src, scope=DEFAULT_SCOPE, genesis_hash=self.genesis_hash)
        try:
            # Verify BEFORE touching the destination: a broken source must not be
            # half-imported, and the operator needs to hear "this file is broken"
            # rather than "the import failed somewhere".
            source.verify_chain()
            rows = source._raw_rows()
        finally:
            source.close()

        existing = self.count()
        if existing and rows:
            raise AuditImportError(
                f"scope {self.scope!r} already holds {existing} entr"
                f"{'y' if existing == 1 else 'ies'} — a chain starts at the genesis "
                "hash, so importing a second one into the same scope would leave two "
                "disjoint chains that no verification could reconcile. Import into a "
                "fresh scope instead."
            )
        self._replace_rows(rows)
        # The imported chain must verify in its new home too. It is the same chain
        # (hashes were preserved), so this is a cheap proof that the copy was faithful.
        self.verify_chain()
        logger.info("audit.import.completed", extra={"rows": len(rows)})
        return len(rows)

    def _raw_rows(self) -> list[dict]:
        """This scope's rows as plain dicts, ordered by chain position."""
        stmt = (
            select(AUDIT_LOG)
            .where(AUDIT_LOG.c.scope == self.scope)
            .order_by(AUDIT_LOG.c.log_id.asc())
        )
        with SessionLocal(bind=self._engine) as session:
            return [dict(r) for r in session.execute(stmt).mappings()]

    def _replace_rows(self, rows: list[dict]) -> None:
        """Overwrite this scope's rows with ``rows``, preserving their chain fields.

        The only writer allowed to bypass :meth:`append` — it exists for verbatim
        transfer (export/import), where recomputing hashes would defeat the purpose.
        The append-only triggers block the DELETE, so it is lifted for exactly the
        duration of this statement and reinstated immediately afterwards; a transfer
        target is a fresh or same-scope file, never the live production chain.
        """
        payload = [
            {**{k: v for k, v in row.items() if k not in _UNHASHED_COLUMNS},
             "scope": self.scope,
             "log_id": row["log_id"]}
            for row in rows
        ]
        with self._engine.begin() as conn:
            _drop_immutability(conn)
            try:
                conn.execute(delete(AUDIT_LOG).where(AUDIT_LOG.c.scope == self.scope))
                if payload:
                    conn.execute(insert(AUDIT_LOG), payload)
            finally:
                for stmt in (
                    _SQLITE_TRIGGERS
                    if conn.dialect.name == "sqlite"
                    else _POSTGRES_IMMUTABILITY
                ):
                    conn.execute(text(stmt))

    def count(self) -> int:
        """Number of entries in this scope."""
        with SessionLocal(bind=self._engine) as session:
            return int(
                session.scalar(
                    select(func.count())
                    .select_from(AUDIT_LOG)
                    .where(AUDIT_LOG.c.scope == self.scope)
                )
                or 0
            )

    def close(self) -> None:
        """Release the engine if this writer created it (a shared engine is left alone)."""
        if self._owns_engine:
            self._engine.dispose()


def _drop_immutability(conn) -> None:
    """Temporarily remove the append-only guards (verbatim transfer only)."""
    if conn.dialect.name == "sqlite":
        conn.execute(text("DROP TRIGGER IF EXISTS audit_log_no_update"))
        conn.execute(text("DROP TRIGGER IF EXISTS audit_log_no_delete"))
    else:
        conn.execute(text("DROP TRIGGER IF EXISTS audit_log_no_update ON audit_log"))
        conn.execute(text("DROP TRIGGER IF EXISTS audit_log_no_delete ON audit_log"))


# --------------------------------------------------------------------------- #
# Session-level primitives — the transactional API (O-2 / S-3)
# --------------------------------------------------------------------------- #
def event_to_row(event: AuditEvent) -> dict:
    """The stored column values for an :class:`~backend.models.AuditEvent`.

    Split out of :class:`AuditWriter` so a caller that appends inside its OWN
    transaction (see :func:`append_in_session`) builds the row identically.
    """
    page_id = (
        _page_id(event.source_file_id, event.source_page_number)
        if event.source_file_id is not None
        else None
    )
    return {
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


def append_in_session(
    session,
    event_or_row: AuditEvent | dict,
    *,
    scope: str,
    genesis_hash: str = GENESIS_HASH,
) -> AuditRecord:
    """Append one entry inside the CALLER's transaction — the atomicity primitive.

    This is what lets a batch worker commit a page's classification result, its
    ``done`` checkpoint, and its audit entry as **one** unit (O-2 Task 1 + S-4): the
    audit row is written through the caller's session, so it commits or rolls back
    with everything else. There is no window in which a page is recorded as
    processed but its audit entry was lost, or the reverse.

    The caller owns the retry. On contention this raises
    :class:`~sqlalchemy.exc.IntegrityError` from the ``(scope, log_id)`` primary
    key, which poisons the surrounding transaction — so the caller must retry the
    WHOLE transaction, not just this call. See
    :meth:`backend.batch.store.CheckpointStore.commit_page_result`.
    """
    row = (
        event_or_row
        if isinstance(event_or_row, dict)
        else event_to_row(event_or_row)
    )
    head = session.execute(
        select(AUDIT_LOG.c.log_id, AUDIT_LOG.c.entry_hash)
        .where(AUDIT_LOG.c.scope == scope)
        .order_by(AUDIT_LOG.c.log_id.desc())
        .limit(1)
    ).first()
    if head is None:
        log_id, prev_hash = 1, genesis_hash
    else:
        log_id, prev_hash = head.log_id + 1, head.entry_hash
    entry_hash = _entry_hash(prev_hash, _hashed_fields(row))
    session.execute(
        insert(AUDIT_LOG).values(
            scope=scope,
            log_id=log_id,
            prev_hash=prev_hash,
            entry_hash=entry_hash,
            **row,
        )
    )
    return AuditRecord(
        log_id=log_id, prev_hash=prev_hash, entry_hash=entry_hash, **row
    )


def verify_chain_in_session(
    session, *, scope: str, genesis_hash: str = GENESIS_HASH
) -> bool:
    """Recompute a scope's chain using the caller's session; raise on the first break."""
    prev_hash = genesis_hash
    stmt = (
        select(AUDIT_LOG)
        .where(AUDIT_LOG.c.scope == scope)
        .order_by(AUDIT_LOG.c.log_id.asc())
    )
    for row in session.execute(stmt).mappings():
        if row["prev_hash"] != prev_hash:
            raise ChainIntegrityError(
                row["log_id"], "prev_hash does not match the previous entry_hash"
            )
        expected = _entry_hash(prev_hash, _hashed_fields(row))
        if row["entry_hash"] != expected:
            raise ChainIntegrityError(
                row["log_id"], "entry_hash does not match recomputed hash"
            )
        prev_hash = row["entry_hash"]
    return True


def _iso(value: datetime | date | str) -> str:
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    return str(value)


def _row_to_record(row) -> AuditRecord:
    """Build an :class:`AuditRecord` from a result mapping."""
    return AuditRecord(
        log_id=row["log_id"],
        timestamp=row["timestamp"],
        action=row["action"],
        page_id=row["page_id"],
        actor_id=row["actor_id"],
        before_value=row["before_value"],
        after_value=row["after_value"],
        confidence=row["confidence"],
        prev_hash=row["prev_hash"],
        entry_hash=row["entry_hash"],
        source_ip=row["source_ip"],
        outcome=row["outcome"],
    )


# --------------------------------------------------------------------------- #
# Run-scoped access — the ONE way production code opens a run's audit chain
# --------------------------------------------------------------------------- #
#: Filename of the portable per-run copy inside a run's output directory. Matches
#: :data:`backend.orchestrator.AUDIT_DB`; defined here too so this module needs no
#: import from the orchestrator (which imports *it*).
AUDIT_DB_FILENAME = "audit.db"


def open_run_audit(out_dir: Path | str) -> AuditWriter:
    """The audit writer for the run rooted at ``out_dir``, on the shared engine.

    Every production writer for a run goes through this function — the sequential
    pipeline, the corrections/reset refresh, the API's hand-off events, and a batch
    run's resume note. That is the point: they all derive the same scope from the
    same directory, so a run has exactly one chain no matter which component
    appended to it. A caller that built its own scope string could silently split a
    run's trail in two, and a split chain is not a trail.
    """
    return AuditWriter(scope=scope_for_output_dir(out_dir))


def export_run_audit(out_dir: Path | str) -> Path:
    """Refresh the run's portable ``audit.db`` from its chain in the shared store.

    Called after any append to a run's chain, so the file an operator downloads (or
    the retention sweep ages out) always reflects the system of record. Idempotent —
    a re-export replaces the file's contents rather than appending to them.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    writer = open_run_audit(out_dir)
    try:
        return writer.export_to_file(out_dir / AUDIT_DB_FILENAME)
    finally:
        writer.close()


# --------------------------------------------------------------------------- #
# Process-wide singleton (E-3: "AuditWriter is a singleton injected into every
# pipeline stage and the ReviewImporter"). The orchestrator (G-1) injects this;
# here we provide the accessor.
# --------------------------------------------------------------------------- #
_WRITER_LOCK = threading.Lock()
_WRITER: AuditWriter | None = None


def get_audit_writer(path: Path | str | None = None) -> AuditWriter:
    """Return the process-wide :class:`AuditWriter`, creating it on first call.

    ``path`` is honored only on the first call (or after :func:`reset_audit_writer`);
    subsequent calls return the existing instance regardless of ``path`` — the
    singleton property E-3 requires. Falls back to ``settings.paths.audit_db``.
    """
    global _WRITER
    with _WRITER_LOCK:
        if _WRITER is None:
            if path is None:
                from backend.config import load_settings

                path = load_settings().paths.audit_db
            _WRITER = AuditWriter(path)
        return _WRITER


def reset_audit_writer() -> None:
    """Drop the singleton (closing it). For tests and re-initialization."""
    global _WRITER
    with _WRITER_LOCK:
        if _WRITER is not None:
            _WRITER.close()
            _WRITER = None
