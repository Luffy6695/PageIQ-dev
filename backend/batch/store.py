"""Checkpoint store — the durable work queue behind parallel batch processing (K-1).

A SQLAlchemy repository (modelled on :class:`backend.auth.store.UserStore`) over
``batch_runs`` / ``batch_checkpoint`` / ``batch_page_result``. Every worker and the
coordinator talk to the batch only through this class, so the two concurrency-
critical operations — the **atomic page claim** and **stale-worker reclaim** — live
in exactly one place.

O-5 (quarantine + bulk retry) adds no store of its own: a quarantined page is the
same ``batch_checkpoint`` row in the ``quarantined`` status carrying its failure
category, stage, timestamp, and attempt count, and a retry is that row returned to
``pending`` so the *existing* claim/process path picks it up. Quarantine state
therefore lives alongside run state, and a retried page re-enters the identical
code path a first-attempt page takes (O-5 §4).

Engine portability (the one place engine-specific SQL is allowed, alongside
:mod:`backend.db`):

* **SQLite** — the claim runs inside a ``BEGIN IMMEDIATE`` transaction. SQLite has
  a single writer, so the serialized write transaction *is* the mutual exclusion:
  two workers cannot both flip the same ``pending`` row to ``processing``. WAL +
  ``busy_timeout`` (set in :mod:`backend.db`) let a contending worker wait for the
  lock instead of failing "database is locked".
* **PostgreSQL** — ``SELECT ... FOR UPDATE SKIP LOCKED`` lets N workers each grab a
  *different* pending row concurrently without blocking each other.

Construction mirrors ``UserStore``: ``CheckpointStore(path)`` builds a dedicated
engine (test isolation); ``CheckpointStore()`` uses the process-wide ``DATABASE_URL``
engine. On SQLite the tables are auto-created; on Postgres the schema is Alembic's.
"""
from __future__ import annotations

import enum
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone

from sqlalchemy import func, select, text, update
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.orm import sessionmaker

from backend.audit import AUDIT_LOG, append_in_session, install_immutability
from backend.batch.models_db import (
    BATCH_TABLES,
    BatchCheckpointRow,
    BatchPageResultRow,
    BatchRunRow,
)
from backend.batch.quarantine import FailureRecord, PipelineStage, QuarantineReason
from backend.db import (
    Base,
    SessionLocal,
    build_engine,
    engine as _global_engine,
    is_sqlite_engine,
    resolve_store_url,
)
# `as page_id_of` is the explicit re-export form (PEP 484): batch callers import this
# name from the store, but there is only ONE definition, in backend.models.
from backend.models import page_id_of as page_id_of


class RunStatus(str, enum.Enum):
    """The run state machine (K-1, extended by O-2).

    O-2 §3 Task 1 lists the states as running/interrupted/resumed/completed/failed.
    Four of those are literal members here; **"resumed" is deliberately not a
    separate status** — a resumed run *is* a running run, and modelling it as its
    own state would force every "is this run active?" check (the resume guard, the
    start guard, the status command) to test for two values instead of one, which is
    exactly the kind of duplicated predicate that eventually disagrees with itself.
    A resumed run is instead identified by ``status == 'running'`` together with
    ``resume_count > 0``, with ``last_resumed_at``/``last_resumed_by`` recording the
    provenance. See :class:`~backend.batch.models_db.BatchRunRow`.

    ``INTERRUPTED`` vs ``FAILED``: interrupted means "stopped, resumable, no verdict
    on why" (an operator stop, a kill, a run that ended with pages outstanding).
    FAILED means a worker died on an unexpected exception, so the run stopped for a
    reason someone should look at. Both are resumable — the distinction is for the
    operator reading run history, not a difference in resume behavior.
    """

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    INTERRUPTED = "interrupted"
    FAILED = "failed"


#: Statuses a run can be resumed from (O-2 Task 3 / TC-O2-06). ``running`` is
#: excluded because another process may hold the run; ``completed`` is excluded
#: because there is nothing left to do — resuming it would be a silent no-op that
#: looks like success. ``pending`` is included: the run was registered and its pages
#: enqueued but the pool never started, which is resumable by any useful definition.
RESUMABLE_STATUSES = frozenset(
    {RunStatus.PENDING.value, RunStatus.INTERRUPTED.value, RunStatus.FAILED.value}
)


class PageStatus(str, enum.Enum):
    """Per-page checkpoint status (K-1, extended by O-5).

    ``QUARANTINED`` is O-5's page-level failure state and **replaces** the pilot's
    ``ERROR``: a failed page is not "an error we noted and moved past" but a
    tracked, categorised, *retryable* item that still has to appear in the run's
    page accounting (O-5 Task 4). Modelling it as a second failure status
    alongside ``ERROR`` would give two names for one condition and force every
    "did this page fail?" predicate to test both — the same trap
    :class:`RunStatus` avoids for "resumed".

    ``ERROR`` therefore survives as a **legacy value only**: migration
    ``0004_o5_quarantine``
    rewrites existing ``error`` rows to ``quarantined``, and the member remains so
    a pre-migration SQLite dev database still reads and counts correctly (see
    :data:`FAILED_STATUSES`). Nothing writes it.
    """

    PENDING = "pending"
    PROCESSING = "processing"
    DONE = "done"
    QUARANTINED = "quarantined"
    ERROR = "error"  # legacy (pre-O-5 rows); never written


#: Statuses meaning "this page failed" — the quarantine state plus the legacy
#: ``error`` value, so a pre-migration row is still counted as a failure rather
#: than vanishing from both the done and the quarantined tallies.
FAILED_STATUSES = frozenset({PageStatus.QUARANTINED.value, PageStatus.ERROR.value})

#: Statuses a resume will not redo — settled work that counts toward the O-2
#: checkpoint position. A quarantined page is terminal *for the run*: resume leaves
#: it alone (only ``processing`` pages are reclaimed), and it re-enters the queue
#: only through an explicit operator retry (O-5 Task 3).
TERMINAL_STATUSES = frozenset({PageStatus.DONE.value, *FAILED_STATUSES})


class CheckpointStoreError(Exception):
    """A checkpoint/run operation failed (e.g. starting an already-active run)."""


@dataclass(frozen=True)
class ClaimedPage:
    """A page a worker has atomically claimed for processing."""

    run_id: str
    page_id: str
    source_file_id: str
    source_file_name: str
    source_file_path: str
    source_page_number: int


@dataclass(frozen=True)
class QuarantinedPage:
    """One quarantined page and its failure record (O-5 Task 2).

    Everything an operator needs to decide what to do — which page, why, at which
    stage, when, and how many times it has failed — plus the source locator, which
    is what lets a retry re-open the page without re-scanning the input directory.
    ``detail`` is the free-text message behind the ``reason`` category.
    """

    run_id: str
    page_id: str
    source_file_id: str
    source_file_name: str
    source_file_path: str
    source_page_number: int
    reason: str
    stage: str
    detail: str | None
    quarantined_at: str | None
    attempts: int


@dataclass(frozen=True)
class RunState:
    """A ``batch_runs`` row read back from the store."""

    run_id: str
    batch_id: str
    status: str
    worker_count: int
    input_dir: str | None
    started_at: str | None
    completed_at: str | None
    total_pages: int
    duration_seconds: float | None
    pages_per_hour: float | None
    # O-2 checkpoint marker + resume provenance.
    last_checkpoint_position: int = 0
    last_checkpoint_at: str | None = None
    resume_count: int = 0
    last_resumed_at: str | None = None
    last_resumed_by: str | None = None
    # O-4: the wave this run belongs to; None for a wave-less run (AC-O4-9). Read by
    # O-6 so each fingerprint records which wave first saw the content (AC-O6-4).
    wave_id: str | None = None

    @property
    def was_resumed(self) -> bool:
        """True when this run has been resumed at least once (the "resumed" state)."""
        return self.resume_count > 0


@dataclass(frozen=True)
class RunProgress:
    """Aggregate page counts + timing for a run (backs the ``status`` command, AC5)."""

    run_id: str
    status: str
    worker_count: int
    total: int
    pending: int
    processing: int
    done: int
    # O-5: pages quarantined with a failure reason (the pilot's `error` count).
    quarantined: int
    started_at: str | None
    completed_at: str | None
    elapsed_seconds: float | None
    pages_per_hour: float | None
    # O-5 Task 2: quarantined pages grouped by failure category, so the status view
    # answers "why are 412 pages stuck" and not merely "412 pages are stuck".
    quarantine_reasons: dict[str, int] = field(default_factory=dict)

    def remaining_terminal(self) -> bool:
        """True when every page is terminal (``done``/``quarantined``) — AC6.

        This is what lets a wave with a bad page still *complete*: a quarantined
        page is settled, so one page-level failure never leaves the run hanging
        (O-5 Task 1 / TC-O5-02).
        """
        return self.pending == 0 and self.processing == 0


def _iso(value: datetime) -> str:
    return value.isoformat()


def _now() -> datetime:
    return datetime.now(timezone.utc)


# NOTE: `page_id_of` is imported from backend.models above and re-exported here so
# batch callers keep importing it from the store. There is exactly ONE definition —
# the content-addressed F-3 identity the idempotency check keys on (O-2 Task 2).


# How many times the atomic page commit replays after losing the audit chain-position
# race (S-4). Contention is bounded by the number of concurrent workers committing at
# the same instant, so a budget well above the pool size is ample; exhausting it means
# something is wrong (a stuck writer, a lock storm) and deserves to surface as an
# error rather than an unbounded retry loop.
_MAX_COMMIT_ATTEMPTS = 25


class CheckpointStore:
    """Durable work queue + run state for parallel batch processing (K-1)."""

    def __init__(self, path: str | None = None) -> None:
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
        # Zero-setup on SQLite; Postgres schema is owned by Alembic (never here).
        # The audit table is created alongside the batch tables because S-4 commits a
        # page's audit entry in the SAME transaction as its checkpoint: the two must
        # live on one engine, so a store that auto-creates its own tables has to
        # auto-create that one too or the atomic commit has nowhere to write.
        if is_sqlite_engine(self._engine):
            Base.metadata.create_all(
                self._engine, tables=[*BATCH_TABLES, AUDIT_LOG]
            )
            install_immutability(self._engine)

    @property
    def is_sqlite(self) -> bool:
        return is_sqlite_engine(self._engine)

    @property
    def engine(self):
        """The engine this store is bound to.

        Exposed so the audit writer for a run can be bound to the SAME engine (see
        :meth:`audit_writer`). Without that, a store constructed with an explicit
        path — the test-isolation form — would checkpoint to one database and audit
        to another, and the S-4 atomic commit would silently span two engines.
        """
        return self._engine

    def audit_writer(self, scope: str):
        """An :class:`~backend.audit.AuditWriter` on THIS store's engine.

        The single constructor for a batch run's audit writer, so "the audit entry
        commits with the checkpoint" is guaranteed by construction rather than by
        every caller remembering to pass the right engine. In production both are the
        shared ``DATABASE_URL`` engine; under test both are the store's temp database.
        """
        from backend.audit import AuditWriter

        return AuditWriter(bind=self._engine, scope=scope)

    # ---------------------------------------------------------------- run state
    def create_run(
        self,
        run_id: str,
        batch_id: str,
        *,
        worker_count: int,
        input_dir: str | None = None,
        wave_id: str | None = None,
        now: datetime | None = None,
    ) -> RunState:
        """Register a new run in ``pending``. Rejects an already-active run_id.

        A run that is ``running`` cannot be started again (error-handling:
        "Batch start for already-running run_id -> run already active"). A run in a
        terminal/interrupted state is resumable, not re-startable — use
        :meth:`resume_run`.

        ``wave_id`` (O-4) binds the run to its wave **at creation**, in the same
        transaction as the row itself. It is deliberately not a later ``UPDATE``: a
        run killed mid-flight would then never be attached, and its wave would
        report zero progress for pages it had demonstrably processed — which is
        exactly the archive-scale case wave accounting exists to get right.
        ``None`` leaves the run wave-less, which stays perfectly valid (AC-O4-9).
        """
        stamp = _iso(now or _now())
        with self._Session.begin() as s:
            existing = s.get(BatchRunRow, run_id)
            if existing is not None:
                raise CheckpointStoreError(
                    f"run {run_id!r} already exists (status={existing.status}); "
                    "use resume to continue it"
                )
            s.add(
                BatchRunRow(
                    run_id=run_id,
                    batch_id=batch_id,
                    status=RunStatus.PENDING.value,
                    worker_count=worker_count,
                    input_dir=input_dir,
                    wave_id=wave_id,
                    started_at=stamp,
                    completed_at=None,
                    total_pages=0,
                    duration_seconds=None,
                    pages_per_hour=None,
                )
            )
        return self.get_run(run_id)

    def get_run(self, run_id: str) -> RunState | None:
        with self._Session() as s:
            row = s.get(BatchRunRow, run_id)
            return _to_run_state(row) if row is not None else None

    def set_run_status(
        self,
        run_id: str,
        status: RunStatus,
        *,
        now: datetime | None = None,
    ) -> None:
        """Transition a run's state. ``completed``/``interrupted`` stamp completed_at."""
        with self._Session.begin() as s:
            row = s.get(BatchRunRow, run_id)
            if row is None:
                raise CheckpointStoreError(f"unknown run_id {run_id!r}")
            row.status = status.value
            if status in (RunStatus.COMPLETED, RunStatus.INTERRUPTED):
                row.completed_at = _iso(now or _now())

    def mark_running(self, run_id: str, *, worker_count: int | None = None) -> None:
        """Move a run into ``running`` (start/resume). Optionally update worker_count."""
        with self._Session.begin() as s:
            row = s.get(BatchRunRow, run_id)
            if row is None:
                raise CheckpointStoreError(f"unknown run_id {run_id!r}")
            row.status = RunStatus.RUNNING.value
            row.completed_at = None
            if worker_count is not None:
                row.worker_count = worker_count

    def record_metrics(
        self,
        run_id: str,
        *,
        total_pages: int,
        duration_seconds: float,
        pages_per_hour: float,
    ) -> None:
        """Persist the run's throughput metrics with run history (AC10)."""
        with self._Session.begin() as s:
            row = s.get(BatchRunRow, run_id)
            if row is None:
                raise CheckpointStoreError(f"unknown run_id {run_id!r}")
            row.total_pages = total_pages
            row.duration_seconds = duration_seconds
            row.pages_per_hour = pages_per_hour

    # ------------------------------------------------------------- work queue
    def enqueue_pages(self, run_id: str, pages: list[ClaimedPage]) -> int:
        """Insert the run's pages as ``pending`` (batch start). Idempotent per page.

        A page already present (e.g. a partially-enqueued prior attempt) is skipped,
        so re-running enqueue for the same run never duplicates or resets progress.
        Returns the number of NEW rows inserted.
        """
        inserted = 0
        with self._Session.begin() as s:
            for p in pages:
                exists = s.get(BatchCheckpointRow, (run_id, p.page_id))
                if exists is not None:
                    continue
                s.add(
                    BatchCheckpointRow(
                        run_id=run_id,
                        page_id=p.page_id,
                        status=PageStatus.PENDING.value,
                        worker_id=None,
                        source_file_id=p.source_file_id,
                        source_file_name=p.source_file_name,
                        source_file_path=p.source_file_path,
                        source_page_number=p.source_page_number,
                        started_at=None,
                        completed_at=None,
                        error_message=None,
                    )
                )
                inserted += 1
        return inserted

    def claim_next_page(
        self, run_id: str, worker_id: str, *, now: datetime | None = None
    ) -> ClaimedPage | None:
        """Atomically claim one ``pending`` page for ``worker_id`` (AC1).

        Returns the claimed page, or ``None`` when no pending page remains. The
        claim is atomic under concurrency: with N workers hitting this at once,
        each pending page is handed to exactly one worker (no double-processing).

        SQLite: a ``BEGIN IMMEDIATE`` write transaction serializes writers, so the
        read-then-update is indivisible. Postgres: ``FOR UPDATE SKIP LOCKED`` lets
        each worker lock a *different* row and skip rows another worker holds.
        """
        stamp = _iso(now or _now())
        if self.is_sqlite:
            return self._claim_sqlite(run_id, worker_id, stamp)
        return self._claim_postgres(run_id, worker_id, stamp)

    def _claim_sqlite(self, run_id: str, worker_id: str, stamp: str) -> ClaimedPage | None:
        # BEGIN IMMEDIATE takes the reserved write lock up front, so no other
        # writer can interleave between our SELECT and UPDATE. busy_timeout (set in
        # backend.db) makes a contending worker wait for the lock rather than error.
        session = self._Session()
        try:
            session.execute(text("BEGIN IMMEDIATE"))
            row = session.scalars(
                select(BatchCheckpointRow)
                .where(
                    BatchCheckpointRow.run_id == run_id,
                    BatchCheckpointRow.status == PageStatus.PENDING.value,
                )
                .order_by(BatchCheckpointRow.source_file_name, BatchCheckpointRow.source_page_number)
                .limit(1)
            ).first()
            if row is None:
                session.rollback()
                return None
            row.status = PageStatus.PROCESSING.value
            row.worker_id = worker_id
            row.started_at = stamp
            claimed = _to_claimed(row)
            session.commit()
            return claimed
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def _claim_postgres(self, run_id: str, worker_id: str, stamp: str) -> ClaimedPage | None:
        with self._Session.begin() as s:
            row = s.scalars(
                select(BatchCheckpointRow)
                .where(
                    BatchCheckpointRow.run_id == run_id,
                    BatchCheckpointRow.status == PageStatus.PENDING.value,
                )
                .order_by(
                    BatchCheckpointRow.source_file_name,
                    BatchCheckpointRow.source_page_number,
                )
                .limit(1)
                .with_for_update(skip_locked=True)
            ).first()
            if row is None:
                return None
            row.status = PageStatus.PROCESSING.value
            row.worker_id = worker_id
            row.started_at = stamp
            return _to_claimed(row)

    def mark_done(
        self,
        run_id: str,
        page_id: str,
        *,
        checkpoint_interval: int = 1,
        now: datetime | None = None,
    ) -> None:
        """Mark a page ``done`` without writing a result row.

        Used by the idempotency path: the page already HAS a result (from this or a
        prior run), so only its checkpoint needs to advance. When a result is being
        written too, use :meth:`commit_page_result` so both land in one transaction.
        """
        stamp = _iso(now or _now())
        with self._Session.begin() as s:
            row = s.get(BatchCheckpointRow, (run_id, page_id))
            if row is None:
                raise CheckpointStoreError(f"unknown page {page_id!r} in run {run_id!r}")
            row.status = PageStatus.DONE.value
            row.completed_at = stamp
            _clear_quarantine(row)
            self._refresh_checkpoint_marker(s, run_id, stamp, checkpoint_interval)

    def quarantine_page(
        self,
        run_id: str,
        page_id: str,
        failure: FailureRecord,
        *,
        checkpoint_interval: int = 1,
        now: datetime | None = None,
    ) -> int:
        """Quarantine a failed page with its reason + stage; return the attempt count.

        The core of O-5 Task 1: a page-level failure is *filed*, not dropped and not
        fatal. The row keeps its source locator (so a retry can re-open the page)
        and gains the failure category, the stage that raised it, the timestamp, and
        an incremented attempt count.

        **Repeated failures accumulate rather than replace** (O-5 Task 3 /
        TC-O5-06): a page that fails again on retry stays quarantined with
        ``quarantine_attempts`` bumped and the newest reason/stage/detail recorded,
        so "this page has now failed 3 times" is visible instead of a single
        indistinguishable record.

        A quarantined page is terminal for the run, so it counts toward the O-2
        checkpoint position — it is settled work a resume will not redo. Only an
        explicit retry (:meth:`requeue_quarantined`) puts it back in the queue.
        """
        stamp = _iso(now or _now())
        with self._Session.begin() as s:
            row = s.get(BatchCheckpointRow, (run_id, page_id))
            if row is None:
                raise CheckpointStoreError(f"unknown page {page_id!r} in run {run_id!r}")
            row.status = PageStatus.QUARANTINED.value
            row.completed_at = stamp
            row.quarantine_reason = failure.reason.value
            row.quarantine_stage = failure.stage.value
            row.quarantined_at = stamp
            row.quarantine_attempts = (row.quarantine_attempts or 0) + 1
            row.error_message = failure.detail[:2000]
            self._refresh_checkpoint_marker(s, run_id, stamp, checkpoint_interval)
            return row.quarantine_attempts

    # ------------------------------------------------------------- quarantine
    def quarantined_pages(self, run_id: str) -> list[QuarantinedPage]:
        """Every quarantined page of a run, in stable source order (O-5 Task 2).

        The queryable quarantine list: which pages failed, why, at which stage, and
        how many times. Ordered by source file then page number so two reads of an
        unchanged run produce the same listing.
        """
        with self._Session() as s:
            rows = s.scalars(
                select(BatchCheckpointRow)
                .where(
                    BatchCheckpointRow.run_id == run_id,
                    BatchCheckpointRow.status.in_(tuple(FAILED_STATUSES)),
                )
                .order_by(
                    BatchCheckpointRow.source_file_name,
                    BatchCheckpointRow.source_page_number,
                )
            ).all()
            return [_to_quarantined(row) for row in rows]

    def quarantine_reason_counts(self, run_id: str) -> dict[str, int]:
        """Quarantined page counts grouped by failure category (O-5 Task 2).

        The reason the categories are a closed set (O-5 §4): this grouping is what
        turns a quarantine list into an operator decision. A legacy row with no
        stored reason is counted under ``unexpected_error`` rather than under a
        ``None`` key, so every quarantined page appears in exactly one bucket and
        the counts always sum to the quarantined total.
        """
        with self._Session() as s:
            rows = s.execute(
                select(BatchCheckpointRow.quarantine_reason, func.count())
                .where(
                    BatchCheckpointRow.run_id == run_id,
                    BatchCheckpointRow.status.in_(tuple(FAILED_STATUSES)),
                )
                .group_by(BatchCheckpointRow.quarantine_reason)
            ).all()
        counts: dict[str, int] = {}
        for reason, count in rows:
            key = reason or QuarantineReason.UNEXPECTED_ERROR.value
            counts[key] = counts.get(key, 0) + int(count)
        return dict(sorted(counts.items()))

    def requeue_quarantined(
        self, run_id: str, page_ids: Sequence[str] | None = None
    ) -> list[str]:
        """Return quarantined pages to ``pending`` for a retry; return their ids (O-5 Task 3).

        ``page_ids`` selects a subset (TC-O5-04); ``None`` retries every quarantined
        page of the run (TC-O5-03). Returns the ids actually requeued, in stable
        source order.

        **An invalid target is rejected, not skipped.** A requested page that does
        not exist in this run, or that exists but is not quarantined, raises
        :class:`CheckpointStoreError` naming the offending ids and *nothing is
        requeued* — the same contract O-2's resume holds, and for the same reason: a
        retry that silently drops half its selection looks exactly like a retry that
        worked.

        The failure record is deliberately **left on the row**. The page leaves the
        quarantine list (its status is now ``pending``, so it is claimable again) but
        its last reason and attempt count survive, so a retry that fails again
        accumulates onto real history instead of starting from zero — and a retry
        that succeeds is what clears the reason (see :meth:`commit_page_result`).
        """
        requested = list(dict.fromkeys(page_ids)) if page_ids is not None else None
        with self._Session.begin() as s:
            rows = s.scalars(
                select(BatchCheckpointRow)
                .where(
                    BatchCheckpointRow.run_id == run_id,
                    BatchCheckpointRow.status.in_(tuple(FAILED_STATUSES)),
                )
                .order_by(
                    BatchCheckpointRow.source_file_name,
                    BatchCheckpointRow.source_page_number,
                )
            ).all()
            if requested is not None:
                available = {row.page_id for row in rows}
                invalid = [pid for pid in requested if pid not in available]
                if invalid:
                    raise CheckpointStoreError(
                        f"not quarantined in run {run_id!r}: {', '.join(invalid)} — "
                        "nothing was retried. List the run's quarantined pages first "
                        f"(`docsort-batch quarantine --run-id {run_id}`)."
                    )
                wanted = set(requested)
                rows = [row for row in rows if row.page_id in wanted]
            for row in rows:
                row.status = PageStatus.PENDING.value
                row.worker_id = None
                row.started_at = None
                row.completed_at = None
            return [row.page_id for row in rows]

    def reset_processing_to_pending(self, run_id: str) -> int:
        """Reset every ``processing`` page back to ``pending`` (resume prep, AC2).

        On resume, any page left ``processing`` was claimed by a worker that never
        finished (the run was killed), so it is unclaimed and made claimable again.
        Returns the number of pages reset.
        """
        with self._Session.begin() as s:
            result = s.execute(
                update(BatchCheckpointRow)
                .where(
                    BatchCheckpointRow.run_id == run_id,
                    BatchCheckpointRow.status == PageStatus.PROCESSING.value,
                )
                .values(status=PageStatus.PENDING.value, worker_id=None, started_at=None)
            )
            return result.rowcount

    def reclaim_stale(
        self, run_id: str, timeout_seconds: int, *, now: datetime | None = None
    ) -> int:
        """Reset ``processing`` pages whose ``started_at`` is older than the timeout (AC4).

        A worker that died mid-page leaves the page ``processing`` forever; the
        coordinator calls this so a dead worker never blocks a page indefinitely.
        Returns the number of pages reclaimed to ``pending``.
        """
        moment = now or _now()
        cutoff = moment.timestamp() - timeout_seconds
        reclaimed = 0
        with self._Session.begin() as s:
            rows = s.scalars(
                select(BatchCheckpointRow).where(
                    BatchCheckpointRow.run_id == run_id,
                    BatchCheckpointRow.status == PageStatus.PROCESSING.value,
                )
            ).all()
            for row in rows:
                if row.started_at is None:
                    continue
                try:
                    started = datetime.fromisoformat(row.started_at).timestamp()
                except ValueError:
                    started = 0.0
                if started < cutoff:
                    row.status = PageStatus.PENDING.value
                    row.worker_id = None
                    row.started_at = None
                    reclaimed += 1
        return reclaimed

    # ----------------------------------------------------------- idempotency
    def existing_result(self, page_id: str) -> BatchPageResultRow | None:
        """The persisted classification result for a page, or ``None`` (F-3).

        The idempotency lookup: a non-``None`` return means the page already has a
        ``predicted_type`` from this or a prior run, so the classifier must not run
        again (AC3).
        """
        with self._Session() as s:
            return s.get(BatchPageResultRow, page_id)

    def save_result(
        self,
        page_id: str,
        *,
        source_file_id: str,
        source_page_number: int,
        predicted_type: str,
        document_family: str | None,
        classification_confidence: float | None,
        record_json: str,
        classified_at: str | None,
        classifier_version: str | None,
        run_id: str | None,
    ) -> None:
        """Persist (or overwrite) a page's classification result (last-write-wins)."""
        with self._Session.begin() as s:
            row = s.get(BatchPageResultRow, page_id)
            if row is None:
                row = BatchPageResultRow(page_id=page_id)
                s.add(row)
            row.source_file_id = source_file_id
            row.source_page_number = source_page_number
            row.predicted_type = predicted_type
            row.document_family = document_family
            row.classification_confidence = classification_confidence
            row.record_json = record_json
            row.classified_at = classified_at
            row.classifier_version = classifier_version
            row.run_id = run_id

    def commit_page_result(
        self,
        run_id: str,
        page_id: str,
        *,
        source_file_id: str,
        source_page_number: int,
        predicted_type: str,
        document_family: str | None,
        classification_confidence: float | None,
        record_json: str,
        classified_at: str | None,
        classifier_version: str | None,
        checkpoint_interval: int = 1,
        now: datetime | None = None,
        audit_scope: str | None = None,
        audit_row: dict | None = None,
    ) -> None:
        """Persist a page's result, its ``done`` checkpoint, AND its audit entry in ONE
        transaction (O-2 Task 1 + S-4).

        This is the durability guarantee O-2 Task 1 asks for: the classification
        result and the checkpoint that says "this page is finished" commit together,
        so no crash can split them. The previous implementation called
        :meth:`save_result` then :meth:`mark_done` as two separate transactions —
        crash-safe only by luck of ordering (a crash between them left the page
        ``processing``, which resume reset to ``pending``, and the idempotency check
        then skipped it). Committing both together removes the window entirely
        instead of relying on a downstream check to paper over it.

        **S-4 extends that same unit to the audit entry.** When ``audit_scope`` and
        ``audit_row`` are given, the page's ``classified`` entry is appended through
        this transaction, so the three facts — "this is the result", "this page is
        done", "this is the audit record of it" — are one commit. The audit append is
        deliberately **not** best-effort here (unlike O-2's ``run_resumed`` note): if
        it fails, the page does not commit and is reprocessed. A redone page costs
        CPU; a page recorded as processed with no audit entry costs the trail, and at
        2M pages "mostly audited" is not a defensible position.

        Retried on conflict because the audit chain position is claimed by a primary
        key: a racing worker's INSERT poisons this transaction, so the *whole* unit —
        result, checkpoint, marker, and audit row — is rolled back and replayed
        against the new chain head. Every write in here is idempotent under replay
        (upsert by key, status set to a constant, marker recomputed from a COUNT).

        The run's checkpoint *marker* (``last_checkpoint_position``) is refreshed in
        this same transaction, but only every ``checkpoint_interval`` terminal pages
        — see :meth:`_refresh_checkpoint_marker` for why that knob exists.
        """
        stamp = _iso(now or _now())
        for attempt in range(_MAX_COMMIT_ATTEMPTS):
            try:
                with self._Session.begin() as s:
                    self._commit_page_result_once(
                        s,
                        run_id,
                        page_id,
                        stamp=stamp,
                        source_file_id=source_file_id,
                        source_page_number=source_page_number,
                        predicted_type=predicted_type,
                        document_family=document_family,
                        classification_confidence=classification_confidence,
                        record_json=record_json,
                        classified_at=classified_at,
                        classifier_version=classifier_version,
                        checkpoint_interval=checkpoint_interval,
                        audit_scope=audit_scope,
                        audit_row=audit_row,
                    )
                return
            except (IntegrityError, OperationalError) as exc:
                if attempt == _MAX_COMMIT_ATTEMPTS - 1:
                    raise CheckpointStoreError(
                        f"page {page_id!r} of run {run_id!r} could not be committed "
                        f"after {_MAX_COMMIT_ATTEMPTS} attempts: {type(exc).__name__}"
                    ) from exc

    def _commit_page_result_once(
        self,
        s,
        run_id: str,
        page_id: str,
        *,
        stamp: str,
        source_file_id: str,
        source_page_number: int,
        predicted_type: str,
        document_family: str | None,
        classification_confidence: float | None,
        record_json: str,
        classified_at: str | None,
        classifier_version: str | None,
        checkpoint_interval: int,
        audit_scope: str | None,
        audit_row: dict | None,
    ) -> None:
        """One attempt at the atomic page commit. See :meth:`commit_page_result`."""
        cp = s.get(BatchCheckpointRow, (run_id, page_id))
        if cp is None:
            raise CheckpointStoreError(
                f"unknown page {page_id!r} in run {run_id!r}"
            )
        row = s.get(BatchPageResultRow, page_id)
        if row is None:
            row = BatchPageResultRow(page_id=page_id)
            s.add(row)
        row.source_file_id = source_file_id
        row.source_page_number = source_page_number
        row.predicted_type = predicted_type
        row.document_family = document_family
        row.classification_confidence = classification_confidence
        row.record_json = record_json
        row.classified_at = classified_at
        row.classifier_version = classifier_version
        row.run_id = run_id

        cp.status = PageStatus.DONE.value
        cp.completed_at = stamp
        # O-5 TC-O5-05: a page that succeeds on retry leaves quarantine — its
        # reason/stage/timestamp are cleared in the SAME transaction as the
        # result, so no crash can leave a page both done and quarantined (which
        # would double-count it in reconciliation). The attempt count is kept:
        # "this page needed two tries" is history worth keeping.
        _clear_quarantine(cp)

        self._refresh_checkpoint_marker(s, run_id, stamp, checkpoint_interval)

        if audit_scope is not None and audit_row is not None:
            # Same session, same transaction: this is the whole point of S-4.
            append_in_session(s, audit_row, scope=audit_scope)

    @staticmethod
    def _refresh_checkpoint_marker(
        session, run_id: str, stamp: str, checkpoint_interval: int
    ) -> None:
        """Update ``batch_runs.last_checkpoint_position`` from the checkpoint table.

        Counts pages in a terminal state (``done``/``quarantined``) and stores it as
        the run's checkpoint marker. Called inside the caller's transaction, so the
        marker can never claim progress that was rolled back.

        Why ``BATCH_CHECKPOINT_INTERVAL`` gates this: the marker lives on a single
        ``batch_runs`` row, so writing it on every page makes that row a contention
        point for all N workers (on Postgres they serialize on its row lock). The
        per-page durability that actually bounds rework comes from the
        ``batch_checkpoint`` row committed alongside the result — which is always
        per-page — so an operator tuning the interval up trades marker freshness for
        throughput and never trades away crash-safety. Default 1 = refresh every page.
        """
        run = session.get(BatchRunRow, run_id)
        if run is None:  # pragma: no cover - the checkpoint row implies the run
            return
        terminal = int(
            session.scalar(
                select(func.count())
                .select_from(BatchCheckpointRow)
                .where(
                    BatchCheckpointRow.run_id == run_id,
                    BatchCheckpointRow.status.in_(tuple(TERMINAL_STATUSES)),
                )
            )
            or 0
        )
        # Refresh on interval boundaries, and always on the very first and last page
        # so the marker is never left at 0 on a short run.
        if (
            checkpoint_interval <= 1
            or terminal % checkpoint_interval == 0
            or terminal == 1
        ):
            run.last_checkpoint_position = terminal
            run.last_checkpoint_at = stamp

    def checkpoint_position(self, run_id: str) -> int:
        """Pages of this run in a terminal state right now — the authoritative position.

        The audit entry for a resume records THIS value, not the possibly-stale
        ``last_checkpoint_position`` marker, so "resumed from checkpoint N" is exactly
        the number of pages a resume will not redo (O-2 Task 4 / TC-O2-07).
        """
        with self._Session() as s:
            return int(
                s.scalar(
                    select(func.count())
                    .select_from(BatchCheckpointRow)
                    .where(
                        BatchCheckpointRow.run_id == run_id,
                        BatchCheckpointRow.status.in_(tuple(TERMINAL_STATUSES)),
                    )
                )
                or 0
            )

    def sync_checkpoint_marker(self, run_id: str, *, now: datetime | None = None) -> int:
        """Force the run's checkpoint marker to the authoritative count; return it.

        Called when a run stops (:meth:`BatchCoordinator._finalize`) so the stored
        marker is never left on a stale interval boundary — an operator inspecting a
        finished run must not see "position 4" on a run that completed 7 pages. During
        the run the marker is refreshed on interval boundaries; this is the settle-up.
        """
        stamp = _iso(now or _now())
        with self._Session.begin() as s:
            self._refresh_checkpoint_marker(s, run_id, stamp, checkpoint_interval=1)
            row = s.get(BatchRunRow, run_id)
            return row.last_checkpoint_position if row is not None else 0

    def record_resume(
        self, run_id: str, *, actor: str, now: datetime | None = None
    ) -> int:
        """Stamp resume provenance on the run row; return the new ``resume_count``.

        Called by the coordinator as part of a resume so run state alone answers
        "was this resumed, when, by whom" without joining the audit log.
        """
        with self._Session.begin() as s:
            row = s.get(BatchRunRow, run_id)
            if row is None:
                raise CheckpointStoreError(f"unknown run_id {run_id!r}")
            row.resume_count = (row.resume_count or 0) + 1
            row.last_resumed_at = _iso(now or _now())
            row.last_resumed_by = actor
            return row.resume_count

    def results_for_run(self, run_id: str) -> list[str]:
        """The stored ``record_json`` for every DONE page of a run, in stable order.

        Used to rebuild ``page_records.jsonl`` after the batch completes. Ordered by
        source file then page number so the output is deterministic across runs.
        """
        with self._Session() as s:
            done = s.scalars(
                select(BatchCheckpointRow)
                .where(
                    BatchCheckpointRow.run_id == run_id,
                    BatchCheckpointRow.status == PageStatus.DONE.value,
                )
                .order_by(
                    BatchCheckpointRow.source_file_name,
                    BatchCheckpointRow.source_page_number,
                )
            ).all()
            out: list[str] = []
            for cp in done:
                res = s.get(BatchPageResultRow, cp.page_id)
                if res is not None:
                    out.append(res.record_json)
            return out

    # -------------------------------------------------------------- progress
    def progress(self, run_id: str, *, now: datetime | None = None) -> RunProgress:
        """Aggregate counts + timing for the ``status`` command (AC5)."""
        with self._Session() as s:
            run = s.get(BatchRunRow, run_id)
            if run is None:
                raise CheckpointStoreError(f"unknown run_id {run_id!r}")
            counts = dict(
                s.execute(
                    select(BatchCheckpointRow.status, func.count())
                    .where(BatchCheckpointRow.run_id == run_id)
                    .group_by(BatchCheckpointRow.status)
                ).all()
            )
            pending = int(counts.get(PageStatus.PENDING.value, 0))
            processing = int(counts.get(PageStatus.PROCESSING.value, 0))
            done = int(counts.get(PageStatus.DONE.value, 0))
            quarantined = sum(int(counts.get(status, 0)) for status in FAILED_STATUSES)
            total = pending + processing + done + quarantined

            elapsed = self._elapsed_seconds(run, now or _now())
        # Read outside the session above: a separate query keeps the aggregate
        # grouping in one place (quarantine_reason_counts) instead of a second
        # hand-rolled GROUP BY here.
        reasons = self.quarantine_reason_counts(run_id) if quarantined else {}
        return RunProgress(
            run_id=run_id,
            status=run.status,
            worker_count=run.worker_count,
            total=total,
            pending=pending,
            processing=processing,
            done=done,
            quarantined=quarantined,
            started_at=run.started_at,
            completed_at=run.completed_at,
            elapsed_seconds=elapsed,
            pages_per_hour=run.pages_per_hour,
            quarantine_reasons=reasons,
        )

    def page_ids_for_run(self, run_id: str) -> list[str]:
        """Every enqueued page id of a run, in stable source order.

        The ``pages in`` side of the run's reconciliation equation (O-5 Task 4): the
        pages that entered the run, independent of how each one ended up. Reading it
        from the checkpoint table rather than re-scanning the input directory is what
        makes the accounting provable — it is the same durable row set the queue,
        the resume, and the quarantine list all work from.
        """
        with self._Session() as s:
            return list(
                s.scalars(
                    select(BatchCheckpointRow.page_id)
                    .where(BatchCheckpointRow.run_id == run_id)
                    .order_by(
                        BatchCheckpointRow.source_file_name,
                        BatchCheckpointRow.source_page_number,
                    )
                ).all()
            )

    def remaining_count(self, run_id: str) -> int:
        """Pages still to process (``pending`` + ``processing``)."""
        with self._Session() as s:
            count = s.scalar(
                select(func.count())
                .select_from(BatchCheckpointRow)
                .where(
                    BatchCheckpointRow.run_id == run_id,
                    BatchCheckpointRow.status.in_(
                        (PageStatus.PENDING.value, PageStatus.PROCESSING.value)
                    ),
                )
            )
            return int(count)

    @staticmethod
    def _elapsed_seconds(run: BatchRunRow, now: datetime) -> float | None:
        if run.started_at is None:
            return None
        try:
            started = datetime.fromisoformat(run.started_at)
        except ValueError:
            return None
        end = now
        if run.completed_at is not None:
            try:
                end = datetime.fromisoformat(run.completed_at)
            except ValueError:
                end = now
        return max(0.0, (end - started).total_seconds())

    def close(self) -> None:
        """Dispose the engine only when this store owns it (per-path store)."""
        if self._owns_engine and self._engine is not None:
            self._engine.dispose()


def _to_run_state(row: BatchRunRow) -> RunState:
    return RunState(
        run_id=row.run_id,
        batch_id=row.batch_id,
        status=row.status,
        worker_count=row.worker_count,
        input_dir=row.input_dir,
        started_at=row.started_at,
        completed_at=row.completed_at,
        total_pages=row.total_pages,
        duration_seconds=row.duration_seconds,
        pages_per_hour=row.pages_per_hour,
        last_checkpoint_position=row.last_checkpoint_position or 0,
        last_checkpoint_at=row.last_checkpoint_at,
        resume_count=row.resume_count or 0,
        last_resumed_at=row.last_resumed_at,
        last_resumed_by=row.last_resumed_by,
        wave_id=row.wave_id,
    )


def _clear_quarantine(row: BatchCheckpointRow) -> None:
    """Drop a page's quarantine record on success, preserving the attempt count.

    ONE definition, called from both success paths (:meth:`CheckpointStore.mark_done`
    and :meth:`CheckpointStore.commit_page_result`) so the two can never disagree
    about what "no longer quarantined" means. ``quarantine_attempts`` is deliberately
    left intact: it is the page's failure history, not part of its current state.
    """
    row.error_message = None
    row.quarantine_reason = None
    row.quarantine_stage = None
    row.quarantined_at = None


def _to_quarantined(row: BatchCheckpointRow) -> QuarantinedPage:
    """Map a failed checkpoint row to :class:`QuarantinedPage`.

    A legacy (pre-O-5) ``error`` row has no stored reason or stage; it reads as
    ``unexpected_error`` / ``unknown`` so the listing never shows a blank category,
    and ``attempts`` floors at 1 because the row's existence proves one failure.
    """
    return QuarantinedPage(
        run_id=row.run_id,
        page_id=row.page_id,
        source_file_id=row.source_file_id,
        source_file_name=row.source_file_name,
        source_file_path=row.source_file_path,
        source_page_number=row.source_page_number,
        reason=row.quarantine_reason or QuarantineReason.UNEXPECTED_ERROR.value,
        stage=row.quarantine_stage or PipelineStage.UNKNOWN.value,
        detail=row.error_message,
        quarantined_at=row.quarantined_at or row.completed_at,
        attempts=max(1, row.quarantine_attempts or 0),
    )


def _to_claimed(row: BatchCheckpointRow) -> ClaimedPage:
    return ClaimedPage(
        run_id=row.run_id,
        page_id=row.page_id,
        source_file_id=row.source_file_id,
        source_file_name=row.source_file_name,
        source_file_path=row.source_file_path,
        source_page_number=row.source_page_number,
    )
