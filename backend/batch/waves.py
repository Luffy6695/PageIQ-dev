"""Wave management for archive-scale migrations (O-4).

A **wave** is the management unit above a run: a named, tracked set of source blobs
that moves through ``queued -> processing -> review -> packaged -> archived``. A
2M-page backlog is not one giant run — it is a program of waves, each independently
startable, resumable, reconcilable, and archivable.

Why this is a separate module and a separate store from
:class:`~backend.batch.store.CheckpointStore`: the two have genuinely different
lifecycles and access patterns. The checkpoint store is a hot, per-page work queue
written by every worker thread on every page; the wave store is a cold, per-wave
management record read by dashboards and written a handful of times per wave.
Folding waves into the checkpoint store would put dashboard queries on the same
tables as the claim path, which is exactly the contention archive scale cannot
afford.

Three design decisions worth stating:

* **Accounting is stored, not derived** (AC-O4-3/AC-O4-8). ``wave status`` is a
  single-row primary-key read, never an aggregate over millions of
  ``batch_checkpoint`` rows. :meth:`WaveStore.refresh_accounting` recomputes the
  counters when a run reaches a terminal state — the one moment they can change.
* **Transitions are a table, not scattered ``if``\\s** (AC-O4-2). ``_LEGAL`` is the
  single definition of the state machine, so an illegal transition is impossible to
  express and the error message can always name the legal successors.
* **Archiving never deletes evidence** (AC-O4-6). :meth:`WaveStore.archive` reclaims
  bulk artifacts only; the manifest, the reconciliation report, and the audit trail
  are permanently retained, and the wave keeps answering ``status`` afterwards.
"""
from __future__ import annotations

import enum
import logging
from dataclasses import dataclass
from datetime import datetime, timezone

from sqlalchemy import func, select
from sqlalchemy.orm import sessionmaker

from backend.batch.models_db import (
    BATCH_TABLES,
    BatchCheckpointRow,
    BatchRunRow,
    WaveBlobRow,
    WaveRow,
)
from backend.batch.store import PageStatus
from backend.db import (
    Base,
    SessionLocal,
    build_engine,
    engine as _global_engine,
    is_sqlite_engine,
    resolve_store_url,
)

logger = logging.getLogger(__name__)


class WaveStatus(str, enum.Enum):
    """The wave lifecycle (O-4 AC-O4-2)."""

    QUEUED = "queued"
    PROCESSING = "processing"
    REVIEW = "review"
    PACKAGED = "packaged"
    ARCHIVED = "archived"


#: The **single** definition of the state machine. Every transition check reads this
#: map, so there is exactly one place that decides what is legal and one place to
#: change when the lifecycle grows. ``ARCHIVED`` is terminal by design: reopening an
#: archived wave would mean re-materialising artifacts that were deliberately
#: reclaimed, which is a new wave, not a state change.
_LEGAL: dict[WaveStatus, frozenset[WaveStatus]] = {
    WaveStatus.QUEUED: frozenset({WaveStatus.PROCESSING}),
    WaveStatus.PROCESSING: frozenset({WaveStatus.REVIEW, WaveStatus.PACKAGED}),
    WaveStatus.REVIEW: frozenset({WaveStatus.PACKAGED, WaveStatus.PROCESSING}),
    WaveStatus.PACKAGED: frozenset({WaveStatus.ARCHIVED}),
    WaveStatus.ARCHIVED: frozenset(),
}


class WaveError(Exception):
    """A wave operation was refused (unknown wave, illegal transition, empty input)."""


@dataclass(frozen=True)
class WaveBlob:
    """One source blob enrolled in a wave."""

    wave_id: str
    source_file_id: str
    source_file_name: str
    source_file_path: str
    page_count: int
    status: str


@dataclass(frozen=True)
class WaveState:
    """A ``waves`` row read back from the store — the whole operator-facing view."""

    wave_id: str
    name: str
    status: str
    source_dir: str | None
    created_by: str | None
    created_at: str | None
    started_at: str | None
    completed_at: str | None
    archived_at: str | None
    # The four accounting buckets PARTITION the wave's pages — they never overlap:
    #   done        = finished, needs nothing further
    #   in_review   = finished, awaiting a human decision
    #   quarantined = failed (O-5's bucket)
    #   remaining   = not yet terminal (derived below)
    pages_total: int
    pages_done: int
    pages_in_review: int
    pages_quarantined: int
    pages_packaged: int
    elapsed_seconds: float | None
    pages_per_hour: float | None
    archived_bytes: int

    @property
    def pages_remaining(self) -> int:
        """Pages not yet in a terminal or review state.

        Derived rather than stored because it is definitionally the remainder — a
        stored copy could disagree with its own inputs, and the invariant below is
        what the accounting promise rests on.
        """
        return max(
            0,
            self.pages_total
            - self.pages_done
            - self.pages_in_review
            - self.pages_quarantined,
        )

    @property
    def accounting_closes(self) -> bool:
        """AC-O4-3: ``total == done + in_review + quarantined + remaining``, exactly."""
        return (
            self.pages_done
            + self.pages_in_review
            + self.pages_quarantined
            + self.pages_remaining
        ) == self.pages_total

    @property
    def is_terminal(self) -> bool:
        return self.status in (WaveStatus.PACKAGED.value, WaveStatus.ARCHIVED.value)

    def to_dict(self) -> dict:
        """Stable JSON shape shared by ``wave status --json`` and the read API.

        One definition so the CLI and the dashboard can never drift apart — a test
        asserts they match field for field.
        """
        return {
            "wave_id": self.wave_id,
            "name": self.name,
            "status": self.status,
            "source_dir": self.source_dir,
            "created_by": self.created_by,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "archived_at": self.archived_at,
            "accounting": {
                "pages_total": self.pages_total,
                "pages_done": self.pages_done,
                "pages_in_review": self.pages_in_review,
                "pages_quarantined": self.pages_quarantined,
                "pages_packaged": self.pages_packaged,
                "pages_remaining": self.pages_remaining,
                "closes": self.accounting_closes,
            },
            "throughput": {
                "elapsed_seconds": self.elapsed_seconds,
                "pages_per_hour": self.pages_per_hour,
                "projected_completion_seconds": self.projected_completion_seconds,
            },
            "archived_bytes": self.archived_bytes,
        }

    @property
    def projected_completion_seconds(self) -> float | None:
        """Seconds of processing left at the observed rate (AC-O4-4).

        ``None`` when there is nothing left to do or no rate has been observed yet —
        a projection from zero throughput is a division by zero dressed up as
        information.
        """
        remaining = self.pages_remaining
        if remaining <= 0 or not self.pages_per_hour:
            return None
        return round(remaining / self.pages_per_hour * 3600.0, 1)


def _iso(value: datetime) -> str:
    return value.isoformat()


def _now() -> datetime:
    return datetime.now(timezone.utc)


class WaveStore:
    """Durable wave records + the O-4 state machine and accounting.

    Construction mirrors :class:`~backend.batch.store.CheckpointStore`:
    ``WaveStore(path)`` builds a dedicated engine (test isolation);
    ``WaveStore()`` uses the process-wide ``DATABASE_URL`` engine. On SQLite the
    tables are auto-created; on Postgres the schema is Alembic's.
    """

    def __init__(self, path: str | None = None) -> None:
        if path is None:
            self.path = str(_global_engine.url)
            self._Session = SessionLocal
            self._engine = _global_engine
            self._owns_engine = False
        else:
            self.path = str(path)
            self._engine = build_engine(resolve_store_url(path))
            self._Session = sessionmaker(
                bind=self._engine, expire_on_commit=False, future=True
            )
            self._owns_engine = True
        if is_sqlite_engine(self._engine):
            Base.metadata.create_all(self._engine, tables=list(BATCH_TABLES))

    # ------------------------------------------------------------------ create
    def create(
        self,
        wave_id: str,
        name: str,
        *,
        blobs: list[WaveBlob] | None = None,
        source_dir: str | None = None,
        created_by: str | None = None,
        now: datetime | None = None,
    ) -> WaveState:
        """Register a wave in ``queued`` with its blobs and total page count.

        ``pages_total`` is set from the enrolled blobs, so a freshly created wave
        already reports the size of the job — an operator should not have to start a
        run to find out how big it is.
        """
        stamp = _iso(now or _now())
        with self._Session.begin() as s:
            if s.get(WaveRow, wave_id) is not None:
                raise WaveError(f"wave {wave_id!r} already exists")
            total = sum(b.page_count for b in (blobs or []))
            s.add(
                WaveRow(
                    wave_id=wave_id,
                    name=name,
                    status=WaveStatus.QUEUED.value,
                    source_dir=source_dir,
                    created_by=created_by,
                    created_at=stamp,
                    pages_total=total,
                )
            )
            for blob in blobs or []:
                s.add(
                    WaveBlobRow(
                        wave_id=wave_id,
                        source_file_id=blob.source_file_id,
                        source_file_name=blob.source_file_name,
                        source_file_path=blob.source_file_path,
                        page_count=blob.page_count,
                        status=blob.status,
                    )
                )
        return self.get(wave_id)  # type: ignore[return-value]

    # -------------------------------------------------------------------- read
    def get(self, wave_id: str) -> WaveState | None:
        with self._Session() as s:
            row = s.get(WaveRow, wave_id)
            return _to_state(row) if row is not None else None

    def require(self, wave_id: str) -> WaveState:
        """:meth:`get` or raise — the form every command wants."""
        state = self.get(wave_id)
        if state is None:
            raise WaveError(f"unknown wave_id {wave_id!r}")
        return state

    def list_waves(self, *, status: str | None = None, limit: int = 100) -> list[WaveState]:
        """Waves newest-first, optionally filtered by status.

        Reads only the ``waves`` table — never joins to ``batch_checkpoint`` — so a
        list of 500 waves costs 500 rows, not 500 aggregates (AC-O4-8).
        """
        with self._Session() as s:
            stmt = select(WaveRow)
            if status:
                stmt = stmt.where(WaveRow.status == status)
            stmt = stmt.order_by(WaveRow.created_at.desc()).limit(limit)
            return [_to_state(r) for r in s.scalars(stmt)]

    def blobs(self, wave_id: str) -> list[WaveBlob]:
        with self._Session() as s:
            rows = s.scalars(
                select(WaveBlobRow)
                .where(WaveBlobRow.wave_id == wave_id)
                .order_by(WaveBlobRow.source_file_name)
            )
            return [
                WaveBlob(
                    wave_id=r.wave_id,
                    source_file_id=r.source_file_id,
                    source_file_name=r.source_file_name,
                    source_file_path=r.source_file_path,
                    page_count=r.page_count,
                    status=r.status,
                )
                for r in rows
            ]

    def runs(self, wave_id: str) -> list[str]:
        """Run ids belonging to this wave, oldest first."""
        with self._Session() as s:
            return list(
                s.scalars(
                    select(BatchRunRow.run_id)
                    .where(BatchRunRow.wave_id == wave_id)
                    .order_by(BatchRunRow.started_at)
                )
            )

    # ------------------------------------------------------------- transitions
    def transition(
        self,
        wave_id: str,
        target: WaveStatus,
        *,
        now: datetime | None = None,
    ) -> WaveState:
        """Move a wave to ``target``, refusing anything the machine does not allow.

        The refusal names both the current state and the legal successors, because
        "illegal transition" without them is an error an operator cannot act on.
        """
        stamp = _iso(now or _now())
        with self._Session.begin() as s:
            row = s.get(WaveRow, wave_id)
            if row is None:
                raise WaveError(f"unknown wave_id {wave_id!r}")
            current = WaveStatus(row.status)
            if target is current:
                return _to_state(row)  # idempotent: re-asserting a state is a no-op
            allowed = _LEGAL[current]
            if target not in allowed:
                legal = ", ".join(sorted(s_.value for s_ in allowed)) or "(none — terminal)"
                raise WaveError(
                    f"wave {wave_id!r} cannot go {current.value} -> {target.value}; "
                    f"legal from {current.value}: {legal}"
                )
            row.status = target.value
            if target is WaveStatus.PROCESSING and row.started_at is None:
                row.started_at = stamp
            if target is WaveStatus.PACKAGED:
                row.completed_at = stamp
            if target is WaveStatus.ARCHIVED:
                row.archived_at = stamp
            return _to_state(row)

    def attach_run(self, wave_id: str, run_id: str) -> None:
        """Bind an existing run to a wave (sets ``batch_runs.wave_id``)."""
        with self._Session.begin() as s:
            if s.get(WaveRow, wave_id) is None:
                raise WaveError(f"unknown wave_id {wave_id!r}")
            run = s.get(BatchRunRow, run_id)
            if run is None:
                raise WaveError(f"unknown run_id {run_id!r}")
            run.wave_id = wave_id

    # -------------------------------------------------------------- accounting
    def refresh_accounting(
        self, wave_id: str, *, now: datetime | None = None
    ) -> WaveState:
        """Recompute and STORE the wave's page accounting and throughput.

        Called when a run in the wave reaches a terminal state — the only moment the
        numbers can change. Everything downstream (``wave status``, ``wave list``,
        the read API) then reads the stored row, which is what keeps those paths
        constant-work at archive scale (AC-O4-8).
        """
        with self._Session.begin() as s:
            row = s.get(WaveRow, wave_id)
            if row is None:
                raise WaveError(f"unknown wave_id {wave_id!r}")
            run_ids = list(
                s.scalars(select(BatchRunRow.run_id).where(BatchRunRow.wave_id == wave_id))
            )
            if run_ids:
                counts = self._page_counts(s, run_ids)
                enrolled = int(
                    s.scalar(
                        select(func.coalesce(func.sum(WaveBlobRow.page_count), 0)).where(
                            WaveBlobRow.wave_id == wave_id
                        )
                    )
                    or 0
                )
                # A wave's total is the greater of what was enrolled and what has
                # actually been queued: enrolment is the plan, the checkpoint rows
                # are the fact, and the accounting must never report fewer pages
                # than really exist (which would hide work).
                row.pages_total = max(enrolled, counts["queued"])
                row.pages_quarantined = counts["error"]
                # The four buckets must PARTITION the wave's pages, and checkpoint
                # status and review status are different axes: a page can be
                # checkpoint-`done` *and* awaiting a human. Counting it in both
                # would make the accounting sum past the total (it did — caught by
                # the end-to-end identity check on a 37-page wave that reported 67).
                # So `pages_in_review` is carved OUT of the finished pages, and
                # `pages_done` means "finished and needs nothing further", which is
                # also what an operator reads it as.
                in_review = self._count_in_review(s, run_ids)
                row.pages_in_review = min(in_review, counts["done"])
                row.pages_done = max(0, counts["done"] - row.pages_in_review)
                elapsed, pph = self._throughput(s, run_ids)
                row.elapsed_seconds = elapsed
                row.pages_per_hour = pph
            return _to_state(row)

    @staticmethod
    def _page_counts(session, run_ids: list[str]) -> dict[str, int]:
        """``{queued, done, error}`` across every run in the wave — one grouped query."""
        rows = session.execute(
            select(BatchCheckpointRow.status, func.count())
            .where(BatchCheckpointRow.run_id.in_(run_ids))
            .group_by(BatchCheckpointRow.status)
        ).all()
        by_status = {status: int(count) for status, count in rows}
        return {
            "queued": sum(by_status.values()),
            "done": by_status.get(PageStatus.DONE.value, 0),
            "error": by_status.get(PageStatus.ERROR.value, 0),
        }

    @staticmethod
    def _count_in_review(session, run_ids: list[str]) -> int:
        """Pages this wave produced that a human still has to decide.

        Read from the stored classification results rather than re-running the
        router: the review decision was already made and persisted per page, and
        recomputing it here would be a second, divergent definition of "needs
        review".
        """
        from backend.batch.models_db import BatchPageResultRow

        rows = session.scalars(
            select(BatchPageResultRow.record_json).where(
                BatchPageResultRow.run_id.in_(run_ids)
            )
        )
        import json

        return sum(
            1
            for raw in rows
            if _safe_review_status(json.loads(raw)) == "needs_review"
        )

    @staticmethod
    def _throughput(session, run_ids: list[str]) -> tuple[float | None, float | None]:
        """Wave-level elapsed + pages/hour, aggregated across the wave's runs.

        Summing each run's own duration (rather than wall-clock between the first
        start and the last finish) is the honest number for waves whose runs are
        sequential *or* concurrent: it measures processing time actually spent, so a
        wave that sat idle overnight between runs does not report a collapsed rate.
        """
        rows = session.execute(
            select(
                func.coalesce(func.sum(BatchRunRow.duration_seconds), 0.0),
                func.coalesce(func.sum(BatchRunRow.total_pages), 0),
            ).where(BatchRunRow.run_id.in_(run_ids))
        ).one()
        elapsed = float(rows[0] or 0.0)
        pages = int(rows[1] or 0)
        if elapsed <= 0.0 or pages <= 0:
            return (elapsed or None), None
        return round(elapsed, 3), round(pages / elapsed * 3600.0, 1)

    def set_packaged_pages(self, wave_id: str, pages_packaged: int) -> WaveState:
        """Record how many pages the wave's delivery package contains."""
        with self._Session.begin() as s:
            row = s.get(WaveRow, wave_id)
            if row is None:
                raise WaveError(f"unknown wave_id {wave_id!r}")
            row.pages_packaged = int(pages_packaged)
            return _to_state(row)

    def record_archived(self, wave_id: str, *, reclaimed_bytes: int) -> WaveState:
        with self._Session.begin() as s:
            row = s.get(WaveRow, wave_id)
            if row is None:
                raise WaveError(f"unknown wave_id {wave_id!r}")
            row.archived_bytes = int(reclaimed_bytes)
            return _to_state(row)

    def close(self) -> None:
        if self._owns_engine:
            self._engine.dispose()


def _safe_review_status(record: dict) -> str:
    value = record.get("review_status")
    return value if isinstance(value, str) else ""


def _to_state(row: WaveRow) -> WaveState:
    return WaveState(
        wave_id=row.wave_id,
        name=row.name,
        status=row.status,
        source_dir=row.source_dir,
        created_by=row.created_by,
        created_at=row.created_at,
        started_at=row.started_at,
        completed_at=row.completed_at,
        archived_at=row.archived_at,
        pages_total=row.pages_total,
        pages_done=row.pages_done,
        pages_in_review=row.pages_in_review,
        pages_quarantined=row.pages_quarantined,
        pages_packaged=row.pages_packaged,
        elapsed_seconds=row.elapsed_seconds,
        pages_per_hour=row.pages_per_hour,
        archived_bytes=row.archived_bytes,
    )
