"""Coordinator + worker pool for parallel batch processing (K-1), with
checkpoint/resume at archive scale (O-2) and page quarantine + bulk retry (O-5).

The coordinator loads a run's pages into the checkpoint table, spins up
``BATCH_WORKER_COUNT`` worker threads that each pull-claim-process pages from the
durable queue, and reports throughput (pages/hour) at the end. It is the single
place that ties the store, the config, and the per-page processor together.

**Resume lives here and only here.** O-2 supersedes the pilot K-1 story for resume
behavior, and :meth:`BatchCoordinator.resume` is the one implementation — reached
from one command (``docsort-batch resume``). There is no second/parallel resume path
to fall out of sync with it; see ``tests/test_o2_checkpoint_resume.py`` for the
regression that keeps it that way.

Concurrency model (05 §Technical Design):

    Coordinator: enqueue pages, manage run state, reclaim stale workers, metrics.
    Workers (N threads): claim a pending page atomically, classify, write result.

**One bad page never stops a wave** (O-5). A page-level failure is quarantined with
a categorised reason and the pool keeps claiming: the run still reaches
``completed``, the failed pages stay listed and countable, and
:meth:`BatchCoordinator.retry_quarantined` puts a selected (or every) quarantined
page back into the *same* queue the first attempt came from. A retry is therefore
not a second pipeline — it is the ordinary claim/process loop over rows that were
moved back to ``pending``, which is why a retried page behaves identically to a
first-attempt page (O-5 §4).

Threads (not processes) are used deliberately: the per-page work is I/O- and
extension-bound (pdfplumber / Tesseract / optional torch all release the GIL
during their heavy calls), the classifier + OCR engines are built once and shared
read-only, and the checkpoint store's atomic claim is the synchronization point —
so threads give the throughput win without the cost of pickling models to
subprocesses. Single-worker mode (``BATCH_WORKER_COUNT=1``) runs the identical
claim/process loop on one thread, so its output matches sequential execution
exactly (AC7).
"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from backend.batch.artifacts import PageTextSidecar
from backend.batch.audit import (
    classified_row,
    export_run_chain,
    run_scope,
    verify_run_chain,
)
from backend.batch.config import BatchConfig, load_batch_config
from backend.auth.actor import SYSTEM_ACTOR
from backend.batch.quarantine import FailureRecord, failure_record
from backend.batch.store import (
    RESUMABLE_STATUSES,
    CheckpointStore,
    CheckpointStoreError,
    ClaimedPage,
    QuarantinedPage,
    RunProgress,
    RunStatus,
    page_id_of,
)
from backend.batch.worker import PageProcessor
from backend.config import Settings, Taxonomy
from backend.ingest import ErrorManifest, FolderScanner, PDFPageStreamer
from backend.models import PageHandle
from backend.observability import (
    correlation_scope,
    log_event,
    observe_page,
    record_error,
    set_queue_depth,
    set_worker_state,
)
from backend.observability import context as log_context
from backend.observability.metrics import adjust_workers, record_run, set_run_throughput

logger = logging.getLogger(__name__)


@dataclass
class RunSummary:
    """The outcome of a completed (or interrupted) batch run."""

    run_id: str
    batch_id: str
    status: str
    total_pages: int
    done: int
    # O-5: pages quarantined with a failure reason (the pilot's `error` count —
    # renamed, not duplicated, because a failed page now has exactly one state).
    quarantined: int
    remaining: int
    worker_count: int
    duration_seconds: float
    pages_per_hour: float
    reused: int  # pages skipped via idempotency (already classified)
    outputs: dict[str, Path]
    # Quarantined pages grouped by failure category, so the one-line summary can say
    # *why* pages are held rather than only how many.
    quarantine_reasons: dict[str, int] = field(default_factory=dict)
    # S-4 AC3: the run's hash chain, recomputed end-to-end at finalize — the same
    # fact `docsort run` reports as PipelineResult.audit_chain_verified. Defaults
    # False so a run that never got as far as verifying never *looks* verified.
    audit_chain_verified: bool = False

    def summary(self) -> str:
        return (
            f"run {self.run_id}: {self.done}/{self.total_pages} done "
            f"({self.quarantined} quarantined, {self.remaining} remaining) "
            f"across {self.worker_count} worker(s) in {self.duration_seconds:.1f}s "
            f"= {self.pages_per_hour:.0f} pages/hour "
            f"[{self.reused} reused via idempotency] "
            f"chain_verified={self.audit_chain_verified}"
        )


class BatchCoordinator:
    """Drive a batch run across a pool of parallel workers (K-1)."""

    def __init__(
        self,
        store: CheckpointStore,
        *,
        config: BatchConfig | None = None,
        settings: Settings | None = None,
        taxonomy: Taxonomy | None = None,
        processor: PageProcessor | None = None,
    ) -> None:
        self.store = store
        self.config = config or load_batch_config()
        # Built lazily on first run() if not injected — construction loads models,
        # which a `status`-only caller must not pay for.
        self._settings = settings
        self._taxonomy = taxonomy
        self._processor = processor
        self._reused = 0
        self._reused_lock = threading.Lock()
        # O-5: ONE audit writer per run, shared by the pool. Opening a connection per
        # quarantined page would add a SQLite connect to every failure at archive
        # scale; AuditWriter serializes its own appends, so sharing is safe.
        self._audit_lock = threading.Lock()
        self._audit_writer = None
        self._audit_unavailable = False

    # --------------------------------------------------------------- lifecycle
    def start(
        self,
        run_id: str,
        input_dir: Path | str,
        *,
        batch_id: str | None = None,
        wave_id: str | None = None,
        run_timestamp: datetime | None = None,
    ) -> RunSummary:
        """Start a fresh run over ``input_dir`` and process it to completion (AC1).

        Enqueues every page of every readable PDF under ``input_dir`` as ``pending``,
        then runs the worker pool. Rejects an already-active run_id (error-handling:
        "run already active") — a killed run must be resumed, not restarted.

        ``wave_id`` (O-4) is stored on the run row at creation, so a run killed
        mid-flight is still attributable to its wave and the wave's page accounting
        reflects the work it actually did. ``None`` = a wave-less run (AC-O4-9).
        """
        input_dir = Path(input_dir)
        if not input_dir.is_dir():
            raise FileNotFoundError(f"Input directory not found: {input_dir}")

        existing = self.store.get_run(run_id)
        if existing is not None and existing.status == RunStatus.RUNNING.value:
            raise CheckpointStoreError(
                f"run {run_id!r} is already active (status=running); "
                "wait for it or mark it interrupted before resuming"
            )
        batch_id = batch_id or str(input_dir)
        self.store.create_run(
            run_id,
            batch_id,
            worker_count=self.config.worker_count,
            input_dir=str(input_dir),
            wave_id=wave_id,
        )

        pages, scan_errors = self._scan_pages(input_dir)
        # C1 / S-4: unreadable PDFs are reported, never lost. The scan already built
        # this manifest and used to throw it away — which meant a corrupt blob in a
        # 2M-page archive left nothing behind but a log line that had long since
        # rotated. Written before any page is processed, so the record exists even if
        # the run is killed immediately.
        self._write_error_manifest(run_id, scan_errors)
        inserted = self.store.enqueue_pages(run_id, pages)
        # input_dir is omitted: an on-prem archive path routinely embeds member
        # names or case numbers, and run_id identifies the run just as precisely.
        log_event(logger, logging.INFO, "batch.enqueued", run_id=run_id,
                  pages=inserted, worker_count=self.config.worker_count)
        return self._run(run_id, run_timestamp=run_timestamp)

    def resume(
        self,
        run_id: str,
        *,
        actor: str | None = None,
        run_timestamp: datetime | None = None,
    ) -> RunSummary:
        """Resume an interrupted run from its last checkpoint (O-2).

        The single resume path for the product — O-2 supersedes the pilot K-1 story
        for this behavior, and there is exactly one implementation of it (this
        method), reached from exactly one command (``docsort-batch resume``).

        Guarantees, in order:

        1. **The target is valid** (O-2 Task 3 / TC-O2-06). An unknown, already
           ``running``, or already ``completed`` run is rejected with an explanatory
           error and *nothing is mutated* — resume never "succeeds" by doing nothing.
        2. **Nothing finished is redone** (TC-O2-03). Pages already ``done`` or
           ``error`` are terminal and left untouched; only pages left ``processing``
           by a killed worker are unclaimed and made claimable again. Identity is by
           content hash throughout (:func:`backend.models.page_id_of`), so a page is
           recognized as finished regardless of its position in any scan order
           (TC-O2-04).
        3. **The resume is attributable** (TC-O2-07). Provenance is stamped on the run
           row and a ``run_resumed`` entry is appended to the run's hash-chained audit
           log, recording actor, timestamp, run id, and the checkpoint position
           resumed from — captured *before* any work starts, so the recorded position
           is the one actually resumed from rather than a later one.

        ``actor`` is who/what triggered this resume; ``None`` records the system
        actor (see :mod:`backend.auth.actor`). The run keeps its existing ``run_id``,
        so its history and audit trail stay continuous across the interruption.
        """
        run = self.store.get_run(run_id)
        if run is None:
            raise CheckpointStoreError(
                f"unknown run_id {run_id!r} — nothing to resume "
                "(start it first with `start`)"
            )
        if run.status == RunStatus.RUNNING.value:
            raise CheckpointStoreError(
                f"run {run_id!r} is marked running — another process may be working "
                "on it. If a previous process crashed, mark it interrupted first "
                f"(`docsort-batch interrupt --run-id {run_id}`); status is only set "
                "to a terminal value on clean exit."
            )
        if run.status == RunStatus.COMPLETED.value:
            raise CheckpointStoreError(
                f"run {run_id!r} is already completed "
                f"({run.total_pages} page(s)) — there is nothing to resume. "
                "Start a new run to reprocess this input."
            )
        if run.status not in RESUMABLE_STATUSES:  # pragma: no cover - defensive
            raise CheckpointStoreError(
                f"run {run_id!r} has status {run.status!r}, which is not resumable "
                f"(resumable: {', '.join(sorted(RESUMABLE_STATUSES))})"
            )

        # Snapshot the position BEFORE unclaiming abandoned pages, so the audited
        # "resumed from" is the settled work at the moment of the operator's decision.
        checkpoint_position = self.store.checkpoint_position(run_id)
        resume_count = self.store.record_resume(run_id, actor=actor or SYSTEM_ACTOR)
        self._audit_resume(
            run_id,
            actor=actor or SYSTEM_ACTOR,
            checkpoint_position=checkpoint_position,
            resume_count=resume_count,
        )

        reset = self.store.reset_processing_to_pending(run_id)
        if reset:
            log_event(logger, logging.INFO, "batch.resume.reset_abandoned",
                      run_id=run_id, pages=reset)
        # Actor is intentionally absent: attribution lives in the audit log (S-1).
        log_event(logger, logging.INFO, "batch.resume.start", run_id=run_id,
                  checkpoint_position=checkpoint_position, resume_count=resume_count,
                  remaining=self.store.remaining_count(run_id))
        return self._run(run_id, run_timestamp=run_timestamp)

    def _audit_scope(self, run_id: str) -> str:
        """This run's audit chain key — derived from its output directory (S-3/S-4).

        The same derivation the sequential pipeline uses, so a run resumed after an
        interruption keeps appending to one chain and a batch run's trail is
        queryable exactly like a sequential run's.
        """
        return run_scope(self.config.run_output_dir(run_id))

    def _audit_resume(
        self,
        run_id: str,
        *,
        actor: str,
        checkpoint_position: int,
        resume_count: int,
    ) -> None:
        """Append the ``run_resumed`` entry to this run's audit log (O-2 Task 4)."""
        from backend.batch.audit import record_resume

        record_resume(
            self.config.run_output_dir(run_id),
            run_id,
            actor=actor,
            checkpoint_position=checkpoint_position,
            resume_count=resume_count,
            store=self.store,
        )

    def quarantined(self, run_id: str) -> list[QuarantinedPage]:
        """The run's quarantine list — which pages failed, why, and how often (O-5 Task 2)."""
        if self.store.get_run(run_id) is None:
            raise CheckpointStoreError(f"unknown run_id {run_id!r}")
        return self.store.quarantined_pages(run_id)

    def retry_quarantined(
        self,
        run_id: str,
        *,
        page_ids: list[str] | None = None,
        actor: str | None = None,
        run_timestamp: datetime | None = None,
    ) -> RunSummary:
        """Retry quarantined pages of a run — all of them, or a selected subset (O-5 Task 3).

        ``page_ids=None`` retries every quarantined page (TC-O5-03); a list retries
        exactly those and leaves the rest quarantined (TC-O5-04). One call, any
        number of pages: an operator never has to re-run a whole batch to reprocess a
        handful of failures, and never has to retry them one at a time.

        Retry is **the ordinary pipeline, re-entered** (O-5 §4): the selected pages go
        back to ``pending`` and the same worker pool claims them through the same
        extract/classify/tag/route path a first-attempt page takes. There is no
        retry-specific processing implementation to drift out of step with the real
        one. Consequently:

        * a page that succeeds leaves quarantine and flows on through the rest of the
          pipeline exactly like any other page (TC-O5-05);
        * a page that fails again is quarantined again with an incremented attempt
          count and its newest reason — never silently dropped after one try
          (TC-O5-06).

        Guarantees before any state changes, mirroring :meth:`resume`: an unknown run
        is rejected; a ``running`` run is rejected (another process may hold it); a
        run with nothing quarantined is rejected rather than reported as a successful
        no-op; and a selection naming a page that is not quarantined here is rejected
        whole, so a partially-valid selection never retries "the good half" silently.
        """
        run = self.store.get_run(run_id)
        if run is None:
            raise CheckpointStoreError(
                f"unknown run_id {run_id!r} — nothing to retry "
                "(check the run id with `status`)"
            )
        if run.status == RunStatus.RUNNING.value:
            raise CheckpointStoreError(
                f"run {run_id!r} is marked running — another process may be working "
                "on it. Wait for it to finish, or mark it interrupted first "
                f"(`docsort-batch interrupt --run-id {run_id}`), before retrying."
            )
        # Snapshot the quarantine records BEFORE requeueing: once a page is back to
        # `pending` its prior reason is history, and the audit entry has to say what
        # was being retried, not merely that something was.
        before = {q.page_id: q for q in self.store.quarantined_pages(run_id)}
        if not before:
            raise CheckpointStoreError(
                f"run {run_id!r} has no quarantined pages — there is nothing to "
                "retry."
            )

        # The store validates the selection and requeues atomically, so an invalid
        # target leaves every page exactly where it was.
        requeued = self.store.requeue_quarantined(run_id, page_ids)
        self._audit_retries(run_id, [before[pid] for pid in requeued], actor=actor or SYSTEM_ACTOR)
        # Actor is intentionally absent from the operational log: attribution lives in
        # the audit log (S-1).
        log_event(logger, logging.INFO, "batch.retry.start", run_id=run_id,
                  pages=len(requeued), remaining=len(before) - len(requeued))
        return self._run(run_id, run_timestamp=run_timestamp)

    def _audit_retries(
        self, run_id: str, pages: list[QuarantinedPage], *, actor: str
    ) -> None:
        """Append one ``page_retried`` audit entry per retried page (O-5 Task 5)."""
        from backend.batch.audit import record_retries

        record_retries(
            self.config.run_output_dir(run_id),
            run_id,
            [(q.source_file_id, q.source_page_number, q.reason, q.attempts) for q in pages],
            actor=actor,
            store=self.store,
        )

    def mark_interrupted(self, run_id: str) -> None:
        """Explicitly mark a run ``interrupted`` to unlock resume (K-1 scope)."""
        run = self.store.get_run(run_id)
        if run is None:
            raise CheckpointStoreError(f"unknown run_id {run_id!r}")
        self.store.set_run_status(run_id, RunStatus.INTERRUPTED)
        log_event(logger, logging.INFO, "batch.marked_interrupted", run_id=run_id)

    def status(self, run_id: str) -> RunProgress:
        """Aggregate progress for the ``status`` command (AC5)."""
        return self.store.progress(run_id)

    # ----------------------------------------------------------------- engine
    def _run(self, run_id: str, *, run_timestamp: datetime | None) -> RunSummary:
        """Shared start/resume execution: run the worker pool to completion.

        S-1: the run's correlation scope is opened here — the coordinator is the
        orchestration layer for a batch — and every worker thread adopts it (see
        :meth:`_worker_loop`), so all N workers' lines share one id.
        """
        with correlation_scope(prefix="batch") as correlation_id:
            return self._run_pool(run_id, run_timestamp, correlation_id)

    def _run_pool(
        self, run_id: str, run_timestamp: datetime | None, correlation_id: str
    ) -> RunSummary:
        self.store.mark_running(run_id, worker_count=self.config.worker_count)
        run_ts = run_timestamp or datetime.now(timezone.utc)
        started = time.monotonic()
        self._reused = 0

        processor = self._ensure_processor()
        stop_stale = threading.Event()
        # Snapshot the logging context for the threads below: a bare
        # threading.Thread starts with a FRESH contextvar context, so without
        # this every worker line would be emitted with a null correlation id.
        parent_context = log_context.capture()
        stale_thread = threading.Thread(
            target=self._stale_reclaim_loop,
            args=(run_id, stop_stale, parent_context),
            name=f"batch-stale-{run_id[:8]}",
            daemon=True,
        )
        stale_thread.start()

        # All workers start idle and move to active while holding a page, so
        # pageiq_workers{state=...} sums to the configured pool size throughout.
        set_worker_state(active=0, idle=self.config.worker_count, failed=0)
        set_queue_depth(self.store.remaining_count(run_id), queue="batch")
        log_event(logger, logging.INFO, "batch.run.start", run_id=run_id,
                  worker_count=self.config.worker_count,
                  queue_depth=self.store.remaining_count(run_id))

        # S-4: the E-2 page-text sidecar, opened for the whole pool and shared by
        # every worker (its appends are serialized internally). Opened in append mode
        # so a resume adds to what the interrupted attempt already recorded.
        from backend.orchestrator import PAGE_TEXT_JSONL

        run_out_dir = self.config.run_output_dir(run_id)
        run_out_dir.mkdir(parents=True, exist_ok=True)
        sidecar = PageTextSidecar(run_out_dir / PAGE_TEXT_JSONL)

        workers: list[threading.Thread] = []
        errors: list[BaseException] = []
        try:
            for i in range(self.config.worker_count):
                t = threading.Thread(
                    target=self._worker_loop,
                    args=(run_id, f"w{i}", processor, run_ts, errors, parent_context,
                          sidecar),
                    name=f"batch-worker-{i}",
                )
                t.start()
                workers.append(t)
            for t in workers:
                t.join()
        finally:
            sidecar.close()
            stop_stale.set()
            stale_thread.join(timeout=5.0)
            # The pool is gone; leaving stale gauges up would show phantom workers
            # on the dashboard until the next run.
            set_worker_state(active=0, idle=0, failed=len(errors))
            # Every worker that could write a quarantine entry has joined, so the
            # shared writer has no remaining users.
            self._close_run_audit()

        if errors:
            # A worker died on something other than a per-page classifier error
            # (those are caught and checkpointed). Surface it — the run did not
            # finish cleanly. The checkpoint is durable, so a resume can continue.
            # O-2: this is FAILED, not INTERRUPTED — an operator reading run history
            # should be able to tell "someone stopped this" from "this broke". Both
            # are resumable; only the diagnosis differs.
            self.store.set_run_status(run_id, RunStatus.FAILED)
            record_run("failed")
            log_event(logger, logging.ERROR, "batch.run.failed", run_id=run_id,
                      error_type=type(errors[0]).__name__, worker_count=len(errors))
            raise errors[0]

        duration = time.monotonic() - started
        return self._finalize(run_id, run_ts, duration)

    def _worker_loop(
        self,
        run_id: str,
        worker_id: str,
        processor: PageProcessor,
        run_ts: datetime,
        errors: list[BaseException],
        parent_context: log_context.LogContext | None = None,
        sidecar: PageTextSidecar | None = None,
    ) -> None:
        """Claim-process-checkpoint until no pending page remains.

        ``parent_context`` carries the coordinator's correlation id across the
        thread boundary — contextvars are not inherited by ``threading.Thread``,
        so without it this worker's lines would be orphaned from the run.
        """
        if parent_context is not None:
            log_context.restore(parent_context)
        try:
            while True:
                claimed = self.store.claim_next_page(run_id, worker_id)
                if claimed is None:
                    return  # queue drained
                adjust_workers(active=1, idle=-1)
                try:
                    self._process_claimed(
                        run_id, claimed, processor, run_ts, worker_id, sidecar
                    )
                finally:
                    adjust_workers(active=-1, idle=1)
                    set_queue_depth(self.store.remaining_count(run_id), queue="batch")
        except BaseException as exc:  # noqa: BLE001 — propagate to coordinator
            record_error("unexpected")
            log_event(logger, logging.ERROR, "batch.worker.crashed", run_id=run_id,
                      worker_id=worker_id, error_type=type(exc).__name__, exc_info=True)
            errors.append(exc)

    def _process_claimed(
        self,
        run_id: str,
        claimed: ClaimedPage,
        processor: PageProcessor,
        run_ts: datetime,
        worker_id: str = "",
        sidecar: PageTextSidecar | None = None,
    ) -> None:
        """Idempotency check, then classify + persist, then checkpoint (AC1/AC3)."""
        # F-3 idempotency: a page already classified (this or a prior run) is marked
        # done immediately, WITHOUT re-running the classifier (AC3).
        existing = self.store.existing_result(claimed.page_id)
        if existing is not None:
            self.store.mark_done(
                run_id,
                claimed.page_id,
                checkpoint_interval=self.config.checkpoint_interval,
            )
            with self._reused_lock:
                self._reused += 1
            log_event(logger, logging.DEBUG, "batch.page.reused",
                      run_id=run_id, page_id=claimed.page_id, worker_id=worker_id)
            return

        handle = PageHandle(
            source_file_id=claimed.source_file_id,
            source_file_name=claimed.source_file_name,
            source_page_number=claimed.source_page_number,
            source_file_path=claimed.source_file_path,
        )
        page_started = time.monotonic()
        try:
            # The text sidecar line is written from inside process() — i.e. BEFORE the
            # commit below. Deliberate: a duplicate line (a page reprocessed after an
            # interruption) collapses harmlessly when load_page_texts builds its dict,
            # whereas writing after the commit would let a crash leave a committed
            # page with no recoverable text at all.
            record = processor.process(
                handle,
                classified_at=run_ts,
                text_sink=sidecar.write if sidecar is not None else None,
            )
        except Exception as exc:  # noqa: BLE001 — one bad page must not abort the batch
            # O-5 Task 1: a failure at ANY stage (extract/classify/tag/route, incl.
            # RecordValidationError) quarantines this ONE page with a categorised
            # reason and the stage that raised it — then the loop claims the next
            # page. The wave is unaffected (TC-O5-02) and the page is retryable
            # rather than lost. `failure_record` also handles an exception that
            # arrives without stage attribution, so a page can never be quarantined
            # without a reason.
            failure = failure_record(exc)
            attempt = self.store.quarantine_page(
                run_id,
                claimed.page_id,
                failure,
                checkpoint_interval=self.config.checkpoint_interval,
            )
            self._audit_quarantine(run_id, claimed, failure, attempt)
            record_error("page")
            observe_page("batch", outcome="quarantined",
                         duration_seconds=time.monotonic() - page_started)
            # The stage, category, and exception TYPE — never the message: a
            # classifier/extract error can quote the page text it choked on, and the
            # checkpoint row already holds the full detail for an operator who needs it.
            log_event(logger, logging.WARNING, "batch.page.quarantined", run_id=run_id,
                      page_id=claimed.page_id, worker_id=worker_id,
                      stage=failure.stage.value, reason=failure.reason.value,
                      attempts=attempt, error_type=type(exc).__name__)
            return
        observe_page("batch", duration_seconds=time.monotonic() - page_started)

        # O-2 Task 1 + S-4: the result, the "this page is done" checkpoint, AND the
        # page's `classified` audit entry commit in ONE transaction. A crash cannot
        # land one without the others, so the checkpoint never claims progress whose
        # result was lost, and no page is ever recorded as processed without its
        # audit entry (nor the reverse).
        self.store.commit_page_result(
            run_id,
            claimed.page_id,
            source_file_id=record.source_file_id,
            source_page_number=record.source_page_number,
            predicted_type=record.document_type,
            document_family=record.document_family,
            classification_confidence=record.classification_confidence,
            record_json=record.model_dump_json(),
            classified_at=record.classified_at.isoformat() if record.classified_at else None,
            classifier_version=record.classifier_version,
            checkpoint_interval=self.config.checkpoint_interval,
            audit_scope=self._audit_scope(run_id),
            audit_row=classified_row(record, classified_at=run_ts),
        )

    # ------------------------------------------------------------ audit (O-5)
    def _audit_quarantine(
        self,
        run_id: str,
        claimed: ClaimedPage,
        failure: FailureRecord,
        attempt: int,
    ) -> None:
        """Append the ``page_quarantined`` entry for a failed page (O-5 Task 5).

        The actor is the system: no human decided to quarantine this page, the
        pipeline did (an operator's decision — the retry — is audited separately,
        with their identity). Best-effort throughout: the page is already durably
        quarantined, so a failed audit write must not turn one bad page into a
        crashed worker.
        """
        from backend.batch.audit import record_quarantine

        writer = self._run_audit(run_id)
        if writer is None:
            return
        record_quarantine(
            writer,
            run_id,
            source_file_id=claimed.source_file_id,
            source_page_number=claimed.source_page_number,
            failure=failure,
            attempt=attempt,
            actor=SYSTEM_ACTOR,
        )

    def _run_audit(self, run_id: str):
        """The run's shared audit writer, opened on first use (``None`` if unopenable).

        Lazy so a run with no failures never creates an ``audit.db`` it has nothing
        to write to. ``_audit_unavailable`` latches a failed open so a broken audit
        path costs one logged error rather than one per page.
        """
        from backend.batch.audit import run_audit_writer

        with self._audit_lock:
            if self._audit_writer is not None or self._audit_unavailable:
                return self._audit_writer
            try:
                self._audit_writer = run_audit_writer(
                    self.config.run_output_dir(run_id), self.store
                )
            except Exception as exc:  # noqa: BLE001 — never fail a run on its own log
                self._audit_unavailable = True
                log_event(logger, logging.ERROR, "batch.audit.open_failed",
                          run_id=run_id, error_type=type(exc).__name__, exc_info=True)
            return self._audit_writer

    def _close_run_audit(self) -> None:
        """Release the run's audit writer (called when the pool stops)."""
        with self._audit_lock:
            writer, self._audit_writer = self._audit_writer, None
            self._audit_unavailable = False
        if writer is not None:
            writer.close()

    def _stale_reclaim_loop(
        self,
        run_id: str,
        stop: threading.Event,
        parent_context: log_context.LogContext | None = None,
    ) -> None:
        """Periodically reclaim pages abandoned by dead workers (AC4).

        Runs while the pool is active. The check interval is a fraction of the
        timeout so a stale page is picked up promptly without busy-spinning.
        """
        if parent_context is not None:
            log_context.restore(parent_context)
        interval = max(1.0, self.config.worker_timeout_seconds / 5.0)
        while not stop.wait(interval):
            try:
                reclaimed = self.store.reclaim_stale(
                    run_id, self.config.worker_timeout_seconds
                )
                if reclaimed:
                    log_event(logger, logging.INFO, "batch.stale.reclaimed",
                              run_id=run_id, pages=reclaimed)
            except Exception as exc:  # noqa: BLE001 — never let the monitor kill the run
                log_event(logger, logging.ERROR, "batch.stale.check_failed",
                          run_id=run_id, error_type=type(exc).__name__, exc_info=True)

    def _finalize(
        self, run_id: str, run_ts: datetime, duration: float
    ) -> RunSummary:
        """Compute metrics, mark completed, and write the run's page_records.jsonl."""
        # Settle the checkpoint marker before reporting: with a checkpoint_interval > 1
        # the marker may sit on the last interval boundary rather than the true count.
        self.store.sync_checkpoint_marker(run_id)
        progress = self.store.progress(run_id)
        # AC6: a run whose pages are all done or quarantined is completed — a
        # quarantined page is settled work, so one bad page never leaves a wave
        # perpetually unfinished (O-5 Task 1).
        if progress.remaining_terminal():
            self.store.set_run_status(run_id, RunStatus.COMPLETED)
            final_status = RunStatus.COMPLETED.value
        else:
            self.store.set_run_status(run_id, RunStatus.INTERRUPTED)
            final_status = RunStatus.INTERRUPTED.value

        # AC10: pages/hour computed from pages actually processed this run window.
        processed = progress.done + progress.quarantined
        pages_per_hour = (processed / duration * 3600.0) if duration > 0 else 0.0
        self.store.record_metrics(
            run_id,
            total_pages=progress.total,
            duration_seconds=duration,
            pages_per_hour=pages_per_hour,
        )

        outputs = self._write_outputs(run_id)
        # S-4 AC3: recompute the chain end-to-end and export the portable copy, so a
        # batch run reports chain_verified and hands over an audit.db exactly as the
        # sequential path does. Verification comes FIRST: an export of a chain we
        # have not verified would look like evidence without being it.
        run_out_dir = self.config.run_output_dir(run_id)
        chain_verified = verify_run_chain(run_out_dir, self.store)
        outputs["audit_db"] = export_run_chain(run_out_dir, self.store)

        remaining = progress.pending + progress.processing
        summary = RunSummary(
            run_id=run_id,
            batch_id=(self.store.get_run(run_id).batch_id if self.store.get_run(run_id) else ""),
            status=final_status,
            total_pages=progress.total,
            done=progress.done,
            quarantined=progress.quarantined,
            remaining=remaining,
            worker_count=progress.worker_count,
            duration_seconds=duration,
            pages_per_hour=pages_per_hour,
            reused=self._reused,
            outputs=outputs,
            quarantine_reasons=progress.quarantine_reasons,
            audit_chain_verified=chain_verified,
        )
        record_run(final_status)
        set_run_throughput(pages_per_hour)
        set_queue_depth(remaining, queue="batch")
        log_event(logger, logging.INFO, "batch.run.done", run_id=run_id,
                  status=final_status, pages_total=progress.total, done=progress.done,
                  quarantined=progress.quarantined, remaining=remaining,
                  reused=self._reused,
                  worker_count=progress.worker_count,
                  duration_seconds=round(duration, 3),
                  pages_per_hour=round(pages_per_hour, 1),
                  chain_verified=chain_verified)
        return summary

    def _write_outputs(self, run_id: str) -> dict[str, Path]:
        """Rebuild the standard page_records outputs + the reconciliation report.

        Emits ``page_records.jsonl`` (+ CSV/rollup/queue via the shared
        orchestrator helper) under ``<BATCH_RUN_DIR>/<run_id>`` so a batch run's
        output is a drop-in for the rest of the pipeline (review, package, score).
        Quarantined pages produced no record, so they are absent from those files —
        which is precisely why the reconciliation report below has to name them.

        S-4: also writes the E-1 original snapshot, so the two paths produce the same
        artifact set. The E-2 page-text sidecar is written incrementally during the
        run instead (see :class:`~backend.batch.artifacts.PageTextSidecar`) — page
        text is not persisted, so it cannot be rebuilt here.
        """
        from backend.export import JSONLExporter
        from backend.orchestrator import (
            INGEST_ERRORS_JSON,
            PAGE_RECORDS_ORIGINAL_JSONL,
            PAGE_TEXT_JSONL,
            write_record_outputs,
        )
        from backend.batch.worker import record_from_json

        out_dir = self.config.run_output_dir(run_id)
        out_dir.mkdir(parents=True, exist_ok=True)
        record_lines = self.store.results_for_run(run_id)
        records = [record_from_json(line) for line in record_lines]
        settings = self._ensure_settings()
        outputs = write_record_outputs(records, out_dir, settings.output.formats)
        outputs["reconciliation"] = self._write_reconciliation(run_id, out_dir, records)

        # E-1 reset: the as-classified snapshot a reviewer can be restored to.
        # Rewritten from the store on every finalize (including after a resume), which
        # is safe *because* it comes from the store: batch_page_result.record_json is
        # never touched by corrections, so a rewrite reproduces the originals rather
        # than capturing post-correction state. Same PII redaction as the main export.
        original_snapshot = out_dir / PAGE_RECORDS_ORIGINAL_JSONL
        JSONLExporter().export(records, original_snapshot)
        outputs["page_records_original"] = original_snapshot
        # The sidecar is written during the run; report it when it exists so a run's
        # artifact map matches the sequential path's.
        text_path = out_dir / PAGE_TEXT_JSONL
        if text_path.is_file():
            outputs["page_text"] = text_path
        # Written at scan time (before any page ran), reported here so it appears in
        # the run's artifact map alongside everything else.
        errors_path = out_dir / INGEST_ERRORS_JSON
        if errors_path.is_file():
            outputs["ingest_errors"] = errors_path
        return outputs

    def _write_reconciliation(
        self, run_id: str, out_dir: Path, records: list
    ) -> Path:
        """Write the run's reconciliation report (O-5 Task 4): in = tagged + review + quarantine.

        Uses the shared reconciliation calculation
        (:func:`backend.delivery.reconcile.reconcile_run`) — the run's page accounting
        is the *same* certification the delivery package performs, with quarantine as
        one of its accounted-for categories, not a batch-specific report.

        Written unconditionally, including when it does not balance: the run's pages
        are already durably checkpointed, so refusing to write the proof would hide
        the discrepancy instead of surfacing it. A non-ok report is logged at ERROR
        and lands on disk with ``ok: false``.
        """
        import json

        from backend.delivery.package import RECONCILIATION_JSON
        from backend.delivery.reconcile import reconcile_run
        from backend.export import _atomic_write

        quarantined_ids = [q.page_id for q in self.store.quarantined_pages(run_id)]
        report = reconcile_run(
            self.store.page_ids_for_run(run_id),
            records,
            quarantined_ids=quarantined_ids,
        )
        path = out_dir / RECONCILIATION_JSON
        payload = {**report.to_dict(), "run_id": run_id}
        _atomic_write(
            path,
            lambda fh: fh.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n"),
        )
        if report.ok:
            log_event(logger, logging.INFO, "batch.reconcile.ok", run_id=run_id,
                      pages_total=report.pages_in, done=report.pages_out,
                      needs_review=report.held, quarantined=report.quarantined)
        else:
            # `missing` on an interrupted run is its still-unprocessed pages — real
            # information, not a bug: the batch has not accounted for them yet.
            log_event(logger, logging.ERROR, "batch.reconcile.failed", run_id=run_id,
                      pages_total=report.pages_in, done=report.pages_out,
                      needs_review=report.held, quarantined=report.quarantined,
                      remaining=report.remainder)
        return path

    def _write_error_manifest(self, run_id: str, errors: ErrorManifest) -> Path:
        """Write the run's C1 ingest error manifest (``ingest_errors.json``).

        Always written, including when empty: "no unreadable files" is a finding an
        auditor may need, and an absent file cannot distinguish it from "nobody
        looked". Matches the sequential path, which writes the manifest
        unconditionally (see :meth:`backend.orchestrator.Pipeline._write_outputs`).
        """
        from backend.orchestrator import INGEST_ERRORS_JSON

        out_dir = self.config.run_output_dir(run_id)
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / INGEST_ERRORS_JSON
        errors.write_json(path)
        return path

    # -------------------------------------------------------------- scanning
    def _scan_pages(self, input_dir: Path) -> tuple[list[ClaimedPage], ErrorManifest]:
        """Enumerate every readable page under ``input_dir`` as a queue item.

        Returns the queue items **and** the manifest of files that could not be read.
        Corrupt/unreadable PDFs are skipped so one bad blob never aborts enqueueing —
        matching C1 ingest — but they are returned rather than dropped, so the caller
        can persist the record (S-4). Order is deterministic (FolderScanner sort) so
        the queue is stable.
        """
        errors = ErrorManifest()
        pages: list[ClaimedPage] = []
        for pdf_path in FolderScanner(input_dir).pdf_files():
            try:
                stream = PDFPageStreamer(pdf_path).pages()
                handles = list(stream)
            except Exception as exc:  # noqa: BLE001 — record + continue (C1 contract)
                errors.record(pdf_path, exc)
                logger.warning("batch: skipping unreadable PDF %s: %s", pdf_path, exc)
                continue
            for h in handles:
                pages.append(
                    ClaimedPage(
                        run_id="",  # set at enqueue time (run-scoped)
                        page_id=page_id_of(h.source_file_id, h.source_page_number),
                        source_file_id=h.source_file_id,
                        source_file_name=h.source_file_name,
                        source_file_path=h.source_file_path,
                        source_page_number=h.source_page_number,
                    )
                )
        if errors:
            logger.warning("batch: %d unreadable file(s) skipped during scan", len(errors))
        return pages, errors

    # ----------------------------------------------------------- lazy builders
    def _ensure_settings(self) -> Settings:
        if self._settings is None:
            from backend.config import load_settings

            self._settings = load_settings()
        return self._settings

    def _ensure_taxonomy(self) -> Taxonomy:
        if self._taxonomy is None:
            from backend.config import load_taxonomy

            self._taxonomy = load_taxonomy()
        return self._taxonomy

    def _ensure_processor(self, run_id: str | None = None) -> PageProcessor:
        """The shared per-page processor, built once per run (loads models).

        O-6: the run's ``run_id`` and its wave are passed in so each fingerprint the
        processor records carries the provenance a later cross-wave duplicate needs to
        name where the original came from (AC-O6-4/AC-O6-5). The fingerprint store is
        bound to the SAME database as the checkpoint store, so a test running against
        an isolated store does not silently fingerprint into the shared one.
        """
        if self._processor is None:
            self._processor = PageProcessor(
                settings=self._ensure_settings(),
                taxonomy=self._ensure_taxonomy(),
                run_id=run_id,
                wave_id=self._wave_id_of(run_id) if run_id else None,
                fingerprint_store_path=self.store.path if self.store.is_sqlite else None,
            )
        return self._processor

    def _wave_id_of(self, run_id: str) -> str | None:
        """The wave this run belongs to, or ``None`` for a wave-less run (AC-O4-9)."""
        run = self.store.get_run(run_id)
        return run.wave_id if run is not None else None
