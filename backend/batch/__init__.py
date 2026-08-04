"""Epic K / K-1 — Parallel worker processing for scalable batch throughput.
Epic O / O-2 — Checkpoint/resume at archive scale.
Epic O / O-5 — Failed-page quarantine with reasons + bulk retry (merges pilot K-3).

A batch *run* processes a folder of PDF blobs through the per-page pipeline
(ingest -> extract -> classify -> tag -> route) across ``BATCH_WORKER_COUNT``
parallel workers, backed by a durable checkpoint so an interrupted run resumes
without reprocessing finished pages (F-3 content-hash idempotency).

**On K-1 vs O-2.** K-1 built the parallel-worker substrate and the checkpoint table;
O-2 owns *resume* on top of it — the single resume path
(:meth:`~backend.batch.coordinator.BatchCoordinator.resume`), the transactional
per-page checkpoint commit, the run-state checkpoint marker, and resume auditing.
O-2 supersedes K-1's resume behavior rather than running alongside it: there is one
resume implementation and one command that reaches it.

The public surface:

* :class:`~backend.batch.config.BatchConfig` — env-driven configuration
  (``BATCH_WORKER_COUNT`` / ``BATCH_CHECKPOINT_INTERVAL`` /
  ``BATCH_WORKER_TIMEOUT_SECONDS`` / ``BATCH_RUN_DIR``).
* :class:`~backend.batch.store.CheckpointStore` — the SQLAlchemy repository over
  the ``batch_runs`` / ``batch_checkpoint`` / ``batch_page_result`` tables, incl.
  the engine-specific atomic page claim (SQLite ``BEGIN EXCLUSIVE`` / Postgres
  ``FOR UPDATE SKIP LOCKED``) and the atomic result+checkpoint commit (O-2).
* :class:`~backend.batch.coordinator.BatchCoordinator` — starts / resumes a run,
  drives the worker pool, retries quarantined pages, and reports status +
  pages/hour.
* :mod:`backend.batch.quarantine` — the O-5 failure taxonomy (which stage failed,
  and why, as a closed set of categories the quarantine list can group by).
* :mod:`backend.batch.audit` — the ``run_resumed`` (O-2), ``page_quarantined`` and
  ``page_retried`` (O-5) audit entries, all on the existing hash-chained substrate.

**On O-5 vs pilot K-3.** O-5 absorbs K-3 (failed-page quarantine): a page-level
failure is one state (``quarantined``) carrying one categorised reason, listed and
retried through one path, and counted as one term of the run's reconciliation
equation (``pages in = tagged + review + quarantine``). There is no separate
quarantine store, no retry-specific pipeline, and no second audit log.

The CLI entry point is :mod:`backend.batch.runner` (``python -m backend.batch.runner``).
"""
from __future__ import annotations

from backend.batch.config import BatchConfig, load_batch_config
from backend.batch.coordinator import BatchCoordinator, RunSummary
from backend.batch.quarantine import (
    PageProcessingError,
    PipelineStage,
    QuarantineReason,
)
from backend.batch.store import (
    RESUMABLE_STATUSES,
    TERMINAL_STATUSES,
    CheckpointStore,
    PageStatus,
    QuarantinedPage,
    RunStatus,
)

__all__ = [
    "BatchConfig",
    "load_batch_config",
    "BatchCoordinator",
    "RunSummary",
    "CheckpointStore",
    "PageStatus",
    "QuarantinedPage",
    "QuarantineReason",
    "PipelineStage",
    "PageProcessingError",
    "RunStatus",
    "RESUMABLE_STATUSES",
    "TERMINAL_STATUSES",
]
