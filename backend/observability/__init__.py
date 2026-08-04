"""S-1 — Operational observability: health, metrics, structured logging.

This package is DocSort's operations surface: the three things a client-side
SRE team needs to run the product without calling engineering.

  * :mod:`backend.observability.health` — liveness + readiness checks behind
    ``GET /health``, so any load balancer or orchestrator can probe the service
    with plain HTTP status codes.
  * :mod:`backend.observability.metrics` — Prometheus counters/gauges/histograms
    behind ``GET /metrics`` (throughput, queue depth, error rate, worker status).
  * :mod:`backend.observability.logging` — JSON log lines carrying a per-run
    correlation id, with a **structural** guard that keeps document content and
    PII out of log output.

**This is not the audit log.** The audit trail (C9/E-3) is a permanent,
hash-chained record of classification and human decisions, kept for compliance.
Everything here is *operational*: it describes the health of the service, it is
allowed to roll over or expire, and it is never evidence.

**The hard constraint** (S-1 Task 4): no document content and no PII may ever
reach a log line — not page text, not extracted field values, not member names or
identifiers, and not a snippet embedded in an exception message. That is enforced
in two independent layers, neither of which relies on call-site discipline:

  1. :func:`~backend.observability.logging.log_event` accepts only *pre-approved*
     structured field names (:data:`~backend.observability.redact.SAFE_FIELDS` —
     ids, counts, statuses, timings). An unapproved key never reaches the log; it
     is dropped and its *name* recorded so the omission is visible.
  2. :class:`~backend.observability.logging.JsonFormatter` scrubs every rendered
     string — message, exception text, and field values alike — through
     :func:`~backend.observability.redact.redact`. This catches plain
     ``logger.info("...%s", x)`` calls and third-party libraries too, so the
     guarantee holds for log output the pipeline did not write.
"""
from __future__ import annotations

from backend.observability.context import (
    bind_correlation_id,
    correlation_scope,
    current_correlation_id,
    current_stage,
    new_correlation_id,
    reset_correlation_id,
    stage_scope,
)
from backend.observability.health import (
    HealthReport,
    check_result,
    liveness,
    readiness,
)
from backend.observability.logging import (
    JsonFormatter,
    configure_logging,
    log_event,
)
from backend.observability.metrics import (
    CONTENT_TYPE_LATEST,
    observe_page,
    record_error,
    render_metrics,
    reset_metrics,
    set_queue_depth,
    set_run_throughput,
    set_worker_state,
)
from backend.observability.redact import SAFE_FIELDS, redact, safe_fields

__all__ = [
    "CONTENT_TYPE_LATEST",
    "HealthReport",
    "JsonFormatter",
    "SAFE_FIELDS",
    "bind_correlation_id",
    "check_result",
    "configure_logging",
    "correlation_scope",
    "current_correlation_id",
    "current_stage",
    "liveness",
    "log_event",
    "new_correlation_id",
    "observe_page",
    "readiness",
    "record_error",
    "redact",
    "render_metrics",
    "reset_correlation_id",
    "reset_metrics",
    "safe_fields",
    "set_queue_depth",
    "set_run_throughput",
    "set_worker_state",
    "stage_scope",
]
