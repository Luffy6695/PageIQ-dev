"""Prometheus metrics behind ``GET /metrics`` (S-1 Task 2).

The four categories S-1 requires, each as the metric type Prometheus expects for
it — so a client's existing dashboards and alert rules work without a custom
adapter or a translation layer:

===================  ==========  ==================================================
Requirement          Type        Metric
===================  ==========  ==================================================
Throughput           Counter     ``pageiq_pages_processed_total{stage,outcome}``
Queue depth          Gauge       ``pageiq_queue_depth{queue}``
Error rate           Counter     ``pageiq_errors_total{kind}``
Worker status        Gauge       ``pageiq_workers{state}``
===================  ==========  ==================================================

Throughput is a **counter**, not a rate: Prometheus derives pages/second with
``rate()`` at query time, which stays correct across restarts and scrape gaps in
a way a self-computed rate does not. ``pageiq_run_pages_per_hour`` is published
alongside it as a gauge because the K-1 coordinator already reports that figure
per run and operators ask for it directly — it is a convenience, not the source
of truth.

**A dedicated registry**, not the global default. The process-wide
``prometheus_client.REGISTRY`` collects whatever any imported library has
registered; scoping to our own registry keeps ``/metrics`` to metrics this
service actually owns, and lets :func:`reset_metrics` give each test a clean
slate without disturbing global state.

**Every label combination is pre-initialised** (see :func:`_initialise_labels`).
A labelled Prometheus metric does not appear in the exposition output until that
label combination is first observed, so a freshly-started service would expose no
``pageiq_errors_total`` at all — and a dashboard panel querying it would read
"no data" rather than "zero errors". Those are very different things to an SRE at
3am, so the series exist from boot.

No document content or PII is ever a metric label. Labels here are fixed, low
cardinality vocabularies (stage names, outcome names, worker states); nothing
derived from a page reaches them.
"""
from __future__ import annotations

import threading
from typing import Iterable

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

from backend import __version__

__all__ = [
    "CONTENT_TYPE_LATEST",
    "PAGES_PROCESSED",
    "PAGE_DURATION",
    "ERRORS",
    "QUEUE_DEPTH",
    "WORKERS",
    "RUN_PAGES_PER_HOUR",
    "RUNS",
    "registry",
    "render_metrics",
    "reset_metrics",
    "observe_page",
    "record_error",
    "set_queue_depth",
    "set_worker_state",
    "set_run_throughput",
]

#: Pipeline stages that report throughput. Fixed vocabulary — a label value is
#: never derived from input, so cardinality is bounded by this list.
STAGES = ("extract", "classify", "pipeline", "batch")

#: Terminal states for a page.
OUTCOMES = ("success", "error")

#: Error kinds counted by ``pageiq_errors_total``. Matches the failure modes the
#: pipeline can actually distinguish: an unreadable source file (C1), a failed
#: text/OCR extraction (C2), a classifier failure (C3), a page checkpointed as
#: errored by a K-1 worker, a database-connectivity failure (the dependency is
#: down/unreachable/refusing credentials — its own kind so a DB outage is visible
#: in metrics instead of folding into ``unexpected``), and anything else that escaped.
ERROR_KINDS = ("ingest", "extract", "classify", "page", "database", "unexpected")

#: Named work queues. ``batch`` is the K-1 durable checkpoint queue; ``pipeline``
#: is the in-process G-1 run.
QUEUES = ("batch", "pipeline")

#: Worker states reported by ``pageiq_workers``.
WORKER_STATES = ("active", "idle", "failed")

# Per-page latency buckets, in seconds. Sized for this workload: a native-text
# page is milliseconds, a Tesseract page is single-digit seconds, and a TrOCR
# handwritten page can take a minute — so the buckets span four orders of
# magnitude rather than the library's web-request defaults.
_DURATION_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0)

_LOCK = threading.Lock()

registry: CollectorRegistry
PAGES_PROCESSED: Counter
PAGE_DURATION: Histogram
ERRORS: Counter
QUEUE_DEPTH: Gauge
WORKERS: Gauge
RUN_PAGES_PER_HOUR: Gauge
RUNS: Counter
BUILD_INFO: Gauge


def _build() -> None:
    """(Re)create the registry and every collector on it.

    Called once at import and again by :func:`reset_metrics`. Rebuilding rather
    than clearing is deliberate: ``CollectorRegistry`` has no public "zero
    everything" operation, and a fresh registry is unambiguous.
    """
    global registry, PAGES_PROCESSED, PAGE_DURATION, ERRORS, QUEUE_DEPTH
    global WORKERS, RUN_PAGES_PER_HOUR, RUNS, BUILD_INFO

    registry = CollectorRegistry()

    # Throughput. prometheus_client appends the _total suffix to a Counter, so
    # the exposed name is pageiq_pages_processed_total.
    PAGES_PROCESSED = Counter(
        "pageiq_pages_processed",
        "Pages processed, by pipeline stage and outcome (apply rate() for throughput).",
        ["stage", "outcome"],
        registry=registry,
    )
    PAGE_DURATION = Histogram(
        "pageiq_page_duration_seconds",
        "Wall-clock time to process one page, by stage.",
        ["stage"],
        buckets=_DURATION_BUCKETS,
        registry=registry,
    )
    ERRORS = Counter(
        "pageiq_errors",
        "Failures, by kind (apply rate() for error rate).",
        ["kind"],
        registry=registry,
    )
    QUEUE_DEPTH = Gauge(
        "pageiq_queue_depth",
        "Pages waiting to be processed, by queue.",
        ["queue"],
        registry=registry,
    )
    WORKERS = Gauge(
        "pageiq_workers",
        "Worker threads by state (active = processing a page, idle = waiting).",
        ["state"],
        registry=registry,
    )
    RUN_PAGES_PER_HOUR = Gauge(
        "pageiq_run_pages_per_hour",
        "Pages/hour reported by the most recently completed batch run.",
        registry=registry,
    )
    RUNS = Counter(
        "pageiq_runs",
        "Completed pipeline/batch runs, by outcome.",
        ["outcome"],
        registry=registry,
    )
    BUILD_INFO = Gauge(
        "pageiq_build_info",
        "Build metadata; always 1. The version rides in the label.",
        ["version"],
        registry=registry,
    )
    _initialise_labels()


def _initialise_labels() -> None:
    """Create every label series at zero so ``/metrics`` is never silently empty.

    Without this a metric with no observations yet is simply absent from the
    exposition text, which a dashboard renders as "no data" — indistinguishable
    from a broken scrape. Zero is the honest answer, so we publish it.
    """
    for stage in STAGES:
        PAGE_DURATION.labels(stage=stage)
        for outcome in OUTCOMES:
            PAGES_PROCESSED.labels(stage=stage, outcome=outcome)
    for kind in ERROR_KINDS:
        ERRORS.labels(kind=kind)
    for queue in QUEUES:
        QUEUE_DEPTH.labels(queue=queue).set(0)
    for state in WORKER_STATES:
        WORKERS.labels(state=state).set(0)
    for outcome in ("completed", "interrupted", "failed"):
        RUNS.labels(outcome=outcome)
    RUN_PAGES_PER_HOUR.set(0)
    BUILD_INFO.labels(version=__version__).set(1)


_build()


def reset_metrics() -> None:
    """Drop every observation and rebuild the collectors (tests, never production).

    A test asserting on counter values needs a known starting point, and the
    module-level collectors otherwise carry state between test functions.
    """
    with _LOCK:
        _build()


def render_metrics() -> bytes:
    """The Prometheus text exposition body for ``GET /metrics``."""
    return generate_latest(registry)


# --------------------------------------------------------------------------- #
# Recording helpers — the API the pipeline calls. Thin on purpose: a stage should
# not have to know the metric names, only that it finished a page or hit an error.
# --------------------------------------------------------------------------- #
def observe_page(
    stage: str, *, outcome: str = "success", duration_seconds: float | None = None
) -> None:
    """Count one page through ``stage`` and, when timed, record its duration."""
    PAGES_PROCESSED.labels(stage=stage, outcome=outcome).inc()
    if duration_seconds is not None:
        PAGE_DURATION.labels(stage=stage).observe(max(0.0, duration_seconds))


def record_error(kind: str = "unexpected") -> None:
    """Count one failure. Unknown kinds fold into ``unexpected`` to bound cardinality."""
    ERRORS.labels(kind=kind if kind in ERROR_KINDS else "unexpected").inc()


def set_queue_depth(depth: int, *, queue: str = "batch") -> None:
    """Publish how many pages are waiting in ``queue``."""
    QUEUE_DEPTH.labels(queue=queue).set(max(0, int(depth)))


def set_worker_state(*, active: int | None = None, idle: int | None = None,
                     failed: int | None = None) -> None:
    """Publish worker counts. Only the states passed are updated."""
    if active is not None:
        WORKERS.labels(state="active").set(max(0, int(active)))
    if idle is not None:
        WORKERS.labels(state="idle").set(max(0, int(idle)))
    if failed is not None:
        WORKERS.labels(state="failed").set(max(0, int(failed)))


def adjust_workers(*, active: int = 0, idle: int = 0, failed: int = 0) -> None:
    """Move worker counts by a delta — used as threads pick up and finish pages."""
    if active:
        WORKERS.labels(state="active").inc(active)
    if idle:
        WORKERS.labels(state="idle").inc(idle)
    if failed:
        WORKERS.labels(state="failed").inc(failed)


def set_run_throughput(pages_per_hour: float) -> None:
    """Publish the pages/hour figure a finished run reported."""
    RUN_PAGES_PER_HOUR.set(max(0.0, float(pages_per_hour)))


def record_run(outcome: str) -> None:
    """Count a finished run (``completed`` / ``interrupted`` / ``failed``)."""
    RUNS.labels(outcome=outcome if outcome in {"completed", "interrupted", "failed"}
                else "failed").inc()


def metric_names(body: bytes | str | None = None) -> Iterable[str]:
    """Metric family names present in an exposition body (test/diagnostic helper)."""
    text = body.decode("utf-8") if isinstance(body, bytes) else (body or render_metrics().decode())
    return {
        line.split()[2]
        for line in text.splitlines()
        if line.startswith("# TYPE") and len(line.split()) >= 3
    }
