"""Operations HTTP surface: ``GET /health`` and ``GET /metrics`` (S-1 Task 1/2).

Mounted at the **root**, not under ``/api``, and deliberately **unauthenticated**
— the callers are a load balancer's health check and a Prometheus scraper,
neither of which can hold a session. This is the same reasoning that already
exempts ``POST /api/auth/login`` from :func:`require_session`.

Neither endpoint exposes anything sensitive: ``/health`` returns pass/fail per
dependency plus the product version, and ``/metrics`` returns counts and timings
whose labels come from fixed vocabularies. No document content, no PII, no
configuration values, no credentials. If a deployment still wants these behind
network policy, they are ordinary routes and can be restricted at the ingress —
which is where that decision belongs, since the probe has to reach them before
the app can authenticate anything.

``/api/health`` stays as it was for the existing frontend, now answering with the
same payload.
"""
from __future__ import annotations

import logging

from fastapi import APIRouter, Response
from fastapi.responses import JSONResponse

from backend.observability.health import health_report
from backend.observability.logging import log_event
from backend.observability.metrics import CONTENT_TYPE_LATEST, render_metrics

logger = logging.getLogger(__name__)

#: Root-level, unauthenticated. Probes and scrapers only.
ops_router = APIRouter(tags=["ops"])


@ops_router.get("/health")
def health() -> Response:
    """Liveness + readiness for load balancers and orchestrators (Task 1).

    Returns **200** when the process is live *and* every dependency check passes,
    **503** otherwise — so a plain HTTP status check works with no body parsing.
    The body carries per-check detail (``config``, ``database``) for a human
    diagnosing *why* an instance went unready.

    A failed probe is logged at WARNING so the outage appears in the log stream
    too, not only in whatever polled the endpoint.
    """
    report = health_report()
    if not report.ready:
        failed = [c.name for c in report.checks if not c.ok]
        log_event(
            logger,
            logging.WARNING,
            "health.not_ready",
            # The failing check NAMES are a fixed vocabulary; their detail text
            # stays in the response body rather than the log line.
            count=len(failed),
            reason=",".join(sorted(failed)),
            http_status=report.http_status,
        )
    return JSONResponse(content=report.to_dict(), status_code=report.http_status)


@ops_router.get("/metrics")
def metrics() -> Response:
    """Prometheus text exposition of throughput, queue depth, errors, workers (Task 2).

    Served in the standard exposition format with the standard content type, so a
    stock Prometheus scrape config works unmodified.
    """
    return Response(content=render_metrics(), media_type=CONTENT_TYPE_LATEST)
