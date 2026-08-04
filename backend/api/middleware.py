"""Per-request correlation id for the API (S-1 Task 3).

Gives every HTTP request the same identity a pipeline run gets, so the log lines
of one request — including the pipeline work it triggers — group together in an
aggregator.

Written as **pure ASGI** rather than ``BaseHTTPMiddleware`` on purpose. Setting a
:class:`~contextvars.ContextVar` here and having it visible to the endpoint is
the entire job, and pure ASGI keeps that straightforward: the value is bound in
the same task that awaits the downstream app, so the endpoint, its dependencies,
and anything Starlette runs on the threadpool for a sync handler all inherit it.
``BaseHTTPMiddleware`` runs the downstream app in a *separate* task and has a
long history of context-propagation surprises — not worth the risk for something
whose only purpose is context propagation.

An inbound ``X-Correlation-ID`` is honoured so a request already traced by an
upstream proxy or gateway keeps one id end to end; otherwise a new one is minted.
Either way the id is echoed back in the response header, so a client (or a
support ticket) can quote the exact id to search for.
"""
from __future__ import annotations

import logging
import time

from backend.observability.context import bind_correlation_id, new_correlation_id, reset_correlation_id
from backend.observability.logging import log_event

logger = logging.getLogger(__name__)

#: Request/response header carrying the id. ``X-Request-ID`` is accepted as an
#: alias because several reverse proxies set that one by default.
CORRELATION_HEADER = "x-correlation-id"
_ALIAS_HEADER = "x-request-id"

#: Probe traffic is high-frequency and uninteresting; access-logging every scrape
#: would bury real events. They still get a correlation id — just no access line.
_QUIET_PATHS = frozenset({"/health", "/metrics", "/api/health"})

#: Cap on an inbound id we adopt: it lands in every log line, so an oversized or
#: multi-line header value must not become a log-injection vector.
_MAX_INBOUND_ID = 64


def _sanitize(raw: str) -> str | None:
    """Accept an upstream id only if it is short and free of control characters."""
    candidate = raw.strip()
    if not candidate or len(candidate) > _MAX_INBOUND_ID:
        return None
    if any(ch.isspace() or ord(ch) < 32 for ch in candidate):
        return None
    return candidate


class CorrelationIdMiddleware:
    """Bind a correlation id for the duration of each HTTP request."""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        inbound = ""
        for key, value in scope.get("headers", []):
            name = key.decode("latin-1").lower()
            if name in (CORRELATION_HEADER, _ALIAS_HEADER):
                inbound = value.decode("latin-1")
                if name == CORRELATION_HEADER:
                    break  # the canonical header wins over the alias

        correlation_id = (_sanitize(inbound) if inbound else None) or new_correlation_id("req")
        token = bind_correlation_id(correlation_id)
        started = time.perf_counter()
        path = scope.get("path", "")
        status_holder = {"status": 0}

        async def send_with_header(message):
            if message["type"] == "http.response.start":
                status_holder["status"] = message["status"]
                headers = message.setdefault("headers", [])
                headers.append(
                    (CORRELATION_HEADER.encode("latin-1"), correlation_id.encode("latin-1"))
                )
            await send(message)

        try:
            await self.app(scope, receive, send_with_header)
        finally:
            reset_correlation_id(token)
            if path not in _QUIET_PATHS:
                # An access line with no URL query string and no request body —
                # a query parameter could carry a page id or a filename, and the
                # route template is what an operator actually wants to aggregate on.
                log_event(
                    logger,
                    logging.INFO,
                    "http.request",
                    method=scope.get("method", ""),
                    http_status=status_holder["status"],
                    latency_ms=round((time.perf_counter() - started) * 1000, 2),
                    # The matched route template (e.g. /api/ingest/page/{upload_id}/
                    # {page_number}) — bounded cardinality, no user data. Falls back
                    # to nothing rather than logging a raw path.
                    reason=_route_template(scope),
                )


def _route_template(scope) -> str:
    """The matched route's path template, or ``""`` when nothing matched (404).

    Logging the template rather than the concrete path keeps ids and filenames
    out of the log line while still telling an operator which endpoint was hit.
    """
    route = scope.get("route")
    return getattr(route, "path", "") or ""
