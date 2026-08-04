"""Correlation-id and stage context for structured logging (S-1 Task 3).

One run produces log lines from every stage (ingest -> extract -> classify ->
segment -> tag -> route -> export) and, under the K-1 coordinator, from several
worker threads at once. Without a shared identifier those lines are unrelatable
in a log aggregator, which is exactly the "black box" problem S-1 exists to fix.

The correlation id is therefore **generated once at the orchestration layer**
(G-1 ``Pipeline.run``, the K-1 ``BatchCoordinator``, or the API's per-request
middleware) and read — never regenerated — by everything downstream. It rides in
a :class:`~contextvars.ContextVar`, so no function signature in the pipeline had
to grow a parameter for it.

**Threads do not inherit context.** ``contextvars`` propagate into asyncio tasks
and into Starlette's threadpool automatically, but a bare
:class:`threading.Thread` starts with a *fresh* context. Any code that spawns a
worker thread must therefore carry the id across the boundary explicitly, which
is what :func:`capture` / :func:`restore` are for:

    parent = capture()                       # on the spawning thread
    threading.Thread(target=lambda: (restore(parent), work())).start()

:class:`~backend.observability.logging.CorrelationIdFilter` reads these vars, so
a caller only sets the scope — no log call ever passes the id by hand.
"""
from __future__ import annotations

import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass

#: The id shared by every log line of one run / wave / HTTP request.
_CORRELATION_ID: ContextVar[str | None] = ContextVar("pageiq_correlation_id", default=None)

#: The pipeline stage currently executing (``extract``, ``classify``, …), when a
#: caller has narrowed it. Optional: the logger name already yields a component.
_STAGE: ContextVar[str | None] = ContextVar("pageiq_stage", default=None)


def new_correlation_id(prefix: str = "run") -> str:
    """Mint a fresh correlation id, e.g. ``run-3f9a1c2e8b4d5a67``.

    The prefix names the kind of work the id groups (``run`` for a pipeline run,
    ``req`` for an HTTP request, ``batch`` for a K-1 coordinator run) so a human
    reading an aggregator can tell at a glance what a line belongs to.
    """
    return f"{prefix}-{uuid.uuid4().hex[:16]}"


def current_correlation_id() -> str | None:
    """The correlation id in scope, or ``None`` outside any run/request."""
    return _CORRELATION_ID.get()


def current_stage() -> str | None:
    """The pipeline stage in scope, or ``None`` when no stage was declared."""
    return _STAGE.get()


def bind_correlation_id(correlation_id: str) -> Token:
    """Set the correlation id for this context; returns the reset token.

    Prefer :func:`correlation_scope`. Use this directly only where a ``with``
    block cannot reach — a worker thread's entry point, or ASGI middleware that
    must bind before awaiting downstream.
    """
    return _CORRELATION_ID.set(correlation_id)


def reset_correlation_id(token: Token) -> None:
    """Undo a :func:`bind_correlation_id`, restoring the previous id."""
    _CORRELATION_ID.reset(token)


@contextmanager
def correlation_scope(
    correlation_id: str | None = None, *, prefix: str = "run"
) -> Iterator[str]:
    """Run a block under a correlation id, yielding the id in force.

    Passing ``correlation_id`` adopts an existing one (an inbound
    ``X-Correlation-ID`` header, or a run id the caller already owns) so a single
    logical operation keeps one id across process boundaries; omitting it mints a
    new one. Always restores the previous id on exit, so nesting is safe.
    """
    cid = correlation_id or new_correlation_id(prefix)
    token = _CORRELATION_ID.set(cid)
    try:
        yield cid
    finally:
        _CORRELATION_ID.reset(token)


@contextmanager
def stage_scope(stage: str) -> Iterator[str]:
    """Tag every log line emitted inside the block with a pipeline stage name."""
    token = _STAGE.set(stage)
    try:
        yield stage
    finally:
        _STAGE.reset(token)


@dataclass(frozen=True)
class LogContext:
    """A snapshot of the logging context, for carrying across a thread boundary."""

    correlation_id: str | None
    stage: str | None


def capture() -> LogContext:
    """Snapshot the current context so a spawned thread can adopt it."""
    return LogContext(correlation_id=_CORRELATION_ID.get(), stage=_STAGE.get())


def restore(context: LogContext) -> None:
    """Adopt a captured context on the *current* thread (no reset token).

    Intended for a worker thread's entry point, where the whole thread is the
    scope and there is nothing to restore afterwards.
    """
    _CORRELATION_ID.set(context.correlation_id)
    _STAGE.set(context.stage)
