"""Structured JSON logging with correlation ids and PII scrubbing (S-1 Task 3/4).

Every log line becomes one JSON object so an aggregator can index fields without
regex, and every line carries the id of the run it belongs to so the lines of one
batch can be pulled together across ingest -> classify -> route -> export.

Three pieces, installed together by :func:`configure_logging`:

  * :class:`CorrelationIdFilter` — stamps every record with the correlation id
    and stage in scope (see :mod:`backend.observability.context`) and a
    ``component`` derived from the logger name. A filter, not a formatter
    concern, so the fields exist even if a deployment swaps the formatter.
  * :class:`JsonFormatter` — renders the record as a single-line JSON object and
    **scrubs every string it emits** through
    :func:`~backend.observability.redact.redact`. This is the layer that makes
    the no-PII guarantee independent of call-site discipline: it applies to
    ``logger.info("...%s", x)`` calls written long before S-1, to exception text,
    and to third-party libraries.
  * :func:`log_event` — the structured call site. Takes an event name plus
    keyword fields, and only *pre-approved* field names survive
    (:data:`~backend.observability.redact.SAFE_FIELDS`).

Text output stays available (``log_format="text"``) for local development, where
a human reads the console. It runs through the same scrubbing filter, so turning
off JSON never turns off the PII guard.
"""
from __future__ import annotations

import json
import logging
import re
import sys
from collections.abc import Iterable
from datetime import datetime, timezone
from typing import Any, TextIO

from backend.observability.context import current_correlation_id, current_stage
from backend.observability.redact import redact, safe_fields

#: Key under which :func:`log_event` stashes its structured payload on the
#: ``LogRecord``. Namespaced so it can never collide with a stdlib record
#: attribute (``args``, ``msg``, ``exc_info``, …).
PAYLOAD_ATTR = "_pageiq"

#: Standard fields on every JSON line (S-1 Task 3 "standard field set").
_STANDARD_FIELDS = ("timestamp", "level", "correlation_id", "component", "message")

#: Third-party loggers pinned to WARNING no matter how verbose we set our own.
#:
#: These libraries parse document bytes, so their DEBUG output *is* document
#: content by definition — ``pdfminer.psparser`` logs every token it reads,
#: including the page text verbatim. No amount of pattern redaction can make that
#: safe, because a scanned letter's prose has no pattern to match; the only sound
#: answer is that these loggers never emit at DEBUG in the first place.
#:
#: This is why it is a *list of loggers* rather than a call-site rule: the leak is
#: in code we do not own and cannot annotate. Pinning here means turning on our
#: own DEBUG logging (the natural move when diagnosing a bad classification) can
#: never, as a side effect, start streaming member data into the log aggregator.
_CONTENT_HANDLING_LOGGERS = (
    "pdfminer",
    "pdfplumber",
    "pypdf",
    "PIL",
    "pytesseract",
    "fontTools",
)

#: Escape hatch for debugging a PDF-parsing problem against SYNTHETIC documents.
#: Never set this on a host that processes real member records.
UNSAFE_LIBRARY_LOGS_ENV = "PAGEIQ_UNSAFE_LIBRARY_LOGS"

#: Record attributes the stdlib sets; anything else on a record came from a
#: caller's ``extra=`` and is handled by the allowlist, not copied blindly.
_RESERVED = frozenset(
    {
        "args", "asctime", "created", "exc_info", "exc_text", "filename",
        "funcName", "levelname", "levelno", "lineno", "module", "msecs",
        "message", "msg", "name", "pathname", "process", "processName",
        "relativeCreated", "stack_info", "taskName", "thread", "threadName",
    }
)


def _component_of(logger_name: str) -> str:
    """``backend.orchestrator`` -> ``orchestrator``; ``uvicorn.error`` -> ``uvicorn``.

    Gives every line a component without asking call sites to name themselves.
    ``backend.`` is stripped because every in-app logger shares it and a constant
    prefix is noise in an aggregator.
    """
    name = logger_name[len("backend."):] if logger_name.startswith("backend.") else logger_name
    return name.split(".")[0] or "root"


class CorrelationIdFilter(logging.Filter):
    """Stamp each record with correlation id, stage, and component.

    A ``Filter`` rather than formatter logic so the attributes are present on the
    record itself — available to any handler, including a text formatter or a
    deployment's own handler, not just :class:`JsonFormatter`.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        record.correlation_id = current_correlation_id()
        record.stage = current_stage()
        record.component = _component_of(record.name)
        return True  # a filter that never filters — it only enriches


class RedactingFilter(logging.Filter):
    """Scrub a record's message in place, for handlers we do not own.

    :class:`JsonFormatter` scrubs on the way out, which covers every handler this
    module installs. But a host can have its own root handler — pytest's
    ``caplog``, a deployment's syslog handler, an operator's debug tap — and that
    handler formats the record itself, bypassing our formatter entirely.

    Rather than delete such handlers (which would silently break a host's log
    capture), :func:`configure_logging` attaches this filter to them. The record's
    message is resolved and scrubbed *on the record*, so whatever formatter runs
    downstream can only ever see redacted text. Double scrubbing is harmless:
    :func:`~backend.observability.redact.redact` is idempotent.
    """

    def __init__(
        self,
        *,
        extra_patterns: Iterable[re.Pattern[str]] = (),
        max_chars: int = 200,
    ) -> None:
        super().__init__()
        self._extra_patterns = tuple(extra_patterns)
        self._max_chars = max_chars

    def filter(self, record: logging.LogRecord) -> bool:
        if getattr(record, "_pageiq_scrubbed", False):
            return True
        try:
            rendered = record.getMessage()
        except Exception:  # noqa: BLE001 - a bad format string must not drop the line
            rendered = str(record.msg)
        # Collapse msg+args into one scrubbed string: leaving args in place would
        # let a downstream formatter re-interpolate the raw values we just removed.
        record.msg = redact(
            rendered, extra_patterns=self._extra_patterns, max_chars=self._max_chars
        )
        record.args = ()
        if record.exc_info or record.exc_text:
            # Pre-render and scrub the traceback into exc_text. The stdlib
            # formatter prefers exc_text when it is set, so a foreign handler gets
            # the scrubbed version — while exc_info is left INTACT so our own
            # JsonFormatter can still emit a proper "exception" field. Clearing it
            # here would silently strip tracebacks from the structured logs.
            record.exc_text = redact(
                record.exc_text or logging.Formatter().formatException(record.exc_info),
                extra_patterns=self._extra_patterns,
                max_chars=4000,
            )
        record._pageiq_scrubbed = True  # noqa: SLF001 - our own marker on our record
        return True


class JsonFormatter(logging.Formatter):
    """Render a record as one line of JSON, with every string scrubbed.

    The output always carries :data:`_STANDARD_FIELDS`; ``stage``, ``event``, the
    approved structured fields, and ``exception`` appear when present. Field
    ordering is stable (standard fields first) so a human tailing the log can
    read it, even though a parser does not care.

    Scrubbing is applied to the rendered message, to every structured value, and
    to exception text. A formatter that raised would lose the line entirely, so
    the JSON encode falls back to a minimal object rather than propagating.
    """

    def __init__(
        self,
        *,
        extra_patterns: Iterable[re.Pattern[str]] = (),
        max_chars: int = 200,
    ) -> None:
        super().__init__()
        self._extra_patterns = tuple(extra_patterns)
        self._max_chars = max_chars

    def _scrub(self, value: str) -> str:
        return redact(
            value, extra_patterns=self._extra_patterns, max_chars=self._max_chars
        )

    @staticmethod
    def _timestamp(record: logging.LogRecord) -> str:
        """ISO-8601 UTC with milliseconds, e.g. ``2026-07-27T12:04:31.482Z``.

        Built from ``record.created`` rather than ``logging.Formatter.formatTime``:
        that helper formats a ``struct_time`` through ``time.strftime``, which has
        no sub-second directive, and it emits local time. Logs from an on-prem
        deployment get correlated against other systems, so UTC is the only
        defensible choice.
        """
        return (
            datetime.fromtimestamp(record.created, tz=timezone.utc)
            .isoformat(timespec="milliseconds")
            .replace("+00:00", "Z")
        )

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": self._timestamp(record),
            "level": record.levelname,
            "correlation_id": getattr(record, "correlation_id", None)
            or current_correlation_id(),
            "component": getattr(record, "component", None) or _component_of(record.name),
            "message": self._scrub(record.getMessage()),
        }
        payload["logger"] = record.name

        structured = getattr(record, PAYLOAD_ATTR, None)
        fields: dict[str, Any] = {}
        if isinstance(structured, dict):
            event = structured.get("event")
            if event:
                payload["event"] = event
            fields = dict(structured.get("fields") or {})
            # Never let a field shadow a standard key — an "event" or "level"
            # field would make the line ambiguous to parse.
            payload.update(
                {k: v for k, v in fields.items() if k not in payload}
            )
            dropped = structured.get("dropped_fields")
            if dropped:
                payload["dropped_fields"] = sorted(dropped)

        # Stage resolves AFTER fields so an explicit stage= on the call site wins
        # over the ambient scope. A call that names its stage is being specific on
        # purpose — usually because it reports on a stage it has just left — and
        # silently overriding it with the enclosing scope would be a lie.
        stage = (
            fields.get("stage")
            or getattr(record, "stage", None)
            or current_stage()
        )
        if stage:
            payload["stage"] = stage

        # A caller's extra={...} that did not go through log_event. Only
        # allowlisted names survive, same rule as the structured path.
        loose = {
            k: v
            for k, v in record.__dict__.items()
            if k not in _RESERVED
            and k not in {"correlation_id", "stage", "component", PAYLOAD_ATTR}
            and not k.startswith("_")
        }
        if loose:
            approved, dropped = safe_fields(
                loose, extra_patterns=self._extra_patterns, max_chars=self._max_chars
            )
            payload.update({k: v for k, v in approved.items() if k not in payload})
            if dropped:
                payload["dropped_fields"] = sorted(
                    {*payload.get("dropped_fields", []), *dropped}
                )

        if record.exc_info:
            # Exception text is a prime leak vector — a raised message can embed
            # a page snippet. Scrub the whole traceback, and cap it generously
            # (a traceback is many lines of frames; the per-value cap would
            # amputate it) — the patterns still apply across the full text.
            payload["exception"] = redact(
                self.formatException(record.exc_info),
                extra_patterns=self._extra_patterns,
                max_chars=4000,
            )
        if record.stack_info:
            payload["stack"] = self._scrub(self.formatStack(record.stack_info))

        try:
            # ensure_ascii=True escapes non-ASCII to \uXXXX. Still valid JSON that
            # any aggregator decodes back, and it makes a line safe to write to a
            # legacy-codepage console (Windows cp1252 cannot encode the em-dashes
            # this codebase's log messages are full of, and a handler that raises
            # loses the line entirely).
            return json.dumps(payload, ensure_ascii=True, default=str)
        except (TypeError, ValueError):  # pragma: no cover - default=str covers ~all
            return json.dumps(
                {
                    "timestamp": payload["timestamp"],
                    "level": payload["level"],
                    "correlation_id": payload["correlation_id"],
                    "component": payload["component"],
                    "message": "<unserializable log record>",
                }
            )


class ScrubbingTextFormatter(logging.Formatter):
    """Human-readable console format that still scrubs (dev default is JSON).

    Exists so ``log_format: text`` is a *display* choice, never a downgrade of
    the PII guarantee.
    """

    def __init__(
        self,
        fmt: str = "%(asctime)s %(levelname)s [%(correlation_id)s] %(component)s: %(message)s",
        *,
        extra_patterns: Iterable[re.Pattern[str]] = (),
        max_chars: int = 200,
    ) -> None:
        super().__init__(fmt)
        self._extra_patterns = tuple(extra_patterns)
        self._max_chars = max_chars

    def format(self, record: logging.LogRecord) -> str:
        if not hasattr(record, "correlation_id"):
            record.correlation_id = current_correlation_id()
        if not hasattr(record, "component"):
            record.component = _component_of(record.name)
        rendered = super().format(record)
        return redact(
            rendered, extra_patterns=self._extra_patterns, max_chars=max(self._max_chars, 4000)
        )


def build_formatter(
    log_format: str = "json",
    *,
    extra_patterns: Iterable[re.Pattern[str]] = (),
    max_chars: int = 200,
) -> logging.Formatter:
    """The formatter for ``log_format`` (``"json"`` or ``"text"``)."""
    if log_format.strip().lower() == "text":
        return ScrubbingTextFormatter(extra_patterns=extra_patterns, max_chars=max_chars)
    return JsonFormatter(extra_patterns=extra_patterns, max_chars=max_chars)


def configure_logging(
    *,
    level: int | str = logging.INFO,
    log_format: str = "json",
    stream: TextIO | None = None,
    extra_patterns: Iterable[re.Pattern[str]] = (),
    max_chars: int = 200,
    force: bool = True,
) -> logging.Handler:
    """Install structured logging on the root logger. Returns the handler.

    Idempotent by design: with ``force=True`` (the default) the root's existing
    handlers are removed first, so calling this from ``create_app()`` and again
    from a CLI command cannot double-log. Every handler gets the
    :class:`CorrelationIdFilter`, so correlation ids appear on records the app
    did not emit (uvicorn's access log, SQLAlchemy warnings) as well as its own.

    The ``backend`` logger is pinned to ``level`` explicitly: under an ASGI server
    the root logger is whatever uvicorn left it, and the pipeline's INFO stage
    lines were being dropped before this ran.
    """
    root = logging.getLogger()
    scrubber = RedactingFilter(extra_patterns=extra_patterns, max_chars=max_chars)
    for existing in list(root.handlers):
        if getattr(existing, "_pageiq_managed", False):
            # One of ours from a previous call — replace it rather than stack a
            # second copy (create_app() and a CLI command can both run in one
            # process, and duplicate handlers mean duplicate log lines).
            if force:
                root.removeHandler(existing)
        elif not any(isinstance(f, RedactingFilter) for f in existing.filters):
            # A handler the host installed. Keep it — deleting it would silently
            # break the operator's own log capture — but guarantee it can never
            # receive unscrubbed text. This is the reason RedactingFilter exists.
            existing.addFilter(scrubber)
    target = stream or sys.stdout
    # A legacy-codepage console (Windows cp1252) raises UnicodeEncodeError on the
    # em-dashes and ellipses this codebase's messages use, and logging swallows
    # the record when a handler raises. Degrade unencodable characters instead of
    # losing the line — an escaped character is a far better outcome than a
    # missing log entry during an incident.
    reconfigure = getattr(target, "reconfigure", None)
    if reconfigure is not None:
        try:
            reconfigure(errors="backslashreplace")
        except (ValueError, OSError):  # pragma: no cover - detached/odd streams
            pass
    handler = logging.StreamHandler(target)
    handler.setFormatter(
        build_formatter(log_format, extra_patterns=extra_patterns, max_chars=max_chars)
    )
    handler.addFilter(CorrelationIdFilter())
    handler._pageiq_managed = True  # noqa: SLF001 - marks it ours, for replacement
    root.addHandler(handler)

    resolved = level if isinstance(level, int) else getattr(
        logging, str(level).upper(), logging.INFO
    )
    root.setLevel(resolved)
    logging.getLogger("backend").setLevel(resolved)
    _pin_content_handling_loggers()
    return handler


def _pin_content_handling_loggers() -> None:
    """Hold the PDF/image libraries at WARNING — their DEBUG output is page text.

    See :data:`_CONTENT_HANDLING_LOGGERS`. Overridable with
    :data:`UNSAFE_LIBRARY_LOGS_ENV` for debugging against synthetic documents
    only; the warning it emits is deliberate, because a host running with this
    set is one that can write member data to disk.
    """
    import os

    if os.environ.get(UNSAFE_LIBRARY_LOGS_ENV, "").strip().lower() in {"1", "true", "yes"}:
        logging.getLogger(__name__).warning(
            "%s is set: PDF/image library debug logging is ENABLED and may write "
            "document content to logs. Use only with synthetic test documents.",
            UNSAFE_LIBRARY_LOGS_ENV,
        )
        return
    for name in _CONTENT_HANDLING_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)


def log_event(
    logger: logging.Logger,
    level: int,
    event: str,
    /,
    *,
    exc_info: bool = False,
    **fields: Any,
) -> None:
    """Emit one structured event — the PII-safe way to log from the pipeline.

        log_event(logger, logging.INFO, "pipeline.classified",
                  pages=len(pages), errors=len(errors))

    ``event`` is a stable dotted name (``pipeline.start``, ``batch.page.error``)
    an aggregator can filter and alert on without matching prose. It doubles as
    the human-readable message, so a text-format console stays legible.

    Only field names in :data:`~backend.observability.redact.SAFE_FIELDS` are
    emitted; anything else is dropped, with its *name* recorded under
    ``dropped_fields``. That makes an attempted leak visible in the log without
    the leak itself, which is what turns the constraint into something a test can
    assert on rather than a rule reviewers must remember.
    """
    if not logger.isEnabledFor(level):
        return
    approved, dropped = safe_fields(fields)
    detail = " ".join(f"{k}={v}" for k, v in approved.items())
    logger.log(
        level,
        "%s%s",
        event,
        f" {detail}" if detail else "",
        exc_info=exc_info,
        extra={PAYLOAD_ATTR: {"event": event, "fields": approved, "dropped_fields": dropped}},
    )
