"""The structural guard that keeps document content and PII out of logs (S-1 Task 4).

S-1's hard constraint is absolute: *no document content and no PII may ever appear
in log output* — not page text, not extracted field values, not member names or
identifiers, and not a snippet that rode along inside an exception message. A
convention ("remember not to log the record") cannot deliver that, because the
first leak is silent and permanent. So the guarantee is built from two mechanisms
in this module, both of which hold whether or not the call site was careful.

**1. A field-name allowlist** (:data:`SAFE_FIELDS`, :func:`safe_fields`).
Structured logging accepts only pre-approved keys — identifiers, counts,
statuses, timings. ``member_name=…`` or ``page_text=…`` is not rejected loudly at
runtime (logging must never break a batch); it is *dropped*, and the key's **name**
is recorded under ``dropped_fields`` so the omission is visible to whoever reads
the line. Adding a field is a deliberate edit to this list, reviewable in a diff.

**2. A value scrubber** (:func:`redact`).
Every string that reaches a log line — the rendered message, exception text, and
each field value — is passed through pattern redaction and a length cap. This is
the layer that catches what the allowlist cannot: a plain
``logger.info("bad row: %s", text)`` written before this story existed, an
exception whose message embeds a page snippet, or a third-party library logging
something the pipeline handed it. The patterns mirror the D-2 PII policy
(:data:`~backend.config._DEFAULT_PII_PATTERNS`) so "PII" means the same thing here
as it does in extraction.

The length cap matters as much as the patterns: page text is *unstructured*, so no
regex catches all of it, but a 200-character ceiling means a leak can never be a
document. Anything longer is truncated with an explicit marker rather than
silently cut, so a truncated line is never mistaken for a complete one.
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any

#: Replaces a matched PII value. Deliberately distinctive so a grep over logs
#: shows where redaction fired rather than leaving a plausible-looking blank.
REDACTED = "[REDACTED]"

#: Marker appended to a value cut short by :data:`MAX_VALUE_CHARS`.
TRUNCATED = "…[truncated]"

#: Hard ceiling on any single logged string. Operational values (ids, statuses,
#: paths, error classes) fit comfortably; a page of document text does not. This
#: is the backstop for free-form content that no pattern can match.
MAX_VALUE_CHARS = 200

#: Field names structured logging will accept. Everything here is operational —
#: an identifier, a count, a status, or a timing. Nothing here can carry document
#: content or member PII. Keep it alphabetical and keep it justified.
SAFE_FIELDS: frozenset[str] = frozenset(
    {
        # --- identifiers (opaque or system-assigned; never a person) ---------
        "batch_id",
        "classifier_version",
        "connector",
        "correlation_id",
        "engine",
        "instance_id",
        "job_id",
        "page_id",
        "run_id",
        # source_file_id is a SHA-256 of the file's bytes (backend.ingest.
        # compute_source_file_id) — an opaque digest, not a filename.
        "source_file_id",
        "upload_id",
        "worker_id",
        # --- counts ----------------------------------------------------------
        # O-5: how many times a page has failed processing. A plain count of
        # attempts — it says a page is stubborn, never anything about its content.
        "attempts",
        "auto_approved",
        # O-2: how many pages of a run were terminal at the last checkpoint, and how
        # many times the run has been resumed. Both are plain counts of work — the
        # *actor* who triggered a resume is deliberately NOT here: attribution belongs
        # in the compliance audit log (backend.batch.audit), not operational logs.
        "checkpoint_position",
        "count",
        "documents",
        "done",
        "error_count",
        "errors",
        "instances",
        "needs_review",
        "page_count",
        "page_number",
        "pages",
        "pages_done",
        "pages_processed",
        "pages_total",
        "queue_depth",
        "quarantined",
        "remaining",
        "resume_count",
        "reused",
        "rows",
        "source_page_number",
        "total",
        "worker_count",
        # --- status / classification labels ----------------------------------
        # document_type and document_family are taxonomy labels from config
        # (03_TAXONOMY.md) — a fixed vocabulary the client authored, not content
        # read off the page.
        "action",
        "document_family",
        "document_type",
        "exception_reason",
        "outcome",
        "reason",
        "result",
        "review_status",
        "routing_reason",
        "stage",
        "status",
        # --- timing / throughput ---------------------------------------------
        "duration_seconds",
        "elapsed_seconds",
        "finished_at",
        "latency_ms",
        "pages_per_hour",
        "started_at",
        # --- diagnostics (types and flags, never values) ----------------------
        "chain_verified",
        "error_type",
        "format",
        "http_status",
        "method",
        "version",
    }
)

#: Patterns redacted from every logged string. Group 1, when present, is the
#: sensitive span; otherwise the whole match is replaced. Mirrors the D-2 policy
#: in ``backend.config._DEFAULT_PII_PATTERNS``, plus the generic contact
#: identifiers that show up in scanned correspondence.
_PII_PATTERNS: tuple[re.Pattern[str], ...] = (
    # SSN — xxx-xx-xxxx (the D-2 identifier pattern).
    re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    # A labelled member/pension/tax id and its value.
    re.compile(
        r"(?i:member|pension|tax)\s*(?i:id|no\.?|number|#)\s*[:#]?\s*[A-Z0-9-]{4,}"
    ),
    # A labelled personal name — "Name: Jane Doe", "Member Name — John Q. Public".
    re.compile(
        r"(?i:member\s+name|name)\s*[:#\-—]?\s*[A-Z][a-z]+(?:\s+[A-Z][a-z.'-]+){1,3}"
    ),
    # Email address.
    re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),
    # Phone number (US-style, with or without separators).
    re.compile(r"\b(?:\+?1[ .-]?)?\(?\d{3}\)?[ .-]?\d{3}[ .-]?\d{4}\b"),
    # A bare run of 9+ digits — account/claim/member numbers with no label.
    re.compile(r"\b\d{9,}\b"),
)


def redact(
    value: str,
    *,
    extra_patterns: Iterable[re.Pattern[str]] = (),
    max_chars: int = MAX_VALUE_CHARS,
) -> str:
    """Scrub PII patterns from ``value`` and cap its length.

    Applied to every string on its way into a log line — message, exception text,
    and field values alike. ``extra_patterns`` lets a deployment add
    site-specific identifiers (a claim-number format, say) through
    ``observability.redact_patterns`` in ``settings.yaml`` without a code change.

    Truncation happens *after* redaction, so a pattern straddling the cut is
    still caught rather than being sliced into something that no longer matches.
    """
    if not value:
        return value
    scrubbed = value
    for pattern in (*_PII_PATTERNS, *extra_patterns):
        scrubbed = pattern.sub(REDACTED, scrubbed)
    # Idempotent truncation: a value can pass through here twice (a record scrubbed
    # for a foreign handler is then formatted by ours), and truncating an
    # already-truncated string would nest the markers.
    if max_chars > 0 and len(scrubbed) > max_chars and not scrubbed.endswith(TRUNCATED):
        scrubbed = scrubbed[:max_chars] + TRUNCATED
    return scrubbed


def safe_fields(
    fields: Mapping[str, Any],
    *,
    extra_patterns: Iterable[re.Pattern[str]] = (),
    max_chars: int = MAX_VALUE_CHARS,
) -> tuple[dict[str, Any], list[str]]:
    """Split structured fields into ``(approved, dropped_names)``.

    A key outside :data:`SAFE_FIELDS` is dropped — only its *name* survives, in
    the second return value, so the log line can say what it withheld without
    saying what the value was.

    Approved values are still constrained by type: ``str``/``int``/``float``/
    ``bool``/``None`` pass (strings through :func:`redact`), and anything else —
    a ``PageRecord``, a dict, a list of extracted values — is replaced by its
    *type name*. That is what stops ``log_event(..., count=record)`` from
    stringifying a whole record through an approved key, which is the one way the
    allowlist alone could be defeated.
    """
    approved: dict[str, Any] = {}
    dropped: list[str] = []
    for key, value in fields.items():
        if key not in SAFE_FIELDS:
            dropped.append(key)
            continue
        if value is None or isinstance(value, (int, float, bool)):
            approved[key] = value
        elif isinstance(value, str):
            approved[key] = redact(
                value, extra_patterns=extra_patterns, max_chars=max_chars
            )
        else:
            # An approved key carrying an unapproved SHAPE. Keep the diagnostic
            # (which key, what type) and discard the value entirely.
            approved[key] = f"<{type(value).__name__}>"
    return approved, dropped


def compile_extra_patterns(patterns: Iterable[str]) -> tuple[re.Pattern[str], ...]:
    """Compile deployment-supplied redaction regexes (``observability.redact_patterns``).

    A bad regex raises ``re.error`` here, at config-load time, rather than
    silently failing to redact once the service is live.
    """
    return tuple(re.compile(p) for p in patterns)
