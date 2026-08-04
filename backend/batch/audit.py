"""Audit trail integration for batch run + page lifecycle events (O-2, O-5).

A resume is an operator decision that changes a run's outcome, so it belongs in the
compliance audit log rather than the operational log (the S-1 distinction: stage
progress and queue depth are operational noise; "a human decided to restart this
archive run from page 4,812" is a fact someone may need to reconstruct later). The
same reasoning covers O-5: a page that was quarantined and later retried must stay
answerable to "prove how this page was handled" — the guarantee cannot hold only
for pages that classified cleanly.

Every entry rides the existing :class:`~backend.audit.AuditWriter` substrate — the
same append-only, hash-chained ``audit.db`` the sequential pipeline (G-1) writes —
with no one-off format and no second log for these event types.

The batch path is the one used at archive scale, so it is the path whose audit
trail matters most (S-4) — and until S-4 it was the path that barely had one. A
``docsort run`` produced a hash-chained ``audit.db`` with one ``classified`` entry
per page and logged ``chain_verified``; ``docsort-batch start`` produced page
records, rollups, and a review queue, and the only audit entry anywhere in the
batch path was O-2's ``run_resumed`` note. The risk was exactly inverted: the
2M-page path was the one with no tamper-evident trail.

This module is now the batch path's whole audit surface, and it rides the same
:class:`~backend.audit.AuditWriter` substrate as the sequential pipeline — same
append-only hash chain, same ``verify_chain()``, same scope derivation — so the two
paths are not two audit implementations that can drift.

Two event types, with deliberately different failure semantics:

**``classified`` — one per page, NOT best-effort.** Written by
:meth:`backend.batch.store.CheckpointStore.commit_page_result` inside the SAME
transaction as the page's result and its ``done`` checkpoint (see
:func:`classified_event`). A crash can therefore never leave a page recorded as
processed with its audit entry missing, or an audit entry for a page whose result
was rolled back. If the audit append fails, the page is not committed and gets
reprocessed — for a compliance log that is the correct trade: a redone page costs
CPU, an unlogged page costs the trail.

**``run_resumed`` — one per resume, best-effort.** See :func:`record_resume`.

====================  ===========  ================  ==================  ================
``action``            ``page_id``  ``from_value``    ``to_value``        ``outcome``
====================  ===========  ================  ==================  ================
``classified``        the page     NULL              the predicted type  NULL
``run_resumed``       NULL         checkpoint pos    the run id          ``resumed#N``
``page_quarantined``  the page     failed stage      failure reason      ``quarantined#N``
``page_retried``      the page     prior reason      the run id          ``retry#N``
====================  ===========  ================  ==================  ================

``actor_id`` is who/what triggered the event (see :mod:`backend.auth.actor`) — the
classifier version for ``classified``, the operator for the rest. ``confidence``
carries the classification confidence for ``classified`` and is NULL for every other
action, none of which are classification decisions.

The writer targets the *run's own* ``audit.db`` under its output directory, which
is where the rest of that run's audit history already lives — so a run's audit
trail stays continuous across an interruption instead of splitting across two logs.

**Failure policy splits on that distinction.** ``classified`` is transactional, as
above. Every *other* recorder here is best-effort: the work being recorded has
already been authorized and durably committed, so a failure to write the *note* must
not undo or block it. Those failures are logged at ERROR so they stay visible rather
than swallowed.

Scope: a run's chain is keyed by its output directory
(:func:`~backend.audit.scope_for_output_dir`), the same rule the sequential
pipeline uses — so a run's trail stays continuous across an interruption, and a
batch run's audit is queryable exactly like a sequential run's.
"""
from __future__ import annotations

import logging
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

from backend.audit import (
    AUDIT_DB_FILENAME,
    AuditWriter,
    event_to_row,
    export_run_audit,
    open_run_audit,
    scope_for_output_dir,
)
from backend.batch.quarantine import FailureRecord
from backend.models import AuditAction, AuditEvent, PageRecord
from backend.observability import log_event

logger = logging.getLogger(__name__)


def audit_db_path(run_output_dir: Path) -> Path:
    """Path to a run's portable audit copy inside its output directory.

    Since S-3 this file is an *export* of the run's chain, not the system of record
    (which is the shared ``audit_log`` table). It is still written for every run:
    it is what an operator hands to an auditor and what the retention sweep ages out.
    """
    return Path(run_output_dir) / AUDIT_DB_FILENAME


def run_scope(run_output_dir: Path | str) -> str:
    """The audit scope for a batch run, derived from its output directory."""
    return scope_for_output_dir(run_output_dir)


def classified_event(
    record: PageRecord, *, classified_at: datetime | None = None
) -> AuditEvent:
    """The ``classified`` audit event for one page — identical to the sequential path's.

    Field-for-field what :meth:`backend.orchestrator.Pipeline._write_outputs`
    appends (actor = classifier version, to_value = predicted type, confidence = the
    classification confidence), because "the batch path produces the same audit
    trail" has to mean the same *entries*, not merely entries of the same shape.

    ``classified_at`` defaults to the record's own timestamp so a resumed run's
    entries carry the run timestamp the page was actually classified under, rather
    than the wall-clock of whichever resume happened to commit them.
    """
    return AuditEvent(
        timestamp=classified_at or record.classified_at or datetime.now(timezone.utc),
        source_file_id=record.source_file_id,
        source_page_number=record.source_page_number,
        action=AuditAction.CLASSIFIED,
        from_value=None,
        to_value=record.document_type,
        actor=record.classifier_version,
        confidence=record.classification_confidence,
    )


def classified_row(
    record: PageRecord, *, classified_at: datetime | None = None
) -> dict:
    """:func:`classified_event` pre-rendered to stored columns.

    The store appends inside its own transaction, so it takes the row rather than
    the event — built here, by the same helper the writer would use, so a batch
    entry cannot diverge from a sequential one by way of a second row builder.
    """
    return event_to_row(classified_event(record, classified_at=classified_at))


def run_audit_writer(run_output_dir: Path | str, store=None) -> AuditWriter:
    """The audit writer for a run — bound to ``store``'s engine when one is given.

    ``store`` is the run's :class:`~backend.batch.store.CheckpointStore`. Passing it
    is how the batch path guarantees its audit chain lives on the SAME engine as its
    checkpoints: a store built with an explicit path (test isolation) would otherwise
    checkpoint to one database while these helpers read the shared one, and the S-4
    atomic commit would be atomic across nothing.

    Every writer in the batch path comes from here — the resume note, the quarantine
    and retry notes, chain verification, and the export. There is deliberately no
    second way to open one: a helper that reached for the shared engine directly
    would silently ignore the ``store`` its caller passed, which is exactly the
    scope-leak this function exists to prevent.
    """
    if store is not None:
        return store.audit_writer(run_scope(run_output_dir))
    return open_run_audit(run_output_dir)


def verify_run_chain(run_output_dir: Path | str, store=None) -> bool:
    """Recompute a batch run's hash chain end-to-end (S-4 AC3).

    Called at run finalize so a batch run reports ``chain_verified`` exactly as
    ``docsort run`` does. Raises :class:`~backend.audit.ChainIntegrityError` on a
    broken link rather than returning False — a broken chain is an incident, not a
    metric.
    """
    writer = run_audit_writer(run_output_dir, store)
    try:
        return writer.verify_chain()
    finally:
        writer.close()


def export_run_chain(run_output_dir: Path | str, store=None) -> Path:
    """Write the run's portable ``audit.db`` from its chain (S-3/S-4)."""
    run_output_dir = Path(run_output_dir)
    run_output_dir.mkdir(parents=True, exist_ok=True)
    if store is None:
        return export_run_audit(run_output_dir)
    writer = run_audit_writer(run_output_dir, store)
    try:
        return writer.export_to_file(audit_db_path(run_output_dir))
    finally:
        writer.close()


def record_resume(
    run_output_dir: Path,
    run_id: str,
    *,
    actor: str,
    checkpoint_position: int,
    resume_count: int,
    now: datetime | None = None,
    store=None,
) -> None:
    """Append the ``run_resumed`` audit entry for a resume (O-2 AC / TC-O2-07).

    Best-effort **by design, and unlike the per-page ``classified`` entry**: the
    resume itself has already been authorized and the checkpoint is durable, so a
    failure to write the audit *note about* the resume must not abort work that is
    otherwise correct and about to proceed. The failure is logged at ERROR so it is
    visible rather than swallowed.

    The distinction from :func:`classified_event` is the point. A ``classified``
    entry is the audit record *of the work itself* — losing it while keeping the
    work would make the trail incomplete about what was classified, so it is
    committed atomically with the work and blocks it on failure. A ``run_resumed``
    entry is metadata about an operator action whose effects are already recorded in
    the run row (``resume_count``/``last_resumed_by``), so blocking a valid resume on
    it would trade a real outcome for a redundant note.
    """
    event = AuditEvent(
        timestamp=now or datetime.now(timezone.utc),
        # Run-scoped: no source page, so the stored page_id is NULL.
        source_file_id=None,
        source_page_number=None,
        action=AuditAction.RUN_RESUMED,
        from_value=str(checkpoint_position),
        to_value=run_id,
        actor=actor,
        confidence=None,
        outcome=f"resumed#{resume_count}",
    )
    writer = run_audit_writer(run_output_dir, store)
    try:
        _append(writer, event, run_id=run_id, event_name="batch.resume.audit_failed")
    finally:
        writer.close()


def record_quarantine(
    writer: AuditWriter,
    run_id: str,
    *,
    source_file_id: str,
    source_page_number: int,
    failure: FailureRecord,
    attempt: int,
    actor: str,
    now: datetime | None = None,
) -> None:
    """Append the ``page_quarantined`` entry for a failed page (O-5 Task 5).

    Page-scoped, so the entry is reachable by ``page_id`` alongside that page's
    ``classified``/``reviewed`` history — a quarantine is one more thing that
    happened to the page, not a separate kind of record. The failure *category*
    (not the free-text detail) is what lands in the log: the detail can quote the
    page content that broke the stage, and it is already on the checkpoint row for
    an operator who needs it.

    Takes an open ``writer`` rather than a directory because this fires once per
    failed page inside the worker pool (see :func:`open_run_audit`).
    """
    event = AuditEvent(
        timestamp=now or datetime.now(timezone.utc),
        source_file_id=source_file_id,
        source_page_number=source_page_number,
        action=AuditAction.PAGE_QUARANTINED,
        from_value=failure.stage.value,
        to_value=failure.reason.value,
        actor=actor,
        confidence=None,
        # The ordinal is what makes a repeated failure visible as a repeat rather
        # than as an indistinguishable second note (O-5 Task 3 / TC-O5-06).
        outcome=f"quarantined#{attempt}",
    )
    _append(writer, event, run_id=run_id, event_name="batch.quarantine.audit_failed")


def record_retries(
    run_output_dir: Path,
    run_id: str,
    pages: Sequence[tuple[str, int, str, int]],
    *,
    actor: str,
    now: datetime | None = None,
    store=None,
) -> int:
    """Append one ``page_retried`` entry per retried page; return the count (O-5 Task 5).

    ``pages`` is ``(source_file_id, source_page_number, prior_reason, attempt)`` per
    page — the reason it *was* quarantined for and how many times it had failed, so
    the log says what is being retried and not merely that a retry happened.

    Written before the pages are reprocessed, mirroring the resume entry (O-2): the
    recorded facts are the ones true at the moment of the operator's decision, and a
    retry can never run un-audited because the note came after the work.
    """
    if not pages:
        return 0
    stamp = now or datetime.now(timezone.utc)
    writer = run_audit_writer(run_output_dir, store)
    written = 0
    try:
        for source_file_id, source_page_number, prior_reason, attempt in pages:
            event = AuditEvent(
                timestamp=stamp,
                source_file_id=source_file_id,
                source_page_number=source_page_number,
                action=AuditAction.PAGE_RETRIED,
                from_value=prior_reason,
                to_value=run_id,
                actor=actor,
                confidence=None,
                outcome=f"retry#{attempt}",
            )
            if _append(
                writer, event, run_id=run_id, event_name="batch.retry.audit_failed"
            ):
                written += 1
    finally:
        writer.close()
    return written


def _append(
    writer: AuditWriter, event: AuditEvent, *, run_id: str, event_name: str
) -> bool:
    """Append one entry best-effort; return whether it landed.

    ONE definition of the "never block the operation on its own audit note" policy,
    shared by every recorder here so they cannot drift into handling a failed write
    three different ways.
    """
    try:
        writer.append(event)
        return True
    except Exception as exc:  # noqa: BLE001 - never block valid work on the note
        log_event(
            logger,
            logging.ERROR,
            event_name,
            run_id=run_id,
            error_type=type(exc).__name__,
            exc_info=True,
        )
        return False
