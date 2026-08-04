"""C7 / E-1 — Review workflow (queue export/import for v1).

For v1 the review "workbench" is a file-based loop (05 C7; E-1):

  1. ``export_queue`` writes the ``needs_review`` pages to ``review_queue.jsonl``
     (the C6/D-3 boundary) — each row carries the prediction, confidence,
     alternatives, and a ready-to-use ``page_id`` (``<source_file_id>#p<page>``)
     the reviewer copies straight into ``corrections.csv``.
  2. A reviewer edits a ``corrections.csv`` (columns: ``page_id``, ``action``
     [``confirm``|``correct``|``reject``], ``corrected_type``, ``reviewer_id``).
  3. :class:`ReviewImporter` / :func:`import_corrections` merges those corrections
     back into the page records: ``confirm``/``correct`` set
     ``review_status=reviewed`` (a ``correct`` also applies a taxonomy-validated
     ``document_type``, B-2); ``reject`` sets ``review_status=rejected`` and leaves
     the type untouched. Each sets ``reviewer_id`` / ``review_timestamp`` and
     appends a ``reviewed`` / ``corrected`` / ``rejected`` event to the audit
     log (E-3).

The export/import interface is deliberately data-model-only so a web UI can
replace the CSV without changing anything downstream.

Acceptance (05 C7 + E-1):
  - A reviewer can resolve a page without IT involvement.
  - Every action audited (delegates to audit.py / C9).
"""
from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

from backend.audit import AuditWriter, _page_id
from backend.config import Taxonomy
from backend.corrections import CorrectionsStore
from backend.errors import CorrectionsError
from backend.models import (
    AuditAction,
    AuditEvent,
    ExceptionReason,
    PageRecord,
    ReviewStatus,
)


def export_queue(
    records: list[PageRecord],
    path: Path,
    *,
    resolve_duplicates: bool = True,
) -> int:
    """Write every ``needs_review`` page to the review queue file (D-3 Task 3).

    One JSON object per line (JSONL), each the full validated page record so the
    E-1 review workflow sees the prediction, confidence, alternatives, and the
    ``routing_reason`` that sent the page to review. Records are written in input
    order; the parent directory is created if needed. Returns the number of rows
    written.

    Guarantees (D-3 acceptance — "100% of qualifying pages reach the queue; none
    are silently dropped"): the count written equals the number of
    ``needs_review`` records in ``records``. This is asserted before returning so
    a serialization gap can never silently drop a qualifying page.

    **O-6 AC-O6-5 — the prior instance is resolvable, not just referenced.** For a
    page flagged ``duplicate``, an extra ``duplicate_of`` block is attached carrying
    the prior instance's page id, wave, run, document instance and — when that wave
    was packaged — its package path. The record itself only stores the two
    identifiers; the rest is read from the fingerprint store, so the reviewer can
    *reach* the original instead of being told one exists. Resolution is best-effort:
    if the store is unavailable the queue is still written with the identifiers the
    record carries, because a reviewer with a page id is better served than one with
    an error. Pass ``resolve_duplicates=False`` to skip the lookup entirely.
    """
    queue = [r for r in records if r.review_status is ReviewStatus.NEEDS_REVIEW]

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    links = (
        _resolve_duplicate_links(queue)
        if resolve_duplicates
        else {}
    )

    written = 0
    with path.open("w", encoding="utf-8") as fh:
        for record in queue:
            # ``page_id`` is written first (additive; NOT part of the PageRecord
            # model) so a reviewer can copy it straight into corrections.csv,
            # which is keyed on ``<source_file_id>#p<page>`` — no hand-deriving.
            row = {"page_id": page_id_of(record), **record.model_dump(mode="json")}
            link = links.get(record.duplicate_of_page_id or "")
            if link is not None:
                # Additive, like page_id: the queue is a reviewer-facing view, not the
                # 04 export schema, so it may carry more than the record does.
                row["duplicate_of"] = link
            fh.write(json.dumps(row, ensure_ascii=False))
            fh.write("\n")
            written += 1

    # Post-write assertion: exactly the qualifying pages reached the queue.
    if written != len(queue):  # pragma: no cover - defensive; loop can't diverge
        raise RuntimeError(
            f"review queue write dropped pages: wrote {written} of {len(queue)} "
            f"needs_review record(s)"
        )
    return written


def _resolve_duplicate_links(records: list[PageRecord]) -> dict[str, dict]:
    """Resolve ``duplicate_of_page_id`` -> the prior instance's full detail (AC-O6-5).

    One batched lookup for the whole queue rather than one per page: a wave whose
    re-delivery flagged 40 000 duplicates must not issue 40 000 queries to build its
    review queue.

    Best-effort by design — see :func:`export_queue`. Any failure yields an empty map
    and the queue is written from the identifiers the records already carry, because
    the reviewer's ability to work must not depend on the fingerprint store being up.
    """
    wanted = {r.duplicate_of_page_id for r in records if r.duplicate_of_page_id}
    if not wanted:
        return {}
    try:
        from backend.batch.fingerprints import FingerprintStore

        store = FingerprintStore()
    except Exception:  # noqa: BLE001 - the queue must still be written
        return {}
    resolved: dict[str, dict] = {}
    try:
        for page_id in wanted:
            row = store.get(page_id)
            if row is None:
                continue
            resolved[page_id] = {
                "page_id": row.page_id,
                "wave_id": row.wave_id,
                "run_id": row.run_id,
                "document_instance_id": row.document_instance_id,
                "source_file_id": row.source_file_id,
                "source_file_name": row.source_file_name,
                "source_page_number": row.source_page_number,
                "first_seen_at": row.first_seen_at,
                "packaged": bool(row.packaged),
                "package_path": row.package_path,
            }
    except Exception:  # noqa: BLE001 - partial resolution is still useful
        pass
    finally:
        store.close()
    return resolved


def page_id_of(record: PageRecord) -> str:
    """The corrections-file / audit page identifier for a record.

    Matches the E-3 audit ``page_id`` scheme (``<source_file_id>#p<page>``) so a
    reviewer can copy an id straight from the queue/audit into ``corrections.csv``.
    """
    return _page_id(record.source_file_id, record.source_page_number)


# Corrections CSV schema (E-1 Task 2). ``corrected_type`` is required only for a
# ``correct`` action; ``confirm`` accepts the prediction as-is; ``reject`` marks a
# page the reviewer refuses (E-3 logs a ``rejected`` audit event).
CORRECTIONS_COLUMNS = ("page_id", "action", "corrected_type", "reviewer_id")
# ``skip`` (H-1) defers a page: recorded/audited like the others but leaves the
# prediction untouched, so the page can be reset back into the queue later.
#
# O-6 AC-O6-8 — the duplicate override, in both directions:
# * ``not_a_duplicate`` clears a duplicate flag the detector raised (a false
#   positive: two members' copies of the same form, say), returning the page to the
#   normal flow so it can be delivered.
# * ``mark_duplicate`` flags a duplicate the detector MISSED, so a reviewer who can
#   see it is a re-delivery can keep it out of the package.
# Both are audited like any other correction — an override changes what reaches the
# destination repository, so "who decided this page was not a duplicate" has to stay
# answerable.
_VALID_ACTIONS = (
    "confirm", "correct", "reject", "skip", "not_a_duplicate", "mark_duplicate",
)


class ReviewImporter:
    """Merge a reviewer ``corrections.csv`` back into page records (E-1).

    Validates the CSV schema and every row (known ``page_id``, valid ``action``,
    ``corrected_type`` present in the taxonomy for corrections), applies the valid
    corrections in place, and appends an audit event per applied correction. All
    invalid rows are aggregated into a single :class:`CorrectionsError` — the
    reviewer sees every problem at once — and, by default, NO change is applied
    when any row is invalid (atomic), so a partially-bad file never leaves records
    half-updated. Pass ``strict=False`` to apply the valid rows and still report
    the invalid ones.
    """

    def __init__(
        self,
        taxonomy: Taxonomy,
        *,
        audit_writer: AuditWriter | None = None,
        corrections_store: CorrectionsStore | None = None,
        snippets: dict[str, str] | None = None,
        strict: bool = True,
        actor: str | None = None,
    ) -> None:
        self.taxonomy = taxonomy
        self.audit_writer = audit_writer
        # M/T6: the authenticated actor. When set, it is the reviewer identity for
        # EVERY row — the CSV's ``reviewer_id`` column is ignored (and not required),
        # so a client- or file-supplied identity is never trusted (AC5). When None,
        # the legacy behaviour holds: identity comes from the CSV's reviewer_id.
        self.actor = actor
        # E-2: when provided, every applied correction is persisted here (last
        # write wins) so it can feed back to the classifier as a labelled dataset.
        self.corrections_store = corrections_store
        # E-2: optional page_id -> page-text map, so a persisted correction carries
        # a text_snippet for classifier feedback. Empty/absent -> snippet stays "".
        self.snippets = snippets or {}
        self.strict = strict
        # Map casefolded type -> canonical taxonomy name, so a corrected_type is
        # validated case-insensitively but stored in the taxonomy's canonical form.
        self._valid_types = {
            t.name.casefold(): t.name for fam in taxonomy.families for t in fam.types
        }
        # Map casefolded type -> its family, so a correction updates document_family
        # too (a corrected type may belong to a different family — the routing
        # always_review_families check and the UI family label must both follow it).
        self._family_of = {
            t.name.casefold(): fam.name for fam in taxonomy.families for t in fam.types
        }

    def import_corrections(
        self,
        records: list[PageRecord],
        corrections_path: Path | str,
        *,
        review_timestamp: datetime | None = None,
    ) -> list[PageRecord]:
        """Apply corrections from ``corrections_path`` to ``records`` (in place)."""
        rows = self._read_rows(Path(corrections_path))
        by_id = {page_id_of(r): r for r in records}
        review_ts = review_timestamp or datetime.now(timezone.utc)

        planned: list[tuple[PageRecord, dict]] = []
        failures: list[str] = []
        for lineno, row in rows:
            error = self._validate_row(row, by_id)
            if error is not None:
                failures.append(f"[row {lineno}] {error}")
                continue
            planned.append((by_id[row["page_id"]], row))

        # Atomic in strict mode: any invalid row aborts before mutating records.
        if failures and self.strict:
            raise CorrectionsError(
                f"{len(failures)} correction row(s) rejected; no changes applied:\n"
                + "\n".join(failures),
                errors=failures,
            )

        for record, row in planned:
            self._apply(record, row, review_ts)

        if failures:  # non-strict: valid rows applied, invalid ones still reported
            raise CorrectionsError(
                f"{len(planned)} correction(s) applied; {len(failures)} row(s) "
                f"rejected:\n" + "\n".join(failures),
                errors=failures,
            )
        return records

    # ------------------------------------------------------------- internals
    def _read_rows(self, path: Path) -> list[tuple[int, dict]]:
        if not path.exists():
            raise CorrectionsError(f"corrections file not found: {path}")
        with path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            header = reader.fieldnames
            if header is None:
                return []  # empty file -> no corrections (valid no-op)
            # When an authenticated actor is supplied (M/T6), identity comes from it,
            # so the reviewer_id column is neither required nor read.
            required = [
                c for c in CORRECTIONS_COLUMNS
                if not (c == "reviewer_id" and self.actor is not None)
            ]
            missing = [c for c in required if c not in header]
            if missing:
                raise CorrectionsError(
                    f"corrections CSV missing required column(s) {missing} in {path}; "
                    f"expected header: {list(CORRECTIONS_COLUMNS)}"
                )
            # enumerate from 2: row 1 is the header line.
            return [
                (lineno, {k: (v or "").strip() for k, v in row.items()})
                for lineno, row in enumerate(reader, start=2)
            ]

    def _validate_row(self, row: dict, by_id: dict[str, PageRecord]) -> str | None:
        """Return an error string for an invalid row, else None."""
        page_id = row.get("page_id", "")
        action = row.get("action", "").casefold()
        reviewer_id = row.get("reviewer_id", "")
        corrected = row.get("corrected_type", "")

        if not page_id:
            return "missing page_id"
        if page_id not in by_id:
            return f"unknown page_id {page_id!r} (no matching page record)"
        # Identity from the authenticated actor (M/T6) overrides the file; only when
        # there is no actor is the CSV's reviewer_id the source and thus required.
        if self.actor is None and not reviewer_id:
            return f"missing reviewer_id for page_id {page_id!r}"
        if action not in _VALID_ACTIONS:
            return (
                f"invalid action {row.get('action')!r} for page_id {page_id!r} "
                f"(expected one of {_VALID_ACTIONS})"
            )
        if action == "correct":
            if not corrected:
                return f"correct action for page_id {page_id!r} requires a corrected_type"
            if corrected.casefold() not in self._valid_types:
                return (
                    f"corrected_type {corrected!r} for page_id {page_id!r} is not a "
                    f"known taxonomy type"
                )
        if action == "not_a_duplicate":
            # O-6 AC-O6-8: refuse to "clear" a page that was never flagged. Silently
            # accepting it would report a successful override that changed nothing,
            # leaving the reviewer believing they had acted on the right page — most
            # likely they mistyped the page id.
            record = by_id[page_id]
            if (
                record.exception_reason is not ExceptionReason.DUPLICATE
                and record.duplicate_of_page_id is None
            ):
                return (
                    f"page_id {page_id!r} is not flagged as a duplicate "
                    f"(exception_reason={getattr(record.exception_reason, 'value', None)!r}); "
                    "there is nothing to clear"
                )
        return None

    def _apply(self, record: PageRecord, row: dict, review_ts: datetime) -> None:
        action = row["action"].casefold()
        # M/T6: the authenticated actor is authoritative; fall back to the CSV's
        # reviewer_id only when no actor was supplied (legacy/direct-CSV callers).
        reviewer_id = self.actor if self.actor is not None else row.get("reviewer_id", "")
        previous_type = record.document_type

        if action == "correct":
            # Store the canonical taxonomy casing, not the reviewer's raw input,
            # and move the record to the corrected type's family (may differ).
            key = row["corrected_type"].casefold()
            record.document_type = self._valid_types[key]
            record.document_family = self._family_of[key]
            record.review_status = ReviewStatus.REVIEWED
            audit_action = AuditAction.CORRECTED
        elif action == "reject":
            # E-3: the reviewer refuses this page (bad scan, misfiled, not a real
            # document). The prediction is left untouched — a reject is not a
            # ground-truth label — but the page is marked REJECTED and the action
            # is audited so the disposition is provable and it never re-enters the
            # review queue as "needs_review".
            record.review_status = ReviewStatus.REJECTED
            audit_action = AuditAction.REJECTED
        elif action == "skip":
            # H-1: the reviewer defers the page ("come back later"). Like a reject,
            # the prediction is left untouched and it yields no ground-truth label —
            # but SKIPPED is not a refusal: the page can be reset back into the
            # queue and re-reviewed. Recorded + audited so the deferral is visible
            # in the output and survives a reload.
            record.review_status = ReviewStatus.SKIPPED
            audit_action = AuditAction.SKIPPED
        elif action == "not_a_duplicate":
            # O-6 AC-O6-8: the reviewer overrules a duplicate flag. Clearing the
            # LINK FIELDS as well as the exception reason is what actually returns the
            # page to the normal flow: delivery withholds a page on either signal
            # (see backend.delivery.split._duplicate_keys), and Route refuses to
            # auto-approve on either (backend.route._is_duplicate), so leaving one set
            # would keep the page withheld while claiming it had been cleared.
            record.exception_reason = None
            record.duplicate_of_page_id = None
            record.duplicate_of_wave_id = None
            record.duplicate_similarity = None
            record.routing_reason_detail = None
            # REVIEWED, not AUTO_APPROVED: a human decided this page, and the E-1
            # contract is that a human-dispositioned page is terminal. It now flows
            # into the package like any other reviewed page.
            record.review_status = ReviewStatus.REVIEWED
            audit_action = AuditAction.CORRECTED
        elif action == "mark_duplicate":
            # O-6 AC-O6-8, the reverse direction: a duplicate the detector missed
            # (near-duplicate matching is deliberately tuned for precision over
            # recall, so misses are the expected residue — see backend/duplicates.py).
            # The reviewer's judgement stands in for a fingerprint match, so there is
            # no prior page id to record unless the CSV supplies one.
            record.exception_reason = ExceptionReason.DUPLICATE
            prior = row.get("corrected_type", "") or None
            if prior:
                # `corrected_type` doubles as "the page id this duplicates" for this
                # action — validated as a page id (not a taxonomy type) in _validate_row.
                record.duplicate_of_page_id = prior
            record.review_status = ReviewStatus.REVIEWED
            record.routing_reason_detail = (
                "flagged as a duplicate by reviewer "
                f"{self.actor if self.actor is not None else row.get('reviewer_id', '')}"
                + (f"; duplicates page {prior}" if prior else "")
            )
            audit_action = AuditAction.CORRECTED
        else:  # confirm — accept the prediction as-is
            record.review_status = ReviewStatus.REVIEWED
            audit_action = AuditAction.REVIEWED

        record.reviewer_id = reviewer_id
        record.review_timestamp = review_ts

        # Neither a reject nor a skip is persisted as a labelled correction: the
        # reviewer refused or deferred the page rather than affirming a type, so
        # feeding it back would poison the E-2 training dataset. Only confirm/correct
        # yield a validated ground-truth label.
        #
        # The O-6 duplicate overrides are excluded for the same reason: "this is (not)
        # a re-delivery" is a statement about the document's *delivery history*, not
        # about its type. Persisting it as a type label would teach the classifier
        # from a decision that never concerned the type at all.
        if (
            action not in ("reject", "skip", "not_a_duplicate", "mark_duplicate")
            and self.corrections_store is not None
        ):
            # Persist the reviewed label (E-2). ``corrected_type`` is the
            # post-review type — for a ``confirm`` it equals the prediction, for a
            # ``correct`` it is the reviewer's type — so the exported dataset
            # carries a validated ground-truth label either way. Keyed by page_id,
            # so re-reviewing a page overwrites its earlier correction.
            self.corrections_store.persist(
                page_id_of(record),
                corrected_type=record.document_type,
                reviewer_id=reviewer_id,
                original_type=previous_type,
                timestamp=review_ts,
                text_snippet=self.snippets.get(page_id_of(record)),
            )

        if self.audit_writer is not None:
            self.audit_writer.append(
                AuditEvent(
                    timestamp=review_ts,
                    source_file_id=record.source_file_id,
                    source_page_number=record.source_page_number,
                    action=audit_action,
                    from_value=previous_type,
                    to_value=record.document_type,
                    actor=reviewer_id,
                    confidence=record.classification_confidence,
                )
            )


def import_corrections(
    records: list[PageRecord],
    corrections_path: Path | str,
    *,
    taxonomy: Taxonomy | None = None,
    audit_writer: AuditWriter | None = None,
    corrections_store: CorrectionsStore | None = None,
    snippets: dict[str, str] | None = None,
    strict: bool = True,
    review_timestamp: datetime | None = None,
    actor: str | None = None,
) -> list[PageRecord]:
    """Apply reviewer corrections; update review fields; emit audit events (E-1).

    Convenience wrapper over :class:`ReviewImporter`. ``taxonomy`` is required to
    validate ``corrected_type`` (loaded from config if omitted). Updates
    ``review_status`` / ``reviewer_id`` / ``review_timestamp`` on each corrected
    record and, when ``audit_writer`` is given, appends a ``reviewed`` /
    ``corrected`` event per applied correction. When ``corrections_store`` is given
    (E-2), each applied correction is also persisted for classifier feedback.
    Corrections feed back to C3 over time via the audit trail + the updated records.

    ``actor`` (M/T6): when set, it is the authenticated reviewer for every row and
    the CSV's ``reviewer_id`` is ignored (and no longer required). When ``None``,
    identity is read from the CSV's ``reviewer_id`` column as before.
    """
    if taxonomy is None:
        from backend.config import load_taxonomy

        taxonomy = load_taxonomy()
    return ReviewImporter(
        taxonomy,
        audit_writer=audit_writer,
        corrections_store=corrections_store,
        snippets=snippets,
        strict=strict,
        actor=actor,
    ).import_corrections(records, corrections_path, review_timestamp=review_timestamp)
