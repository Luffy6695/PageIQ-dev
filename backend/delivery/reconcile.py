"""N-COMBINED T6 / O-5 Task 4 — reconciliation report.

Reconciliation is a **certification, not a nice-to-have** (N-COMBINED §4): an
auditor must be able to prove nothing was lost or invented, not merely that most
pages ended up somewhere. This module checks the delivery contract's final rule::

    source pages in == output pages + dropped separators + held-for-review
                       + quarantined + withheld duplicates

with **zero unexplained remainder**. Any mismatch raises
:class:`~backend.errors.ReconciliationError` and fails the package build **loudly**
— a silent shortfall never reaches the repository (N-COMBINED §1 / AC6).

**A withheld duplicate is a category, not a gap** (O-6 AC-O6-6) — for exactly the
same reason quarantine is one, below. A page deliberately kept out of the package
because the destination already has it is neither shipped, nor dropped as a
separator, nor held for review. Without its own term it would read as *lost*, and the
accounting could never close for any wave containing a re-delivery — so the story's
guarantee ("the destination never receives the same document twice") would be
unprovable precisely when it was being honoured. ``duplicate`` is therefore a
first-class accounted bucket with real page ids. Note it is distinct from
``duplicated``, which reports the *error* of one page being accounted for twice.

**Quarantine is a category, not a gap** (O-5 Task 4). A page that failed processing
used to be absent from every term of the equation, which meant the accounting could
not close for any batch containing one: the page was neither shipped, nor dropped,
nor held, so it read as *lost*. Quarantined pages are now a first-class term with a
real count and real page ids, so ``pages in = tagged + review + quarantine`` closes
with nothing unexplained. It is the same equation and the same code path — one more
accounted-for category, not a second report.

The check is by page **identity**, not just by count, so it also catches a page
filed twice or a page that never came from the input — a pure count balance could
hide a "one lost, one duplicated" swap. Page identity is the same
``<source_file_id>#p<page_number>`` the manifest and audit log use, so a failure
names the exact offending pages. Identity is also what makes the quarantine term
*safe*: a page recorded as both shipped and quarantined is caught as
``duplicated`` rather than quietly balancing the totals.

Scope
-----
This module reports and raises; it does not itself split, name, or write files.
:func:`reconcile_pages` is THE calculation; everything else is an adapter onto it:

* :func:`reconcile_report` / :func:`reconcile` — the delivery package (T5) calls
  these on the split it is about to write, so a mismatch aborts the build before
  any document reaches disk.
* :func:`reconcile_run` — a batch run (O-5) reconciles its own pages by disposition
  (tagged / held for review / quarantined) with no split involved.
"""
from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field

from backend.audit import _page_id
from backend.delivery.split import SplitDocument, SplitResult
from backend.errors import ReconciliationError
from backend.models import PageRecord, ReviewStatus

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ReconciliationReport:
    """The outcome of reconciling a run's pages against its delivery package.

    Carries the counts of the contract equation (``pages_in == pages_out +
    dropped + held + quarantined``) plus the specific page ids behind any
    discrepancy, so the report both certifies a clean package and pinpoints a bad
    one. ``skipped`` is a diagnostic: pages the split could not copy (faults) — the
    usual cause of a ``missing`` remainder.

    In the batch view (O-5) the terms read as the spec's wording: ``pages_out`` is
    *tagged*, ``held`` is *review*, and ``quarantined`` is the failed-page category.
    They are the same numbers under one name each, not parallel vocabularies.
    """

    pages_in: int
    pages_out: int
    dropped: int
    held: int
    skipped: int
    # O-5: pages that failed processing and are quarantined with a reason. Defaulted
    # so every pre-O-5 construction still reads as "no quarantined pages".
    quarantined: int = 0
    # O-6 AC-O6-6: pages withheld because the destination already has them. A
    # first-class accounted category for the same reason quarantine is one — a
    # withheld duplicate is neither shipped, nor dropped as a separator, nor held for
    # review, so without its own term it would read as a LOST page and the equation
    # could never close for any wave containing a re-delivery. Defaulted so every
    # pre-O-6 construction still reads as "no duplicates".
    duplicate: int = 0
    # Page ids in the source but not accounted for anywhere (lost pages).
    missing: list[str] = field(default_factory=list)
    # Page ids in the package but not in the source (invented pages).
    extra: list[str] = field(default_factory=list)
    # Page ids accounted for more than once (double-filed pages).
    duplicated: list[str] = field(default_factory=list)
    # The specific quarantined page ids, so the category names its pages exactly as
    # the other terms do — "3 quarantined" is a count; these are the pages.
    quarantined_ids: list[str] = field(default_factory=list)
    # O-6: the specific withheld-duplicate page ids, for the same reason.
    duplicate_ids: list[str] = field(default_factory=list)

    @property
    def accounted(self) -> int:
        """Pages accounted for: output + dropped + held + quarantined + duplicate."""
        return (
            self.pages_out
            + self.dropped
            + self.held
            + self.quarantined
            + self.duplicate
        )

    @property
    def remainder(self) -> int:
        """Unexplained remainder — must be 0 (N-COMBINED AC6)."""
        return self.pages_in - self.accounted

    @property
    def ok(self) -> bool:
        """True when every source page is accounted for exactly once."""
        return (
            self.remainder == 0
            and not self.missing
            and not self.extra
            and not self.duplicated
        )

    def to_dict(self) -> dict:
        """Structured form (for a reconciliation.json artifact / logging)."""
        return {
            "ok": self.ok,
            "pages_in": self.pages_in,
            "pages_out": self.pages_out,
            "dropped": self.dropped,
            "held": self.held,
            "quarantined": self.quarantined,
            "duplicate": self.duplicate,
            "skipped": self.skipped,
            "remainder": self.remainder,
            "missing": self.missing,
            "extra": self.extra,
            "duplicated": self.duplicated,
            "quarantined_ids": self.quarantined_ids,
            "duplicate_ids": self.duplicate_ids,
        }

    def to_text(self) -> str:
        """Human-readable report (also the ReconciliationError message)."""
        lines = [
            f"Reconciliation: {'OK' if self.ok else 'FAILED'}",
            f"  source pages in : {self.pages_in}",
            f"  output pages    : {self.pages_out}",
            f"  dropped         : {self.dropped}",
            f"  held for review : {self.held}",
            f"  quarantined     : {self.quarantined}",
            # "duplicate" (withheld as already-delivered, O-6) is a different fact
            # from "DUPLICATED" below (a page filed twice — an error). The labels are
            # spelled out because the two words are one letter apart.
            f"  duplicate (withheld, already delivered): {self.duplicate}",
            f"  {'-' * 24}",
            f"  accounted       : {self.accounted}",
            f"  equation        : {self.pages_in} = {self.pages_out} + {self.dropped} "
            f"+ {self.held} + {self.quarantined} + {self.duplicate} + {self.remainder} "
            "(remainder must be 0)",
        ]
        if self.skipped:
            lines.append(f"  skipped (faults): {self.skipped}")
        if self.missing:
            lines.append(
                f"  MISSING (in source, not accounted for): {', '.join(self.missing)}"
            )
        if self.extra:
            lines.append(f"  EXTRA (accounted for, not in source): {', '.join(self.extra)}")
        if self.duplicated:
            lines.append(
                "  DUPLICATED (ERROR — same page accounted for more than once): "
                + ", ".join(self.duplicated)
            )
        return "\n".join(lines)


def reconcile_pages(
    *,
    input_ids: Sequence[str],
    out_ids: Sequence[str],
    dropped_ids: Sequence[str] = (),
    held_ids: Sequence[str] = (),
    quarantined_ids: Sequence[str] = (),
    duplicate_ids: Sequence[str] = (),
    skipped: int = 0,
) -> ReconciliationReport:
    """THE reconciliation calculation, over page identities (N-COMBINED T6 / O-5).

    Every caller — a delivery package, a batch run — reduces its own world to these
    id lists and calls this. Keeping one implementation is the point: an equation
    that certifies "nothing was lost or invented" cannot be allowed to exist in two
    versions that might one day disagree about what counts as accounted for.

    A page id appearing in two accounted categories (say shipped *and* quarantined)
    is reported as ``duplicated``, so adding a category can never let a page balance
    the totals twice.
    """
    accounted = Counter(
        [*out_ids, *dropped_ids, *held_ids, *quarantined_ids, *duplicate_ids]
    )
    input_set = set(input_ids)
    accounted_set = set(accounted)

    return ReconciliationReport(
        pages_in=len(input_ids),
        pages_out=len(out_ids),
        dropped=len(dropped_ids),
        held=len(held_ids),
        quarantined=len(quarantined_ids),
        duplicate=len(duplicate_ids),
        skipped=skipped,
        missing=sorted(input_set - accounted_set),
        extra=sorted(accounted_set - input_set),
        duplicated=sorted(pid for pid, count in accounted.items() if count > 1),
        quarantined_ids=sorted(quarantined_ids),
        duplicate_ids=sorted(duplicate_ids),
    )


def reconcile_report(
    records: Sequence[PageRecord],
    split: SplitResult,
    *,
    quarantined_ids: Sequence[str] = (),
) -> ReconciliationReport:
    """Build the :class:`ReconciliationReport` for ``records`` vs ``split`` (no raise).

    ``records`` are the source pages that entered delivery; ``split`` is the
    :class:`~backend.delivery.split.SplitResult` the package is (or will be) built
    from. ``quarantined_ids`` are page ids that failed processing upstream (O-5) and
    therefore never produced a record: they count toward ``pages_in`` *and* toward
    the accounted side, which is what lets a batch containing a failed page still
    reconcile to zero remainder instead of reading as a lost page.

    Reconciliation is by page identity, so it detects lost, duplicated, and invented
    pages — not just a count imbalance. Use :func:`reconcile` to also raise on a
    mismatch.
    """
    input_ids = [
        *(_page_id(r.source_file_id, r.source_page_number) for r in records),
        *quarantined_ids,
    ]
    return reconcile_pages(
        input_ids=input_ids,
        out_ids=_document_ids(split.documents),
        dropped_ids=[
            _page_id(d.source_file_id, d.source_page_number) for d in split.dropped_pages
        ],
        held_ids=_document_ids(split.held_documents),
        quarantined_ids=quarantined_ids,
        # O-6 AC-O6-6: pages the split withheld as already-delivered. Counted here so
        # `remainder == 0` still holds for a wave containing a re-delivery — the page
        # entered delivery (it is in `records`, hence in pages_in) and was
        # deliberately not shipped, which is an accounted outcome, not a loss.
        duplicate_ids=[
            _page_id(d.source_file_id, d.source_page_number)
            for d in getattr(split, "duplicate_pages", ())
        ],
        skipped=len(split.skipped_pages),
    )


def reconcile(
    records: Sequence[PageRecord],
    split: SplitResult,
    *,
    quarantined_ids: Sequence[str] = (),
) -> ReconciliationReport:
    """Reconcile the package's pages, raising loudly on any mismatch (AC6).

    Returns the :class:`ReconciliationReport` when ``source pages in = output +
    dropped + held + quarantined`` holds with zero unexplained remainder and every
    page is accounted for exactly once. Otherwise raises
    :class:`~backend.errors.ReconciliationError` (carrying the report) so the
    package build fails rather than shipping a silent shortfall.
    """
    report = reconcile_report(records, split, quarantined_ids=quarantined_ids)
    if not report.ok:
        logger.error("delivery.reconcile: %s", report.to_text())
        raise ReconciliationError(report.to_text(), report=report)
    logger.info(
        "delivery.reconcile: OK — %d page(s) = %d out + %d dropped + %d held "
        "+ %d quarantined + %d duplicate",
        report.pages_in, report.pages_out, report.dropped, report.held,
        report.quarantined, report.duplicate,
    )
    return report


def reconcile_run(
    page_ids: Sequence[str],
    records: Sequence[PageRecord],
    *,
    quarantined_ids: Sequence[str] = (),
) -> ReconciliationReport:
    """Reconcile a batch run by page disposition (O-5 Task 4) — no raise.

    ``pages in = tagged + review + quarantine``, the exact equation O-5 asks to
    close, computed by :func:`reconcile_pages` like every other reconciliation:

    * ``page_ids`` — every page that entered the run (the durable checkpoint rows,
      not a re-scan of the input, so the "pages in" side is provable).
    * ``records`` — the pages that produced a record, partitioned into *tagged*
      (``pages_out``) and *review* (``held``) by ``review_status``. A page awaiting
      a human is accounted for but not shipped, which is exactly the ``held`` term.
    * ``quarantined_ids`` — the pages that failed with a reason.

    Non-raising, unlike the package build: a run's pages are already durably
    checkpointed by the time this is computed, so turning a *reporting* anomaly into
    a failed run would destroy information rather than protect it. The caller logs
    a non-ok report at ERROR and still writes it — ``ok: false`` in the artifact is
    the loud signal, and nothing has been shipped anywhere to retract.

    An interrupted run does not close, by design: its still-unprocessed pages are in
    ``page_ids`` but in no accounted category, so they surface as ``missing`` and the
    report reads ``ok: false``. That is the honest answer — an unfinished batch has
    not accounted for its pages yet, and must not look like one that has.
    """
    tagged_ids: list[str] = []
    held_ids: list[str] = []
    for record in records:
        pid = _page_id(record.source_file_id, record.source_page_number)
        if record.review_status == ReviewStatus.NEEDS_REVIEW:
            held_ids.append(pid)
        else:
            tagged_ids.append(pid)
    # O-6: a detected duplicate is NOT given its own bucket here, deliberately. In the
    # run view it is `needs_review` (AC-O6-2 holds it for a human), so it is already
    # accounted for in `held_ids` — adding it to a duplicate bucket as well would make
    # it accounted for TWICE and surface as `duplicated`, i.e. as a reconciliation
    # error. The `duplicate` bucket belongs to the *delivery* view
    # (:func:`reconcile_report`), which is where a page is actually withheld from an
    # output tree. Same page, two views, one count each.
    return reconcile_pages(
        input_ids=list(page_ids),
        out_ids=tagged_ids,
        held_ids=held_ids,
        quarantined_ids=quarantined_ids,
    )


def _document_ids(documents: Sequence[SplitDocument]) -> list[str]:
    """Flatten the page identities across a list of split documents."""
    return [
        _page_id(page.source_file_id, page.source_page_number)
        for document in documents
        for page in document.pages
    ]
