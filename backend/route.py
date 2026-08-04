"""C6 — Routing (D-3).

Apply the confidence threshold + configurable always-review rules; split pages
into auto_approved vs needs_review. The Router is the last pipeline stage before
export. See docs/context/05_COMPONENTS.md (C6) and Story D-3.

Acceptance:
  - 100% of pages below threshold OR matching always-review rules go to review.
  - Always-review categories (legal/notary, death benefit, unknown, mixed, ...)
    are config, matched regardless of confidence.
  - Nothing sensitive is EVER silently auto-approved.
  - The routing decision (review_status) AND reason (routing_reason) are recorded
    per page.

Vocabulary reconciliation (D-3 spec -> repo conventions):
  - D-3 CLASSIFICATION_CONFIDENCE_THRESHOLD  -> settings.routing.confidence_threshold
  - D-3 ALWAYS_REVIEW_TYPES                  -> settings.routing.always_review_types
    (plus the pre-existing always_review_families / always_review_exceptions,
    which the repo already ships and which cover the D-3 assumption set)
  - D-3 status auto_filed / needs_review     -> ReviewStatus.AUTO_APPROVED / NEEDS_REVIEW
  - D-3 routing_reason                        -> PageRecord.routing_reason (RoutingReason)
"""
from __future__ import annotations

from backend.config import Settings
from backend.models import ExceptionReason, PageModality, PageRecord, ReviewStatus, RoutingReason

# F-6: human-readable diagnosis attached to a handwritten/mixed page that could not
# be confidently classified, so the review queue explains WHY rather than showing a
# bare "unknown". Does not change the routing decision — only annotates it.
_HANDWRITTEN_UNKNOWN_DETAIL = (
    "handwritten page: OCR recovered insufficient keyword evidence to classify "
    "confidently — needs human read"
)
_HANDWRITTEN_LOW_CONF_DETAIL = (
    "handwritten page: classified from partial OCR evidence, confidence below "
    "auto-approve threshold — confirm"
)


def _always_review_match(record: PageRecord, settings: Settings) -> bool:
    """True if any configured always-review rule matches this page.

    Three complementary rules (any hit -> always-review, regardless of confidence):
      * document_family in always_review_families (sensitive whole families)
      * document_type   in always_review_types    (D-3 ALWAYS_REVIEW_TYPES)
      * exception_reason in always_review_exceptions (unknown/mixed/unreadable/
        boundary_ambiguous — the exception classes the client pins to review)
    Type/family/exception comparisons are case-insensitive so config need not
    match the taxonomy's exact casing.
    """
    routing = settings.routing

    families = {f.casefold() for f in routing.always_review_families}
    if record.document_family.casefold() in families:
        return True

    types = {t.casefold() for t in routing.always_review_types}
    if record.document_type.casefold() in types:
        return True

    if record.exception_reason is not None:
        exceptions = {e.casefold() for e in routing.always_review_exceptions}
        if record.exception_reason.value.casefold() in exceptions:
            return True

    return False


def _ambiguous_pair(record: PageRecord, settings: Settings) -> tuple[str, str] | None:
    """The near-duplicate pair this page's prediction is caught between, else None.

    Bug 2 / V11-M-2 — the baseline cannot reliably separate certain near-duplicate
    types (e.g. Physician Statement / Medical Evidence). When the predicted top type
    is a member of a configured ``ambiguous_type_pairs`` pair, the A-vs-B call is
    only trustworthy if it is BOTH confident AND clearly separated from the other
    member. This flags the page when it is not, i.e. when EITHER:

      * the other pair member is a near-tie competitor — it appears among the
        alternatives within ``ambiguous_margin`` of the top confidence (the classic
        top-2 near-tie the write-up describes); OR
      * the top prediction is below its own auto-approve threshold — the classifier
        is not confident enough for the pick between the two confusable types to be
        relied on (this covers the shipped fixture, where "physician's statement"
        never token-matches the ``physician statement`` keyword, so the competing
        type scores 0 and never reaches the top-2, yet the page is exactly the
        ambiguity we must catch).

    A confident, cleanly-separated prediction of a pair member (top >= threshold,
    no near-tie) is NOT flagged — so this never blanket-reviews the two types.
    Returns the pair in its configured order so the reason names both consistently.
    """
    pair = settings.routing.ambiguous_pair_for(record.document_type)
    if pair is None:
        return None
    a, b = pair
    top = record.document_type.casefold()
    other = b if top == a.casefold() else a
    margin = settings.routing.ambiguous_margin
    top_conf = record.classification_confidence

    # (1) The other member is a near-tie competitor in the alternatives.
    for alt in record.alternatives:
        if alt.document_type.casefold() == other.casefold() and (
            abs(top_conf - alt.confidence) <= margin
        ):
            return pair
    # (2) The top prediction is not confident enough to trust the A-vs-B call.
    if top_conf < settings.routing.threshold_for(record.document_type):
        return pair
    return None


def _is_duplicate(record: PageRecord) -> bool:
    """True when O-6 detected this page's content as a prior instance (AC-O6-2).

    Reads the *facts on the record* rather than any config: either the exception slot
    says ``duplicate``, or a duplicate link was recorded (which happens even when a
    higher-precedence reason — ``blank``/``unreadable`` — won the slot, see
    :func:`backend.tag.resolve_exception`). Both are checked because a duplicate must
    be held whichever of those two shapes it takes.
    """
    return (
        record.exception_reason is ExceptionReason.DUPLICATE
        or record.duplicate_of_page_id is not None
    )


def route(record: PageRecord, settings: Settings) -> ReviewStatus:
    """Decide and record review_status + routing_reason for one page (in place).

    Routing logic (D-3 + V11-M-2):
        needs_review if ANY of:
          - the page is a detected DUPLICATE (O-6 AC-O6-2) — checked FIRST and
            **not configurable**; see the dedicated note below
          - an always-review rule matches (family / type / exception class)
            -> routing_reason = ALWAYS_REVIEW_CATEGORY
          - the predicted type is caught between a configured ambiguous pair
            (:func:`_ambiguous_pair`) -> routing_reason = AMBIGUOUS_TYPE, with
            routing_reason_detail naming both competing types
          - classification_confidence < the effective threshold for this type
            (per-type override if configured, else the global
            settings.routing.confidence_threshold — D-4)
            -> routing_reason = LOW_CONFIDENCE
        otherwise auto_approved, routing_reason = None.

    Precedence: DUPLICATE > ALWAYS_REVIEW_CATEGORY > AMBIGUOUS_TYPE > LOW_CONFIDENCE. A
    sensitive page is flagged as sensitive even when also ambiguous/low-confidence; an
    ambiguous page records the specific ambiguity even when it is also low-confidence
    (the more actionable reason for the reviewer). The record is mutated in place —
    matching how the pipeline assembles the PageRecord incrementally across stages —
    and the resulting ReviewStatus is also returned for callers that want it directly.

    **A duplicate is NEVER auto-approved, and that is not configurable (O-6 AC-O6-2).**
    Every other route to review here is policy an admin can tune: thresholds,
    always-review families/types, the exception classes pinned to review. A duplicate
    is different in kind — auto-approving it would file the same document into the
    destination repository a second time, which is precisely the outcome the whole
    story exists to prevent, and no confidence score is evidence against it (the
    classifier is confident about the page's *type*, which says nothing about whether
    it has been delivered before). So it is checked first, in code, and cannot be
    switched off from ``settings.yaml``. ``routing_reason`` stays
    ``ALWAYS_REVIEW_CATEGORY`` — the closed D-3 enum is a published contract and a
    duplicate genuinely is an always-review category — while
    ``routing_reason_detail`` (set by :func:`backend.tag.apply_duplicate_link`) names
    the prior instance so the reviewer sees *which* document it duplicates.

    **What ``duplicates.on_duplicate`` does and does NOT change.** It selects who
    disposes of a detected duplicate, never whether one may ship:

    * ``review`` (default) — the page goes to a human, who can clear a false positive
      with the ``not_a_duplicate`` correction. The safe default: near matching is
      tuned for precision, but a false positive is still possible and a reviewer is
      the way to catch it.
    * ``exclude`` — the page is dispositioned immediately as ``SKIPPED`` and kept out
      of the delivery package without occupying a reviewer. Chosen by a deployment
      confident enough in matching that hand-confirming every re-delivery in a
      known-overlapping wave is a cost it does not want to pay.

    Under BOTH values the page keeps ``exception_reason: duplicate`` and its link to
    the prior instance, is withheld from the package by the split, and is counted in
    reconciliation's ``duplicate`` bucket — so neither setting can let the same
    document reach the destination twice, and neither discards it silently. The
    difference is a reviewer's queue, not the guarantee.
    """
    # D-4: per-type override wins over the global threshold; unlisted types fall
    # back to routing.confidence_threshold.
    threshold = settings.routing.threshold_for(record.document_type)
    # Reset any detail from a prior routing pass (re-route after a correction). The
    # duplicate detail is re-applied after routing by apply_duplicate_link, so
    # clearing it here cannot lose the link.
    record.routing_reason_detail = None
    if _is_duplicate(record):
        # O-6 AC-O6-2 — never auto-approved, whatever the configuration says. The
        # setting only chooses WHO disposes of it (see the docstring); the page is
        # withheld from delivery either way, on the duplicate link the split reads.
        if getattr(settings, "duplicates", None) is not None and (
            settings.duplicates.on_duplicate == "exclude"
        ):
            # Dispositioned without a human: terminal, so it never enters the review
            # queue, and NOT auto_approved — which would mean "cleared to ship".
            record.review_status = ReviewStatus.SKIPPED
        else:
            record.review_status = ReviewStatus.NEEDS_REVIEW
        record.routing_reason = RoutingReason.ALWAYS_REVIEW_CATEGORY
        return record.review_status
    if _always_review_match(record, settings):
        record.review_status = ReviewStatus.NEEDS_REVIEW
        record.routing_reason = RoutingReason.ALWAYS_REVIEW_CATEGORY
    elif (pair := _ambiguous_pair(record, settings)) is not None:
        record.review_status = ReviewStatus.NEEDS_REVIEW
        record.routing_reason = RoutingReason.AMBIGUOUS_TYPE
        record.routing_reason_detail = f"{pair[0]} / {pair[1]}"
    elif record.classification_confidence < threshold:
        record.review_status = ReviewStatus.NEEDS_REVIEW
        record.routing_reason = RoutingReason.LOW_CONFIDENCE
    else:
        record.review_status = ReviewStatus.AUTO_APPROVED
        record.routing_reason = None

    # F-6: when a handwritten/mixed page goes to review and no more-specific detail
    # was set, explain WHY in reviewer-facing terms instead of a bare "unknown" —
    # distinguishing "OCR couldn't recover enough" from "recovered but low confidence".
    # Purely informational; the routing decision above is unchanged.
    if (
        record.review_status is ReviewStatus.NEEDS_REVIEW
        and record.routing_reason_detail is None
        and record.page_modality in (PageModality.HANDWRITTEN, PageModality.MIXED)
    ):
        if record.exception_reason in (ExceptionReason.UNKNOWN, ExceptionReason.UNREADABLE):
            record.routing_reason_detail = _HANDWRITTEN_UNKNOWN_DETAIL
        else:
            record.routing_reason_detail = _HANDWRITTEN_LOW_CONF_DETAIL

    return record.review_status


def route_all(records: list[PageRecord], settings: Settings) -> list[PageRecord]:
    """Route every record (in place) and return them. Convenience for the batch
    pipeline (C10) and the queue-count assertion in review.export_queue."""
    for record in records:
        route(record, settings)
    return records
