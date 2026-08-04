"""C5 — Tagging.

Assemble the full PageRecord (04_DATA_MODEL.md); detect optional fields; set
exception reasons. See docs/context/05_COMPONENTS.md (C5).

C5 is the one place that merges the per-stage hand-off objects (ingest's
``PageHandle``, extract's ``ExtractedPage`` + ``LayoutFeatures``, classify's
``ClassificationResult``, segment's instance grouping) into the single 04-schema
``PageRecord`` that Route (C6) and Export (F-1) consume. It owns no policy of its
own: it does not decide routing (C6) and does not run its own PII/date extractor —
it only assembles from upstream signals, applies safe pre-route defaults, and
gates PII behind config. The document date is parsed upstream by Extract (C2,
config-driven patterns) and read off ``LayoutFeatures`` here.

Acceptance:
  - Every REQUIRED field populated for every page; the record passes
    ``PageRecord.model_validate`` (the D-1 exit check) with no error.
  - Optional PII fields (member_identifier, member_name) stay None unless
    ``settings.pii`` enables them (D-2). The extractor runs in the orchestrator's
    tag step; the gate here is the contract so enabling policy is the only thing
    that could ever populate them.
  - Fill form_code / form_revision / document_date / signature_present /
    notary_present / ocr_quality_score from the layout signals where present;
    safe defaults (None / UNKNOWN) else.
"""
from __future__ import annotations

from datetime import datetime

from backend.config import Settings
from backend.models import (
    ClassificationResult,
    ExceptionReason,
    ExtractedPage,
    PageRecord,
    ReviewStatus,
    TriState,
)


def _first(values: list[str]) -> str | None:
    """First non-empty candidate from a layout signal list, else None."""
    for value in values:
        if value:
            return value
    return None


def resolve_exception(
    *,
    classifier_reason: ExceptionReason | None,
    boundary_reason: str | None = None,
    low_quality: bool = False,
    boundary_ambiguous: bool = False,
    is_duplicate: bool = False,
) -> ExceptionReason | None:
    """THE exception-precedence rule for the single ``exception_reason`` slot.

    ``exception_reason`` holds one value, but a page can genuinely have several
    problems at once (a blank page that is also a duplicate; an unreadable page that
    is also a duplicate). This function is the *one* place that decides which single
    reason is recorded, so the sequential orchestrator and the parallel batch worker
    cannot drift into disagreeing about the same page (O-6 AC-O6-7).

    Precedence, highest first::

        blank / separator  >  unreadable  >  duplicate  >  boundary_ambiguous
                                                        >  classifier reason (unknown)

    The rationale for each rank — in particular why ``duplicate`` sits below the
    "is this a document at all?" signals and above the "which document is it?"
    ones — is documented in :meth:`backend.orchestrator.Pipeline._tag`, the
    canonical write-up the O-6 story asks for. Keep the two in sync.

    Arguments are the *signals*, not pre-resolved reasons, so a caller cannot
    accidentally encode its own precedence on the way in:

    * ``classifier_reason`` — what C3 reported (e.g. ``unknown``); the fallback.
    * ``boundary_reason`` — the segmenter's structural verdict for the page
      (``"blank_separator"`` / ``"separator_page"``); ``None`` in the per-page
      parallel path, which has no cross-page context.
    * ``low_quality`` — the extract-quality flag fired for this page.
    * ``boundary_ambiguous`` — the segmenter split conservatively (C-2).
    * ``is_duplicate`` — O-6 matched this page's content to a prior instance.

    ``low_quality`` becomes ``unreadable`` only when the page ALSO failed to
    classify (F-5): a low-quality page that nonetheless reached a real type keeps
    that type rather than being masked as unreadable. That condition is applied here
    rather than by each caller, so the F-5 refinement holds in both paths too.
    """
    classified = classifier_reason is None  # a real type, above the floor
    if boundary_reason == "blank_separator":
        return ExceptionReason.BLANK
    if boundary_reason == "separator_page":
        return ExceptionReason.SEPARATOR
    if low_quality and not classified:
        return ExceptionReason.UNREADABLE
    if is_duplicate:
        return ExceptionReason.DUPLICATE
    if boundary_ambiguous:
        return ExceptionReason.BOUNDARY_AMBIGUOUS
    return None  # build_record falls back to the classifier's own reason


def apply_duplicate_link(record: PageRecord, match) -> PageRecord:
    """Record the prior instance a duplicate page links back to (O-6 AC-O6-2/5).

    Sets ``duplicate_of_page_id`` / ``duplicate_of_wave_id`` / ``duplicate_similarity``
    and — when Route has not already written a more specific detail — a
    reviewer-facing ``routing_reason_detail`` explaining the match (AC-O6-3).

    Called with ``match=None`` for a non-duplicate page, in which case it is a no-op:
    the fields keep their ``None`` defaults, so a record from a run with detection
    disabled is byte-identical to a pre-O-6 record (AC-O6-10).

    **Deliberately independent of which reason won the exception slot.** A blank page
    that is also a duplicate records ``exception_reason=blank`` but still carries the
    link, because precedence decides what the page is *called*, not which facts are
    kept. ``match`` is a :class:`~backend.batch.fingerprints.DuplicateMatch`; it is
    typed loosely to keep this module free of a batch-layer import.
    """
    if match is None:
        return record
    record.duplicate_of_page_id = match.page_id
    record.duplicate_of_wave_id = match.wave_id
    record.duplicate_similarity = match.similarity
    # Never overwrite a detail Route already set for a more specific reason (e.g. an
    # ambiguous type pair): that detail names the decision a reviewer must make.
    if not record.routing_reason_detail:
        record.routing_reason_detail = match.explain()
    return record


def build_record(
    page: ExtractedPage,
    result: ClassificationResult,
    document_instance_id: str,
    page_of_document: str,
    classifier_version: str,
    settings: Settings,
    classified_at: datetime,
    exception_reason: ExceptionReason | None = None,
) -> PageRecord:
    """Assemble one complete PageRecord from the upstream stage outputs.

    Pure function (no I/O): given its inputs it always returns the same record.

    ``review_status`` is set to ``NEEDS_REVIEW`` as the safe pre-route default —
    nothing is auto-approved until Route (C6) decides; Route overwrites it.
    ``routing_reason`` / ``reviewer_id`` / ``review_timestamp`` stay None (set by
    C6/C7).

    ``exception_reason`` resolution (per the C5/C4 coordination note): the caller
    (orchestrator) may pass the segmenter's ``boundary_ambiguous`` flag via the
    ``exception_reason`` override, keeping segmentation's signal first-class. When
    not overridden, the classifier's ``result.exception_reason`` (e.g. ``unknown``)
    is used.

    PII fields (D-2) stay None unless the corresponding ``settings.pii`` flag is
    True. No extractor exists yet, so they remain None either way; the gate is
    present so only enabling policy could ever populate them.

    ``classifier_version`` resolution (R-1): the ``classifier_version`` argument is
    the run-level version (the taxonomy's). An engine that can name the version
    that produced THIS page — the ML classifier, which falls back to the baseline
    per page — sets ``result.classifier_version`` and that wins. Every pre-R-1
    classifier leaves it ``None``, so the argument is used and behaviour is
    unchanged.
    """
    handle = page.handle
    layout = page.layout

    # D-2 PII gate: a field can only be populated when its policy flag is True.
    # No PII extractor exists yet (out of scope), so the "enabled" branch still
    # yields None today — but the gate is the contract: enabling policy is the
    # ONLY thing that could ever populate these, and disabled always forces None.
    extracted_identifier: str | None = None  # future PIIExtractor output goes here
    extracted_name: str | None = None
    member_identifier = extracted_identifier if settings.pii.extract_member_identifier else None
    member_name = extracted_name if settings.pii.extract_member_name else None

    return PageRecord(
        # --- Required (04 §4.1) ---
        source_file_id=handle.source_file_id,
        source_file_name=handle.source_file_name,
        source_page_number=handle.source_page_number,
        document_instance_id=document_instance_id,
        page_of_document=page_of_document,
        document_family=result.document_family,
        document_type=result.document_type,
        classification_confidence=result.classification_confidence,
        review_status=ReviewStatus.NEEDS_REVIEW,  # safe pre-route default; C6 overwrites
        classified_at=classified_at,
        # R-1: per-page engine provenance wins when the engine supplied one.
        classifier_version=result.classifier_version or classifier_version,
        # --- Recommended (04 §4.1) — from layout signals, safe defaults if absent ---
        alternatives=result.alternatives,  # PageRecord coerces Alternative dataclasses
        form_code=_first(layout.form_code_candidates),
        form_revision=_first(layout.revision_candidates),
        document_date=layout.document_date,  # D-1: parsed by Extract (None if absent)
        signature_present=TriState.YES if layout.signature_block_present else TriState.NO,
        notary_present=TriState.YES if layout.notary_block_present else TriState.NO,
        ocr_quality_score=page.ocr_quality_score,
        page_modality=page.modality,  # F-5/F-6: printed / handwritten / mixed
        # --- Conditional (04 §4.1) ---
        # Segmentation's boundary flag (override) takes precedence; else the
        # classifier's own exception (e.g. unknown).
        exception_reason=exception_reason if exception_reason is not None else result.exception_reason,
        # routing_reason / reviewer_id / review_timestamp set later by C6/C7.
        # --- Optional / policy-controlled PII (D-2, OFF by default) ---
        member_identifier=member_identifier,
        member_name=member_name,
    )
