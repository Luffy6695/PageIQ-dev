"""Data contracts shared by every pipeline stage.

The core object is the **page record** (one per page), per docs/context/04_DATA_MODEL.md.
Every stage reads and writes this contract. The intermediate dataclasses
(PageHandle, ExtractedPage, ClassificationResult) are the hand-offs between stages
1 -> 2 -> 3; Segment/Tag/Route/Export work on the PageRecord itself.

The emitted contract — :class:`PageRecord` and its nested :class:`Alternative` —
is a **Pydantic model** (D-1): required fields are non-optional and enforced,
optional fields default to ``None``/sentinels, and ``PageRecord.model_validate``
is the exit-point completeness check the pipeline runs before export. The
intermediate stage hand-offs stay plain dataclasses — they are internal, never
serialized, and validating them per page would be needless overhead.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, field_validator


# --------------------------------------------------------------------------- #
# Enumerations (closed value sets from the spec)
# --------------------------------------------------------------------------- #
class ReviewStatus(str, Enum):
    AUTO_APPROVED = "auto_approved"
    NEEDS_REVIEW = "needs_review"
    REVIEWED = "reviewed"
    REJECTED = "rejected"
    # H-1: the reviewer deferred the page rather than deciding it. Unlike a
    # reject (a refusal) this is "come back later" — the prediction is left
    # untouched and the disposition is recorded/audited so a skip is visible in
    # the output and survives a reload, but the page can still be reset back into
    # the queue and re-reviewed.
    SKIPPED = "skipped"


class ExceptionReason(str, Enum):
    BLANK = "blank"
    SEPARATOR = "separator"
    DUPLICATE = "duplicate"
    UNREADABLE = "unreadable"
    MIXED = "mixed"
    UNKNOWN = "unknown"
    LOW_CONFIDENCE = "low_confidence"
    # C-2: a same-type boundary the segmenter split conservatively because it
    # could not confirm continuity. Routed to review (never merged silently).
    BOUNDARY_AMBIGUOUS = "boundary_ambiguous"


class TriState(str, Enum):
    """For signature_present / notary_present."""
    YES = "yes"
    NO = "no"
    UNKNOWN = "unknown"


class PageModality(str, Enum):
    """Whether a page's content is printed, handwritten, or a mix (F-5).

    Derived by Extract (C2) from the OCR word-confidence distribution (printed text
    OCRs with high, tight confidences; handwriting lower and more spread). Drives
    handwriting-aware handling downstream: a lower OCR-quality floor for handwritten
    pages and per-page fuzzy keyword matching in Classify (C3). ``PRINTED`` is the
    safe default — native text-layer pages and anything not detected as handwritten
    are printed, so printed-document behaviour is unchanged.
    """

    PRINTED = "printed"
    HANDWRITTEN = "handwritten"
    MIXED = "mixed"
    UNKNOWN = "unknown"  # could not be determined (e.g. no OCR words at all)


class RoutingReason(str, Enum):
    """Why Route (C6) sent a page to review (D-3 Task 1/2).

    Recorded per page alongside ``review_status`` so the routing *decision* and
    its *reason* are both auditable (D-3 acceptance: "the routing decision and
    reason are recorded per page"). ``None`` on an auto-approved page.

    * ``LOW_CONFIDENCE``        — classification_confidence below the C6
      auto-approve threshold (``routing.confidence_threshold``).
    * ``ALWAYS_REVIEW_CATEGORY`` — a configured always-review rule matched
      (sensitive family/type, or an always-review exception class) regardless
      of confidence. Takes precedence over ``LOW_CONFIDENCE`` — a sensitive page
      is flagged as sensitive even when it is also low-confidence.
    * ``AMBIGUOUS_TYPE``        — the predicted type is one of a configured pair of
      near-duplicate types the classifier cannot reliably separate (e.g. Physician
      Statement / Medical Evidence, V11-M-2). Routed to review regardless of raw
      confidence so the ambiguity is resolved by a human, never auto-filed under an
      unverifiable A-vs-B call. ``routing_reason_detail`` names the competing pair.
      Takes precedence over ``LOW_CONFIDENCE`` (the more specific, actionable reason)
      but not over ``ALWAYS_REVIEW_CATEGORY``.
    """
    LOW_CONFIDENCE = "low_confidence"
    ALWAYS_REVIEW_CATEGORY = "always_review_category"
    AMBIGUOUS_TYPE = "ambiguous_type"


class AuditAction(str, Enum):
    CLASSIFIED = "classified"
    REVIEWED = "reviewed"
    CORRECTED = "corrected"
    REJECTED = "rejected"
    # H-1: the reviewer deferred (skipped) the page. Recorded so a skip is as
    # auditable as any other disposition; the prediction is left untouched.
    SKIPPED = "skipped"
    # E-1: a reviewer undid an earlier confirm/correct/reject, returning the page
    # to its pre-review (needs_review) state. Logged so an undo is as auditable as
    # the decision it reverts (the log stays append-only — a reset is a new event,
    # never an edit/removal of the original).
    RESET = "reset"
    # D-2: an export that included policy-controlled PII fields (member_identifier
    # / member_name). Logged so every PII disclosure is auditable (04 §PII note).
    PII_EXPORT = "pii_export"
    # N-COMBINED-2 (N-6): the finished delivery package was handed off to the
    # client's ingestion (DELIVERED) or the hand-off failed (DELIVERY_FAILED, e.g.
    # reconciliation mismatch or a disallowed destination). Batch-scoped, not
    # page-scoped — page_id is NULL, `outcome` is success/failed and `to_value` is
    # the destination, so a delivery is as auditable as any classification.
    DELIVERED = "delivered"
    DELIVERY_FAILED = "delivery_failed"
    # S-5: the retention job auto-deleted a governed artifact (run artifact,
    # thumbnail, or package) past its configured window. Batch-scoped, not
    # page-scoped — page_id is NULL, `actor` is the retention job itself,
    # `from_value` is the artifact class, `to_value` is the deleted path, and
    # `outcome` records the retention window applied. Manifests and the audit
    # trail itself are never deletable, so this action never targets them.
    RETENTION_DELETED = "retention_deleted"
    # O-2: an operator (or an automated supervisor) resumed an interrupted batch run
    # from its last checkpoint. Run-scoped, not page-scoped — page_id is NULL,
    # `actor` is who/what triggered the resume, `from_value` is the checkpoint
    # position resumed from (pages already terminal), `to_value` is the run_id, and
    # `outcome` is the resumed run's status. Recorded because deciding to resume is
    # an operator action that affects the run's outcome, not routine operational
    # noise (S-1's operational-log vs audit-log distinction).
    RUN_RESUMED = "run_resumed"
    # O-5: a page failed processing and was quarantined with a reason
    # (PAGE_QUARANTINED), or an operator retried a quarantined page (PAGE_RETRIED).
    # Both are page-scoped, so page_id is set. For a quarantine: `actor` is the
    # worker/system that filed it, `from_value` is the pipeline stage that failed,
    # `to_value` is the failure category, and `outcome` is the attempt ordinal
    # (`quarantined#2` — a repeated failure is visibly a repeat). For a retry:
    # `actor` is who triggered it, `from_value` is the reason it was quarantined
    # for, `to_value` is the run_id, and `outcome` is the retry ordinal. Recorded
    # because "how was this page handled" must stay answerable for pages that
    # initially failed, not only for pages that classified cleanly.
    PAGE_QUARANTINED = "page_quarantined"
    PAGE_RETRIED = "page_retried"
    # O-4: the wave lifecycle. Wave-scoped, so page_id is NULL and `to_value` is the
    # wave_id throughout. A wave is the unit an operator actually manages at archive
    # scale, so "who enrolled this wave, who started it, who moved it to packaged,
    # who archived it" has to be answerable from the same trail as the pages inside
    # it. WAVE_STATUS_CHANGED carries the transition in `from_value`/`outcome` (the
    # old and new status); WAVE_ARCHIVED records the reclaimed byte count in
    # `outcome`, since archiving deletes bulk artifacts and the amount freed is the
    # fact an auditor cannot recover afterwards.
    WAVE_CREATED = "wave_created"
    WAVE_STARTED = "wave_started"
    WAVE_STATUS_CHANGED = "wave_status_changed"
    WAVE_ARCHIVED = "wave_archived"
    # M/T7 — access & account-lifecycle events (Epic M §0.5). These are NOT
    # page-scoped: they carry a null page_id and (typically) a source_ip + outcome.
    # They ride the SAME AuditWriter substrate, written to the global access-audit
    # log rather than a per-run audit.db.
    SIGNED_IN = "signed_in"
    SIGN_IN_FAILED = "sign_in_failed"
    SIGNED_OUT = "signed_out"
    ACCOUNT_LOCKED = "account_locked"
    ROLE_CHANGED = "role_changed"
    ACCOUNT_CREATED = "account_created"
    ACCOUNT_DEACTIVATED = "account_deactivated"
    PASSWORD_RESET = "password_reset"
    PERMISSION_DENIED = "permission_denied"


# --------------------------------------------------------------------------- #
# Stage 1 -> 2 -> 3 hand-offs
# --------------------------------------------------------------------------- #
@dataclass
class PageHandle:
    """Output of Ingest (C1): one stable, self-locating reference per source page.

    This is the single C1 -> C2 hand-off — enriched here so C2 can actually read
    the page, without a second parallel handler type. It carries two things:

    * **audit / traceability identity** — ``source_file_id`` (stable content hash),
      ``source_file_name`` (original basename), ``source_page_number`` (1-based).
    * **a concrete source locator** — ``source_file_path`` — so C2 (extract) opens
      the exact PDF and selects the page (0-based index = ``source_page_number - 1``)
      for text extraction and OCR.

    Page *tag* metadata (document_type, confidence, review_status, ...) is
    deliberately NOT stored here; it belongs on the final ``PageRecord``
    (04_DATA_MODEL.md §4.1). The handle stays a pure source reference.
    """
    source_file_id: str
    source_file_name: str
    source_page_number: int  # 1-based page number in the source PDF
    # Filesystem path to the source PDF, populated by C1 so C2 can open the page.
    # Defaults to "" only to keep direct/legacy constructions valid; C1 always
    # sets it. The 0-based page index for a PDF reader is source_page_number - 1.
    source_file_path: str = ""


def page_id_of(source_file_id: str, source_page_number: int) -> str:
    """The canonical page identity: ``<source_file_id>#p<page_number>`` (F-3).

    THE single definition of a page's identity, reused by every subsystem that
    needs one (the audit log's ``page_id`` column, the review queue, the O-2
    checkpoint/idempotency lookup). ``source_file_id`` is the content hash from
    :func:`backend.ingest.compute_source_file_id` (SHA-256 of the file bytes), so
    this id is *content-addressed*: the same page bytes yield the same id across
    runs, across machines, and regardless of the page's position in a scan order
    or the name of the file carrying it. That property is what makes the O-2
    resume check "have I already processed this page?" answerable by hash rather
    than by index (O-2 Task 2 / TC-O2-04).

    Lives here rather than in :mod:`backend.ingest` so the audit and batch layers
    can share it without importing the PDF stack.
    """
    return f"{source_file_id}#p{source_page_number}"


@dataclass
class LayoutFeatures:
    """Layout signals from Extract (C2) used by Classify (C3) and Segment (C4)."""
    header_text: str | None = None
    form_code_candidates: list[str] = field(default_factory=list)
    revision_candidates: list[str] = field(default_factory=list)
    signature_block_present: bool = False
    notary_block_present: bool = False
    page_x_of_y: str | None = None  # e.g. "2/3", drives segmentation
    # D-1: the first successfully-parsed document date, ready for
    # PageRecord.document_date. None when no date pattern matched or none parsed.
    document_date: date | None = None


@dataclass
class ExtractedPage:
    """Output of Extract (C2): the input the classifier sees."""
    handle: PageHandle
    page_text: str
    layout: LayoutFeatures
    ocr_quality_score: float | None = None  # 0..1; None if not OCR'd
    extraction_method: str | None = None  # "native" (text layer) | "ocr"; None if not set
    # F-5: printed / handwritten / mixed, from the OCR confidence distribution.
    # Defaults to PRINTED so native pages and any pre-F-5 construction behave as
    # before (printed-document path unchanged). ``handwritten_word_fraction`` is the
    # fraction of OCR words below the low-confidence bar (the detector's raw signal),
    # kept for auditing/tuning; None when the page was not OCR'd.
    modality: PageModality = PageModality.PRINTED
    handwritten_word_fraction: float | None = None


@dataclass
class Alternative:
    document_type: str
    confidence: float

    def as_dict(self) -> dict:
        """Plain dict for embedding in a validated/serialized PageRecord."""
        return {"document_type": self.document_type, "confidence": self.confidence}


@dataclass
class ClassificationResult:
    """Output of Classify (C3). The classifier is swappable; this shape is not."""
    document_type: str
    document_family: str
    classification_confidence: float  # 0..1
    alternatives: list[Alternative] = field(default_factory=list)
    exception_reason: ExceptionReason | None = None
    # R-1: which engine actually produced THIS result, e.g.
    # ``ml/<model>@<taxonomy_version>`` or ``baseline@<taxonomy_version>``. Set by
    # engines that can answer per page — the ML classifier falls back to the
    # baseline for individual pages, so "which engine classified this page?" is a
    # per-page fact, not a per-run one, and burying it would make a half-fallback
    # run unauditable. ``None`` (the default, and what every pre-R-1 classifier
    # returns) means "use the run-level version", so behaviour is unchanged:
    # :func:`backend.tag.build_record` only prefers this when it is set.
    classifier_version: str | None = None


# --------------------------------------------------------------------------- #
# The page record (the emitted contract — docs/context/04_DATA_MODEL.md §4.1)
# --------------------------------------------------------------------------- #
class AlternativeModel(BaseModel):
    """Validated runner-up prediction as stored on a PageRecord (04 §4.1).

    A distinct Pydantic type from the intermediate :class:`Alternative` dataclass
    the classifier emits: the record is the *serialized* contract, so it validates
    and round-trips through JSON. ``PageRecord`` coerces plain dicts or
    ``Alternative`` dataclasses into this on assignment.
    """

    model_config = ConfigDict(extra="forbid")

    document_type: str
    confidence: float = Field(ge=0.0, le=1.0)


class ExtractedFieldModel(BaseModel):
    """One key field extracted for a document type (L-3), with its own confidence.

    Optional per-type metadata surfaced into the migration feed's
    ``extracted_fields`` block (F-1 export). ``confidence`` is the EXTRACTION
    confidence for THIS field alone — deliberately independent of the page's
    ``classification_confidence`` (a date may extract at 0.9 while a form code on
    the same page extracts at 0.6). ``extra="forbid"`` makes a malformed block a
    loud error rather than a silently-dropped field.
    """

    model_config = ConfigDict(extra="forbid")

    value: str
    confidence: float = Field(ge=0.0, le=1.0)


class PageRecord(BaseModel):
    """The complete per-page metadata record emitted to the migration tooling.

    Pydantic model (D-1): the **required** fields below are non-optional and
    enforced; recommended/conditional/PII fields are optional with safe defaults.
    Assembled incrementally across stages (ingest -> classify -> segment -> tag),
    then validated at the pipeline exit point via :meth:`model_validate` (see
    :mod:`backend.validate`). ``validate_assignment`` re-checks on mutation so a
    stage that sets a field late (e.g. Route setting ``review_status``) cannot
    write an invalid value. Field order/names mirror 04 §4.1 exactly.
    """

    # Enum fields keep their Enum members (the established contract other stages
    # compare with ``is``); serialization to plain strings is done at the wire /
    # export layer via ``model_dump(mode="json")``. ``extra="forbid"`` makes a
    # typo'd field a loud error, not a silently-dropped one.
    model_config = ConfigDict(
        validate_assignment=True,
        extra="forbid",
    )

    # --- Required (04 §4.1 "Required"; D-1 Task 1 required-field list) ---
    source_file_id: str
    source_file_name: str
    source_page_number: int = Field(ge=1)  # 1-based
    document_instance_id: str
    page_of_document: str  # e.g. "2/3"
    document_family: str
    document_type: str
    classification_confidence: float = Field(ge=0.0, le=1.0)
    review_status: ReviewStatus
    classified_at: datetime
    classifier_version: str

    # --- Recommended (04 §4.1) ---
    alternatives: list[AlternativeModel] = Field(default_factory=list)
    form_code: str | None = None
    form_revision: str | None = None
    document_date: date | None = None
    signature_present: TriState = TriState.UNKNOWN
    notary_present: TriState = TriState.UNKNOWN
    ocr_quality_score: float | None = Field(default=None, ge=0.0, le=1.0)
    # F-5/F-6: how the page's content was read (printed / handwritten / mixed).
    # Surfaced so the review UI can show it and so routing can explain a handwritten
    # page that could not be confidently classified. Defaults PRINTED (native pages).
    page_modality: PageModality = PageModality.PRINTED

    # --- Conditional (04 §4.1) ---
    exception_reason: ExceptionReason | None = None
    # C6 Route (D-3): why this page was sent to review. None when auto_approved.
    # Distinct from exception_reason (which records a *content/quality* problem
    # detected upstream, e.g. blank/unreadable/boundary_ambiguous); routing_reason
    # records the *routing decision* Route made from confidence + always-review rules.
    routing_reason: RoutingReason | None = None
    # Human-readable elaboration of routing_reason for the review queue / audit
    # output. Set for AMBIGUOUS_TYPE to name the competing types
    # (e.g. "Physician Statement / Medical Evidence") so a reviewer sees WHY the
    # page was flagged, not just that it was. None for reasons that need no detail.
    routing_reason_detail: str | None = None
    reviewer_id: str | None = None
    review_timestamp: datetime | None = None

    # --- O-6: the prior instance this page duplicates ------------------------ #
    # Set together with ``exception_reason = duplicate`` when cross-wave duplicate
    # detection matches this page's content against an earlier recorded instance.
    # All three are None on a page that is not a duplicate — which is every page
    # when ``settings.duplicates.enabled`` is false, so the emitted record is
    # byte-identical to the pre-O-6 contract with the feature off (AC-O6-10).
    #
    # These make the match RESOLVABLE, not merely asserted (AC-O6-5): the page id
    # locates the original page and the wave id locates the delivery it belongs to,
    # so a reviewer can reach it. The full link (run, document instance, package
    # path) is carried in the review-queue payload, which reads it from the
    # fingerprint store — the record keeps the two identifiers a reviewer needs to
    # navigate, not a denormalized copy of another table.
    duplicate_of_page_id: str | None = None
    duplicate_of_wave_id: str | None = None
    # Fingerprint agreement with the prior instance: 1.0 for an exact content match,
    # else the near-duplicate similarity that cleared
    # ``settings.duplicates.near_threshold`` (AC-O6-3).
    duplicate_similarity: float | None = Field(default=None, ge=0.0, le=1.0)

    # --- Optional / policy-controlled PII (OFF by default; see 04 §PII note) ---
    member_identifier: str | None = None
    member_name: str | None = None

    # --- Optional key-field extraction (L-3; empty unless a type is configured) ---
    # Per-type approved metadata (e.g. document_date, form_code, and — only when the
    # D-2 PII policy allows — member-visible fields) surfaced into the migration feed.
    # Governed by settings.extraction AND, for PII-adjacent fields, the reused D-2 PII
    # gate. Each entry carries its OWN extraction confidence (see ExtractedFieldModel).
    extracted_fields: dict[str, ExtractedFieldModel] = Field(default_factory=dict)

    @field_validator("alternatives", mode="before")
    @classmethod
    def _coerce_alternatives(cls, v):
        """Accept the classifier's ``Alternative`` dataclasses (or plain dicts) and
        normalize them to :class:`AlternativeModel` so callers need not convert."""
        if v is None:
            return []
        coerced = []
        for item in v:
            if isinstance(item, Alternative):
                coerced.append(item.as_dict())
            else:
                coerced.append(item)  # dict or AlternativeModel — Pydantic handles it
        return coerced


# --------------------------------------------------------------------------- #
# Derived rollup (docs/context/04_DATA_MODEL.md §4.4)
# --------------------------------------------------------------------------- #
@dataclass
class InstanceRollup:
    document_instance_id: str
    document_type: str
    document_family: str
    page_start: int
    page_end: int
    page_count: int
    lowest_page_confidence: float
    review_status: ReviewStatus


# --------------------------------------------------------------------------- #
# Audit event (docs/context/04_DATA_MODEL.md §4.5 — append-only)
# --------------------------------------------------------------------------- #
@dataclass
class AuditEvent:
    timestamp: datetime
    # Page-scoped events (classification/review) carry a source file + page; access
    # and account-lifecycle events (M/T7) are not page-scoped and pass None for both
    # so the stored page_id is NULL.
    source_file_id: str | None
    source_page_number: int | None
    action: AuditAction
    from_value: str | None
    to_value: str | None
    actor: str  # system version or reviewer_id
    confidence: float | None
    # M/T7 (AC6) — "from where" and "outcome" for access events (e.g. source_ip of a
    # sign-in, outcome success/denied/locked). None for classification events, in
    # which case they are omitted from the hash so existing rows stay verifiable.
    source_ip: str | None = None
    outcome: str | None = None
