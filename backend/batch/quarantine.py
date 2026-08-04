"""Failure taxonomy for quarantined pages (O-5 Task 1, merging pilot K-3).

A page-level failure at archive scale must be *isolated, visible, and actionable*
— never a crashed wave and never a silent drop. This module owns the vocabulary
that makes it actionable:

* :class:`PipelineStage` — **where** the page failed.
* :class:`QuarantineReason` — **why**, as a small closed set of categories.
* :class:`PageProcessingError` — the stage-tagged wrapper the per-page processor
  raises, so the coordinator learns the stage without guessing.
* :func:`failure_record` — maps any exception to a ``(stage, reason, detail)``
  triple, including a bare exception from a caller that never wrapped one.

**Why categories, not exception dumps** (O-5 §4). The quarantine list and the
reconciliation report have to *group and count* failures — "412 ocr_timeout, 3
corrupt_image_data" is an operator's next action; 415 distinct exception strings
are not. The free-text detail is still kept alongside the category (on the
checkpoint row) for whoever needs the specific message, so nothing is lost by
classifying: the category is an index over the detail, not a replacement for it.

**Why segmentation is not a stage here.** O-5 names extract/classify/segment/tag;
the per-page unit of work (:class:`~backend.batch.worker.PageProcessor`) runs
extract -> classify -> tag -> route and deliberately does *not* segment, because
segmentation is per-blob and needs cross-page context (K-1 AC9 — see the
:mod:`backend.batch.worker` module docstring). A stage no code can fail in would
be a category no page could ever carry, so the enum lists the four stages a batch
page actually passes through, plus :attr:`PipelineStage.UNKNOWN` for a failure
raised outside a stage boundary.
"""
from __future__ import annotations

import enum
from dataclasses import dataclass

#: Hard cap on the stored free-text detail, matching the checkpoint column's own
#: truncation. Kept here too so the value a caller *logs* is bounded as well.
MAX_DETAIL_CHARS = 2000


class PipelineStage(str, enum.Enum):
    """The per-page pipeline stage a failure occurred in (O-5 Task 1).

    The four stages :class:`~backend.batch.worker.PageProcessor` runs, in order.
    ``UNKNOWN`` covers a failure that reached the coordinator without stage
    attribution — e.g. an injected/test processor, or a future caller that raises
    before entering a stage. It is a real, reportable value rather than ``None``
    so every quarantine entry answers "where did this fail?" with *something*.
    """

    EXTRACT = "extract"
    CLASSIFY = "classify"
    TAG = "tag"
    ROUTE = "route"
    UNKNOWN = "unknown"


class QuarantineReason(str, enum.Enum):
    """Why a page was quarantined — a closed, groupable set (O-5 §4).

    Two tiers, deliberately:

    * **Specific causes** an operator can act on without opening the detail
      (``ocr_timeout`` -> raise the timeout or re-run off-peak;
      ``corrupt_image_data`` / ``unreadable_pdf_object`` -> the blob needs
      re-scanning; ``source_file_missing`` -> the input moved).
    * **Stage fallbacks** (``extract_failed``, ``classifier_failed``, …) for a
      failure whose specific cause is not recognised. These keep the category
      meaningful (it still says *which stage*) instead of collapsing every
      unrecognised failure into one opaque bucket, and they make an unmapped
      cause visible as a cluster worth adding a specific category for.
    """

    # --- specific, recognised causes -------------------------------------- #
    OCR_TIMEOUT = "ocr_timeout"
    CORRUPT_IMAGE_DATA = "corrupt_image_data"
    UNREADABLE_PDF_OBJECT = "unreadable_pdf_object"
    SOURCE_FILE_MISSING = "source_file_missing"
    # The page processed but its record failed the D-1 completeness check.
    INVALID_PAGE_RECORD = "invalid_page_record"
    # --- per-stage fallbacks ---------------------------------------------- #
    EXTRACT_FAILED = "extract_failed"
    CLASSIFIER_FAILED = "classifier_failed"
    TAGGING_FAILED = "tagging_failed"
    ROUTING_FAILED = "routing_failed"
    # --- no stage attribution --------------------------------------------- #
    UNEXPECTED_ERROR = "unexpected_error"


#: The fallback reason for each stage — used when no specific cause is recognised.
_STAGE_FALLBACK: dict[PipelineStage, QuarantineReason] = {
    PipelineStage.EXTRACT: QuarantineReason.EXTRACT_FAILED,
    PipelineStage.CLASSIFY: QuarantineReason.CLASSIFIER_FAILED,
    PipelineStage.TAG: QuarantineReason.TAGGING_FAILED,
    PipelineStage.ROUTE: QuarantineReason.ROUTING_FAILED,
    PipelineStage.UNKNOWN: QuarantineReason.UNEXPECTED_ERROR,
}

#: Exception *type names* that identify a specific cause, matched by name rather
#: than by class so this module never imports PIL/pypdf/pdfplumber (the batch
#: coordinator must stay importable without the optional OCR stack installed).
_TYPE_NAME_REASONS: dict[str, QuarantineReason] = {
    "FileNotFoundError": QuarantineReason.SOURCE_FILE_MISSING,
    "TimeoutError": QuarantineReason.OCR_TIMEOUT,
    "TimeoutExpired": QuarantineReason.OCR_TIMEOUT,
    # PIL: the image bytes are not decodable at all.
    "UnidentifiedImageError": QuarantineReason.CORRUPT_IMAGE_DATA,
    "DecompressionBombError": QuarantineReason.CORRUPT_IMAGE_DATA,
    # pypdf / pdfplumber: the PDF object graph itself is broken.
    "PdfReadError": QuarantineReason.UNREADABLE_PDF_OBJECT,
    "PdfStreamError": QuarantineReason.UNREADABLE_PDF_OBJECT,
    "PDFSyntaxError": QuarantineReason.UNREADABLE_PDF_OBJECT,
    "CorruptPDFError": QuarantineReason.UNREADABLE_PDF_OBJECT,
    "RecordValidationError": QuarantineReason.INVALID_PAGE_RECORD,
}

#: Lowercased substrings in an exception *message* that identify a cause when the
#: type does not. Ordered: the first match wins. Kept short and specific — this is
#: the weaker signal, so it only covers phrasings the underlying libraries emit
#: with no distinct exception type of their own.
_MESSAGE_REASONS: tuple[tuple[str, QuarantineReason], ...] = (
    ("timed out", QuarantineReason.OCR_TIMEOUT),
    ("timeout", QuarantineReason.OCR_TIMEOUT),
    ("cannot identify image", QuarantineReason.CORRUPT_IMAGE_DATA),
    ("broken data stream", QuarantineReason.CORRUPT_IMAGE_DATA),
    ("image file is truncated", QuarantineReason.CORRUPT_IMAGE_DATA),
    ("invalid pdf", QuarantineReason.UNREADABLE_PDF_OBJECT),
    ("eof marker not found", QuarantineReason.UNREADABLE_PDF_OBJECT),
    ("could not read pdf", QuarantineReason.UNREADABLE_PDF_OBJECT),
)


@dataclass(frozen=True)
class FailureRecord:
    """One page's failure, ready to persist: stage + category + free-text detail."""

    stage: PipelineStage
    reason: QuarantineReason
    detail: str


class PageProcessingError(Exception):
    """A per-page pipeline stage failed, tagged with the stage that raised it.

    Raised by :class:`~backend.batch.worker.PageProcessor` so the coordinator can
    record *which* stage failed without inferring it from a traceback. The
    original exception is preserved on ``__cause__`` and on ``.original``,
    matching the convention of :class:`backend.ingest.CorruptPDFError` and
    :class:`backend.errors.RecordValidationError`.

    This is a page-scoped failure by construction: the caller catches it, files
    the page to quarantine, and keeps the wave moving (O-5 Task 1 / TC-O5-02).
    """

    def __init__(self, stage: PipelineStage, original: BaseException) -> None:
        self.stage = stage
        self.original = original
        self.reason = _reason_for(stage, original)
        self.detail = detail_of(original)
        super().__init__(f"{stage.value} stage failed [{self.reason.value}]: {self.detail}")

    @property
    def failure(self) -> FailureRecord:
        """This failure as the persistable :class:`FailureRecord`."""
        return FailureRecord(stage=self.stage, reason=self.reason, detail=self.detail)


def detail_of(exc: BaseException) -> str:
    """The stored free-text detail for ``exc``: ``"<TypeName>: <message>"``.

    Truncated to :data:`MAX_DETAIL_CHARS` so an exception carrying a page's worth
    of text cannot bloat the checkpoint row. Note this is the *detail*, not a log
    field: what reaches a log line is the error type and the category, never this
    string (see :mod:`backend.observability.redact`).
    """
    text = f"{type(exc).__name__}: {exc}"
    return text[:MAX_DETAIL_CHARS]


def failure_record(
    exc: BaseException, *, stage: PipelineStage | None = None
) -> FailureRecord:
    """Classify ``exc`` into the ``(stage, reason, detail)`` triple to quarantine.

    Accepts either a :class:`PageProcessingError` (stage already attributed — its
    own classification is used verbatim) or any bare exception, which is how a
    caller that never wrapped one still produces a well-formed quarantine entry
    rather than an uncategorised failure. ``stage`` overrides/supplies the stage
    for a bare exception; without it the stage is
    :attr:`PipelineStage.UNKNOWN`.
    """
    if isinstance(exc, PageProcessingError):
        return exc.failure
    resolved = stage or PipelineStage.UNKNOWN
    return FailureRecord(
        stage=resolved,
        reason=_reason_for(resolved, exc),
        detail=detail_of(exc),
    )


def _reason_for(stage: PipelineStage, exc: BaseException) -> QuarantineReason:
    """Map an exception to its category: type name, then message, then stage.

    Precedence is deliberate — the exception *type* is the strongest signal, the
    message is a weaker heuristic for libraries that raise a generic type, and the
    stage fallback guarantees every failure lands in a category that at least
    names where it happened.
    """
    by_type = _TYPE_NAME_REASONS.get(type(exc).__name__)
    if by_type is not None:
        return by_type
    # Walk the cause chain: extract wraps library errors, so the specific cause is
    # often one link down (`raise ... from exc`).
    cause = exc.__cause__ or exc.__context__
    if cause is not None:
        by_cause = _TYPE_NAME_REASONS.get(type(cause).__name__)
        if by_cause is not None:
            return by_cause
    message = str(exc).lower()
    for needle, reason in _MESSAGE_REASONS:
        if needle in message:
            return reason
    return _STAGE_FALLBACK.get(stage, QuarantineReason.UNEXPECTED_ERROR)
