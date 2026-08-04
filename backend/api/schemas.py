"""Pydantic request/response models for the API layer.

These mirror the dataclass contracts in backend.models (the page record) for
serialization over HTTP. The dataclasses remain the internal contract; these are
the wire format.
"""
from __future__ import annotations

from datetime import date, datetime

from pydantic import BaseModel, Field


class AlternativeOut(BaseModel):
    document_type: str
    confidence: float


class PageRecordOut(BaseModel):
    """Wire representation of backend.models.PageRecord (04_DATA_MODEL.md)."""
    source_file_id: str
    source_file_name: str
    source_page_number: int
    document_instance_id: str
    page_of_document: str
    document_family: str
    document_type: str
    classification_confidence: float
    review_status: str
    classified_at: datetime
    classifier_version: str
    alternatives: list[AlternativeOut] = Field(default_factory=list)
    form_code: str | None = None
    form_revision: str | None = None
    document_date: date | None = None
    signature_present: str = "unknown"
    notary_present: str = "unknown"
    ocr_quality_score: float | None = None
    exception_reason: str | None = None
    routing_reason: str | None = None  # C6/D-3: why Route sent the page to review
    reviewer_id: str | None = None
    review_timestamp: datetime | None = None
    # PII fields intentionally omitted from the default wire format (policy-controlled).


class ReviewCorrectionIn(BaseModel):
    """A reviewer's confirm/correct action submitted from the workbench (C7).

    Identity is NOT a field here (M/T6, AC5): the reviewer is taken from the
    authenticated session via ``current_actor``, never from the request body.
    """
    corrected_document_type: str | None = None  # None = confirm prediction as-is
    corrected_document_family: str | None = None
    reject: bool = False


class ReviewActionIn(BaseModel):
    """One review action against a page of an uploaded document's pipeline run (E-1).

    Mirrors one corrections.csv row: ``action`` is ``confirm`` (accept prediction)
    or ``correct`` (requires ``corrected_type``, validated against the taxonomy).
    The acting reviewer is derived from the session (M/T6), not carried here.
    """

    page_id: str  # "<source_file_id>#p<page_number>" — as shown in the results/queue
    action: str  # "confirm" | "correct"
    corrected_type: str | None = None


class ReviewResetIn(BaseModel):
    """Undo a prior review decision on one page of an upload's run (E-1 reset).

    Reverts the page to its pre-review (needs_review) state — only which page to
    undo is needed; the actor comes from the session (M/T6), not the request.
    """

    page_id: str  # "<source_file_id>#p<page_number>" — the reviewed page to undo


class TaxonomyTypeOut(BaseModel):
    """One configured document type (for the correction dropdown)."""

    name: str
    family: str


class RunRequest(BaseModel):
    input_dir: str
    output_dir: str = "output"


class RunResponse(BaseModel):
    job_id: str
    status: str
    pages_processed: int = 0
    document_instances: int = 0
    auto_approved: int = 0
    needs_review: int = 0
    unreadable_files: int = 0
    audit_chain_verified: bool = False
    outputs: dict[str, str] = Field(default_factory=dict)  # name -> written path


class ReconciliationOut(BaseModel):
    """Reconciliation certificate for a run's delivery package (N-COMBINED AC6).

    ``pages_in == pages_out + dropped + held + quarantined`` with zero unexplained
    ``remainder``. Mirrors
    :meth:`backend.delivery.reconcile.ReconciliationReport.to_dict`. Powers the
    completion view's balance and gates the hand-off (N-COMBINED-2 AC2/AC5).
    """

    ok: bool
    pages_in: int
    pages_out: int
    dropped: int
    held: int
    # O-5: pages that failed processing and are quarantined with a reason. Defaulted
    # to 0 so a stored pre-O-5 delivery_status.json still deserializes.
    quarantined: int = 0
    skipped: int
    remainder: int
    missing: list[str] = Field(default_factory=list)
    extra: list[str] = Field(default_factory=list)
    duplicated: list[str] = Field(default_factory=list)
    quarantined_ids: list[str] = Field(default_factory=list)


class PackageOut(BaseModel):
    """Result of building the delivery package for an upload's run (N-COMBINED-2 T1).

    Summary counts + the reconciliation certificate; the package itself is written
    under the run's output dir (``output/package``). No document bytes cross the
    wire — this is the "after" the completion view renders and the hand-off delivers.
    """

    upload_id: str
    document_count: int
    pages_packaged: int
    held_count: int
    pages_dropped: int
    package_format: str
    reconciliation: ReconciliationOut


class HandoffOut(BaseModel):
    """State of the direct hand-off for an upload's run (N-COMBINED-2 N-6).

    Returned by both POST (after an attempt) and GET (the persisted last outcome
    from ``delivery_status.json``). ``attempted`` is False when no hand-off has run
    yet; otherwise ``success`` reports whether the package reached the destination.
    """

    upload_id: str
    attempted: bool = False
    success: bool = False
    connector: str = ""
    destination: str = ""
    run_timestamp: str | None = None
    delivered_files: int = 0
    message: str = ""
    reconciliation: ReconciliationOut | None = None


class AuditRecordOut(BaseModel):
    """One row of the run's hash-chained audit log (E-3), for the N-5 drill-down.

    The tamper-evidence columns (prev_hash/entry_hash) are omitted from the wire —
    the drill-down shows *what happened* (action, actor, before/after, when), not the
    chain internals (which stay in the downloadable audit.db/csv).
    """

    log_id: int
    timestamp: str
    action: str
    page_id: str | None = None
    actor_id: str
    before_value: str | None = None
    after_value: str | None = None
    confidence: float | None = None
    outcome: str | None = None


class AuditTrailOut(BaseModel):
    """A document's audit trail: the page ids queried + their events (N-5, AC3)."""

    page_ids: list[str] = Field(default_factory=list)
    entries: list[AuditRecordOut] = Field(default_factory=list)


class PipelineJobStatus(BaseModel):
    """State of the ASYNCHRONOUS pipeline run for one upload.

    Scanned/handwritten pages are OCR'd (Tesseract) and hand-recognized (ICR),
    which can run for minutes — longer than a reverse proxy's gateway timeout. So
    ``POST /ingest/pipeline/{id}`` no longer runs the pipeline inline (that made the
    request 504 and starved the worker, whereupon the browser's concurrent
    ``/auth/me`` 401'd). It starts the run in the background and returns this status;
    the client polls ``GET /ingest/pipeline/{id}/status`` and fetches the results
    from ``GET /ingest/pipeline/{id}/result`` once ``status == "succeeded"``.

    The status is persisted on disk (``uploads/{id}/pipeline_job.json``) so a poll
    served by a *different* worker still sees it — the same "shared state, not
    per-process" rule the session store follows.
    """

    upload_id: str
    status: str  # "queued" | "running" | "succeeded" | "failed"
    started_at: str | None = None  # ISO-8601, set when the run begins
    finished_at: str | None = None  # ISO-8601, set on success or failure
    error: str | None = None  # failure detail (surfaced to the client) when failed
    pages_done: int = 0  # pages extracted+classified so far (drives page-wise progress)
    pages_total: int | None = None  # total pages in the upload, if known up front


class UploadPipelineResponse(BaseModel):
    """Result of running the FULL pipeline (C1..C8) over one uploaded PDF.

    Powers the demo UI: per-page tagged records (wire format, PII omitted),
    run summary counts, the E-3 audit-chain verification flag, and download
    URLs for every artifact the run wrote.
    """

    upload_id: str
    file_name: str
    pages_processed: int
    document_instances: int
    auto_approved: int
    needs_review: int
    audit_chain_verified: bool
    classifier_version: str
    pages: list[PageRecordOut] = Field(default_factory=list)
    artifacts: dict[str, str] = Field(default_factory=dict)  # name -> download URL
