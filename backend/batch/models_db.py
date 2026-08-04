"""SQLAlchemy ORM models for the batch checkpoint substrate (K-1).

Three tables, all on the shared :class:`~backend.db.Base` so they migrate on
either engine (SQLite dev/test, Postgres prod), following the auth store's
portability conventions (:mod:`backend.auth.models_db`):

* ``batch_runs`` — one row per run: its state machine
  (``pending``/``running``/``completed``/``interrupted``/``failed``), worker count,
  the throughput metrics stored with run history (pages/hour, duration — AC10), and
  the O-2 checkpoint marker + resume provenance (``last_checkpoint_position``,
  ``resume_count``, ``last_resumed_by``).
* ``batch_checkpoint`` — the durable work queue: one row per (run, page) with its
  processing status (``pending``/``processing``/``done``/``quarantined``). This is
  what survives a restart so a resume reprocesses only unfinished pages (AC2), and
  (O-5) it is also the quarantine record: a failed page keeps its row and carries
  the failure category, stage, timestamp, and attempt count, so quarantine state
  lives *alongside* run state instead of in a separate ad hoc store (O-5 §4).
* ``batch_page_result`` — the per-page classification result (the ``predicted_type``
  the F-3 idempotency check looks up). Keyed by the content-addressed ``page_id``
  so a page already classified in a prior run is never re-run (AC3).
* ``document_fingerprints`` — (O-6) the cross-wave content fingerprint per page, with
  the two indexes that keep duplicate lookup an index hit rather than a scan.

Timestamps stay ISO-8601 **strings** (like ``backend.auth.models_db``) so the
same metadata works identically on SQLite and Postgres and the dataclasses the
store returns expose them as ``str``.
"""
from __future__ import annotations

from sqlalchemy import BigInteger, Boolean, Float, Index, Integer, String
from sqlalchemy.orm import Mapped, mapped_column

from backend.db import Base


class BatchRunRow(Base):
    """One batch run and its state machine + throughput history (``batch_runs``)."""

    __tablename__ = "batch_runs"

    run_id: Mapped[str] = mapped_column(String, primary_key=True)
    batch_id: Mapped[str] = mapped_column(String, nullable=False)
    # 'pending' | 'running' | 'completed' | 'interrupted'
    status: Mapped[str] = mapped_column(String, nullable=False)
    worker_count: Mapped[int] = mapped_column(Integer, nullable=False)
    input_dir: Mapped[str | None] = mapped_column(String, nullable=True)
    started_at: Mapped[str | None] = mapped_column(String, nullable=True)
    completed_at: Mapped[str | None] = mapped_column(String, nullable=True)
    # AC10: throughput metrics stored with run history.
    total_pages: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    duration_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    pages_per_hour: Mapped[float | None] = mapped_column(Float, nullable=True)

    # --- O-2: the checkpoint marker + resume provenance -------------------- #
    # The "last checkpoint position" (O-2 Task 1): how many pages of this run had
    # reached a terminal state (done|error) as of the last checkpoint refresh. It is
    # a *summary* for operators and the resume audit entry — the authoritative
    # progress record is always the batch_checkpoint rows themselves, which is why a
    # slightly stale marker can never cause a page to be skipped or redone. Refreshed
    # every ``BATCH_CHECKPOINT_INTERVAL`` terminal pages (default 1 = every page).
    last_checkpoint_position: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0
    )
    last_checkpoint_at: Mapped[str | None] = mapped_column(String, nullable=True)
    # Resume provenance: how many times this run has been resumed, and who/what did
    # it last. A run with resume_count > 0 and status 'running' is the spec's
    # "resumed" state (see RunStatus for why that is not a separate status value).
    resume_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    last_resumed_at: Mapped[str | None] = mapped_column(String, nullable=True)
    last_resumed_by: Mapped[str | None] = mapped_column(String, nullable=True)

    # --- O-4: the wave this run belongs to, if any ------------------------- #
    # NULLABLE on purpose. A run started with `docsort-batch start` and no wave is
    # still a perfectly valid run (AC-O4-9) — waves are a management layer over
    # runs, not a precondition for them. Indexed because "which runs are in this
    # wave" is the hot query behind every wave status read.
    wave_id: Mapped[str | None] = mapped_column(String, nullable=True)

    __table_args__ = (Index("idx_batch_runs_wave", "wave_id"),)


class BatchCheckpointRow(Base):
    """One (run, page) work item and its status (``batch_checkpoint``)."""

    __tablename__ = "batch_checkpoint"

    run_id: Mapped[str] = mapped_column(String, primary_key=True)
    page_id: Mapped[str] = mapped_column(String, primary_key=True)
    # 'pending' | 'processing' | 'done' | 'quarantined' (legacy rows: 'error')
    status: Mapped[str] = mapped_column(String, nullable=False)
    worker_id: Mapped[str | None] = mapped_column(String, nullable=True)
    # Source locator so a worker can re-open the page without re-scanning the dir.
    # This is also what makes a bulk retry possible without a full batch re-run
    # (O-5 Task 3): a quarantined row already knows how to re-open its own page.
    source_file_id: Mapped[str] = mapped_column(String, nullable=False)
    source_file_name: Mapped[str] = mapped_column(String, nullable=False)
    source_file_path: Mapped[str] = mapped_column(String, nullable=False)
    source_page_number: Mapped[int] = mapped_column(Integer, nullable=False)
    started_at: Mapped[str | None] = mapped_column(String, nullable=True)
    completed_at: Mapped[str | None] = mapped_column(String, nullable=True)
    # The free-text failure detail ("<TypeName>: <message>"). The *category* an
    # operator groups and counts by is `quarantine_reason`; this is the specific
    # message behind it, kept for whoever needs to read one entry in full.
    error_message: Mapped[str | None] = mapped_column(String, nullable=True)

    # --- O-5: the quarantine record ---------------------------------------- #
    # A closed-set category (backend.batch.quarantine.QuarantineReason) and the
    # stage that raised it (PipelineStage), so the quarantine list and the
    # reconciliation report can group failures meaningfully rather than showing N
    # distinct exception strings (O-5 §4).
    quarantine_reason: Mapped[str | None] = mapped_column(String, nullable=True)
    quarantine_stage: Mapped[str | None] = mapped_column(String, nullable=True)
    quarantined_at: Mapped[str | None] = mapped_column(String, nullable=True)
    # How many times this page has failed. Incremented on every failure, and
    # deliberately NOT reset by a retry or by a later success: "this page needed
    # three attempts" is exactly the fact O-5 Task 3 wants visible, so a page that
    # keeps failing is a growing count rather than a silently-replaced record.
    quarantine_attempts: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0
    )

    # Claim/scan by (run_id, status) — the hot query for atomic page claiming, and
    # the same index the quarantine listing walks (status = 'quarantined').
    __table_args__ = (
        Index("idx_batch_checkpoint_run_status", "run_id", "status"),
    )


class BatchPageResultRow(Base):
    """The per-page classification result — the F-3 ``predicted_type`` (``batch_page_result``).

    Keyed by the content-addressed ``page_id`` (``<source_file_id>#p<n>``): because
    ``source_file_id`` is the SHA-256 of the file bytes, the same page across
    different runs has the same id, so the idempotency check ("already classified?")
    holds across runs, not just within one.
    """

    __tablename__ = "batch_page_result"

    page_id: Mapped[str] = mapped_column(String, primary_key=True)
    source_file_id: Mapped[str] = mapped_column(String, nullable=False)
    source_page_number: Mapped[int] = mapped_column(Integer, nullable=False)
    predicted_type: Mapped[str] = mapped_column(String, nullable=False)
    document_family: Mapped[str | None] = mapped_column(String, nullable=True)
    classification_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    # The full validated PageRecord as JSON, so the run can rebuild page_records.jsonl.
    record_json: Mapped[str] = mapped_column(String, nullable=False)
    classified_at: Mapped[str | None] = mapped_column(String, nullable=True)
    classifier_version: Mapped[str | None] = mapped_column(String, nullable=True)
    run_id: Mapped[str | None] = mapped_column(String, nullable=True)

    # The O-2 idempotency lookup is a PRIMARY KEY hit on page_id (already indexed —
    # it must never degrade to a scan at archive scale). This index serves the other
    # direction: "which results belong to this run", walked by the output rebuild.
    __table_args__ = (
        Index("idx_batch_page_result_run", "run_id"),
    )


class WaveRow(Base):
    """One wave of an archive migration and its stored accounting (``waves``, O-4).

    A wave is the management unit above a run: a named, tracked set of source blobs
    that moves through ``queued -> processing -> review -> packaged -> archived``.
    A 2M-page backlog is a program of waves, not one giant run.

    **The accounting and throughput columns are stored, not derived.** Recomputing
    them would mean aggregating ``batch_checkpoint`` — millions of rows — on every
    dashboard poll and every ``wave status``, which is precisely the query that must
    stay cheap at archive scale (AC-O4-8). They are refreshed by
    :meth:`~backend.batch.waves.WaveStore.refresh_accounting` when a run in the wave
    reaches a terminal state, so a read is a single-row primary-key hit.
    """

    __tablename__ = "waves"

    wave_id: Mapped[str] = mapped_column(String, primary_key=True)
    name: Mapped[str] = mapped_column(String, nullable=False)
    # queued | processing | review | packaged | archived (see waves.WaveStatus)
    status: Mapped[str] = mapped_column(String, nullable=False)
    source_dir: Mapped[str | None] = mapped_column(String, nullable=True)
    created_by: Mapped[str | None] = mapped_column(String, nullable=True)
    created_at: Mapped[str | None] = mapped_column(String, nullable=True)
    started_at: Mapped[str | None] = mapped_column(String, nullable=True)
    completed_at: Mapped[str | None] = mapped_column(String, nullable=True)
    archived_at: Mapped[str | None] = mapped_column(String, nullable=True)

    # --- stored page accounting (AC-O4-3) ---------------------------------- #
    # Invariant, enforced by refresh_accounting and asserted in tests:
    #   pages_total == pages_done + pages_in_review + pages_quarantined + pages_remaining
    pages_total: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    pages_done: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    pages_in_review: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    # O-5 forward-compat: today this counts batch_checkpoint rows in `error`, which
    # is exactly the page set O-5 will formalize into a `batch_quarantine` table
    # with reasons and bulk retry. The column and the invariant above do not change
    # when O-5 lands — only the body of WaveStore._count_quarantined does.
    pages_quarantined: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    pages_packaged: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    # --- stored throughput (AC-O4-4) --------------------------------------- #
    elapsed_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    pages_per_hour: Mapped[float | None] = mapped_column(Float, nullable=True)

    # Set by `wave archive`: bytes reclaimed, recorded so the operator can show what
    # the archive step bought. The manifest/reconciliation/audit are never deleted.
    archived_bytes: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    __table_args__ = (Index("idx_waves_status", "status"),)


class WaveBlobRow(Base):
    """One source blob enrolled in a wave (``wave_blobs``, O-4).

    Recording the blobs at wave-creation time — with their page counts — is what
    lets a wave report ``pages_total`` before a single page has been processed, so
    an operator can see the size of the job they are about to start.
    """

    __tablename__ = "wave_blobs"

    wave_id: Mapped[str] = mapped_column(String, primary_key=True)
    source_file_id: Mapped[str] = mapped_column(String, primary_key=True)
    source_file_name: Mapped[str] = mapped_column(String, nullable=False)
    source_file_path: Mapped[str] = mapped_column(String, nullable=False)
    page_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    # pending | processing | done — per-blob rollup, for the blob list in the UI.
    status: Mapped[str] = mapped_column(String, nullable=False, default="pending")

    __table_args__ = (Index("idx_wave_blobs_wave", "wave_id"),)


class DocumentFingerprintRow(Base):
    """One page's content fingerprint, for cross-wave duplicate detection (``document_fingerprints``, O-6).

    The durable record of "this content has been seen before, here". Keyed by
    ``page_id`` (the content-addressed ``<source_file_id>#p<n>``) so re-processing a
    page — a resume, a quarantine retry — upserts the same row instead of recording a
    second instance of the same page (AC-O6-1). Without that key a resumed run would
    make every reprocessed page a duplicate *of itself*.

    **The two indexes are the feature, not an optimization** (AC-O6-9). Duplicate
    detection asks "has any of 2M prior pages this content?" on every page, so a scan
    is not a slow implementation — it is an O(N²) ingest. ``idx_..._content`` serves
    exact matching; ``idx_..._bucket`` serves near matching, which is precisely why
    ``near_bucket`` (the fingerprint's leading bits) is stored as its own indexed
    column rather than being derived from ``near_hash`` at query time: a computed
    prefix cannot be indexed for equality, so the lookup would degrade to the scan
    the story forbids.

    Provenance columns (``wave_id``, ``run_id``, ``document_instance_id``, the source
    locator) exist so a match is **resolvable, not just detected** (AC-O6-5): a
    reviewer looking at a flagged page must be able to reach the original, which
    means the prior instance's wave, run, and document must be answerable from this
    row alone — without re-reading a run's outputs, which archiving may have
    reclaimed.
    """

    __tablename__ = "document_fingerprints"

    page_id: Mapped[str] = mapped_column(String, primary_key=True)
    # SHA-256 of the page's NORMALIZED TEXT (backend.duplicates.content_hash) — not
    # of the file bytes. A byte-identical redelivery is already collapsed by F-3
    # idempotency; what this catches is the same document arriving as a different
    # file (re-scanned, re-exported). Stored as hex so it is engine-portable.
    content_hash: Mapped[str] = mapped_column(String, nullable=False)
    # SimHash of the normalized text, as a signed 64-bit int. NULLABLE: a page with
    # too little text to fingerprint (blank/near-blank) gets exact matching only —
    # a fingerprint over a handful of shingles would collide with everything.
    near_hash: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    # The near_hash's leading bits — the candidate bucket the near lookup queries by
    # equality. NULL exactly when near_hash is NULL.
    near_bucket: Mapped[int | None] = mapped_column(Integer, nullable=True)

    # --- provenance: what this content was, and where (AC-O6-5) -------------- #
    document_instance_id: Mapped[str | None] = mapped_column(String, nullable=True)
    # Nullable throughout: duplicate detection works for a wave-less run too, and a
    # sequential `docsort run` has no run/wave at all (AC-O4-9's posture).
    wave_id: Mapped[str | None] = mapped_column(String, nullable=True)
    run_id: Mapped[str | None] = mapped_column(String, nullable=True)
    source_file_id: Mapped[str] = mapped_column(String, nullable=False)
    source_file_name: Mapped[str | None] = mapped_column(String, nullable=True)
    source_page_number: Mapped[int] = mapped_column(Integer, nullable=False)
    first_seen_at: Mapped[str | None] = mapped_column(String, nullable=True)
    # Set once the owning wave is packaged, so a reviewer can be told WHERE the
    # original was delivered (AC-O6-5) rather than only that it exists.
    packaged: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    package_path: Mapped[str | None] = mapped_column(String, nullable=True)

    __table_args__ = (
        # Exact-duplicate lookup. Composite with wave_id so `scope: wave` filters on
        # the index too, instead of fetching every global match and discarding most.
        Index("idx_document_fingerprints_content", "content_hash", "wave_id"),
        # Near-duplicate candidate fetch: equality on the bucket (see the class
        # docstring for why the bucket is stored rather than computed).
        Index("idx_document_fingerprints_bucket", "near_bucket", "wave_id"),
    )


#: For ``Base.metadata.create_all(engine, tables=BATCH_TABLES)`` — the store
#: auto-creates these on SQLite (zero-setup dev/test); Postgres gets them from Alembic.
BATCH_TABLES = (
    BatchRunRow.__table__,
    BatchCheckpointRow.__table__,
    BatchPageResultRow.__table__,
    WaveRow.__table__,
    WaveBlobRow.__table__,
    DocumentFingerprintRow.__table__,
)
