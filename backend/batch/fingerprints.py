"""O-6 — the cross-wave fingerprint store and duplicate lookup.

:mod:`backend.duplicates` owns the *algorithm* (how a page is fingerprinted and how
two fingerprints compare). This module owns the *store*: recording each page's
fingerprint durably, and answering "have I seen this content before, anywhere?" as
an indexed query.

Why a separate store from :class:`~backend.batch.store.CheckpointStore`
----------------------------------------------------------------------
The same reason :mod:`backend.batch.waves` is separate: different lifecycle, different
scope. Checkpoints are per-run and become uninteresting once a run finishes;
fingerprints are **permanent and cross-run by definition** — a fingerprint recorded
in wave 1 must still be found in wave 5, months later, after wave 1's bulk artifacts
have been archived away. Folding them into the per-run work queue would tie the
lifetime of the evidence to the lifetime of the queue.

Scale posture (AC-O6-9)
-----------------------
Duplicate detection runs on **every** page, so its cost is multiplied by the whole
archive. Every query here is therefore an index hit:

* exact — equality on ``content_hash`` (+ ``wave_id`` when scope is ``wave``);
* near — equality on ``near_bucket`` against a bounded ``IN`` list of
  ``BUCKET_BITS + 1`` probe values, then a Hamming comparison in Python over the
  small candidate set.

Neither grows with corpus size, so ingesting N pages costs O(N log N) total matching
work rather than O(N²). :meth:`FingerprintStore.match` is the single entry point, so
there is exactly one definition of "is this a duplicate" for the sequential and
parallel paths to share — the two must not be able to disagree (AC-O6-7).

Failure posture
---------------
Duplicate detection is a *safety net*, not a gate. A page whose fingerprint cannot be
computed or looked up must still be classified and delivered: losing detection on one
page costs a possible duplicate reaching review, whereas failing the page costs the
page. So :func:`safe_match` and :meth:`FingerprintStore.record` swallow and log their
failures rather than propagating them (the caller sites are annotated with the same
reasoning), and the pipeline treats "no match" and "could not check" identically.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy import tuple_ as sa_tuple
from sqlalchemy.orm import sessionmaker

from backend.batch.models_db import BATCH_TABLES, DocumentFingerprintRow
from backend.db import (
    Base,
    SessionLocal,
    build_engine,
    engine as _global_engine,
    is_sqlite_engine,
    resolve_store_url,
)
from backend.duplicates import (
    Fingerprint,
    bucket_probes,
    fingerprint_text,
    from_signed64,
    hamming_distance,
    similarity,
    to_signed64,
)
from backend.observability import log_event

logger = logging.getLogger(__name__)

#: ``settings.duplicates.scope`` values. ``GLOBAL`` (the default) matches across every
#: wave — the point of the story; ``WAVE`` restricts matching to the current wave, for
#: a deployment that treats each wave as an independent delivery (AC-O6-4).
SCOPE_GLOBAL = "global"
SCOPE_WAVE = "wave"

#: How a match was found — recorded on the match and surfaced to the reviewer, because
#: "byte-for-byte the same text" and "96% similar" warrant different scrutiny.
KIND_EXACT = "exact"
KIND_NEAR = "near"


@dataclass(frozen=True)
class DuplicateMatch:
    """A prior instance of this page's content — the resolvable link (AC-O6-5).

    Carries everything a reviewer needs to *reach* the original (page id, wave, run,
    document instance, source file, and the package path when the prior wave was
    packaged), not merely a claim that one exists.

    ``similarity`` is 1.0 for an exact match and the fingerprint agreement for a near
    match; ``distance`` is the Hamming distance (0 for exact).
    """

    kind: str  # KIND_EXACT | KIND_NEAR
    page_id: str
    wave_id: str | None
    run_id: str | None
    document_instance_id: str | None
    source_file_id: str
    source_file_name: str | None
    source_page_number: int
    first_seen_at: str | None
    packaged: bool
    package_path: str | None
    similarity: float
    distance: int

    @property
    def is_exact(self) -> bool:
        return self.kind == KIND_EXACT

    def explain(self) -> str:
        """Reviewer-facing sentence for ``routing_reason_detail`` (AC-O6-3).

        Says what was matched, how strongly, and where the original is — a reviewer
        should be able to act on this line without opening the database. Deliberately
        free of document *content*: it names ids and locations only (S-1).
        """
        where = f"wave {self.wave_id}" if self.wave_id else "an earlier run"
        if self.is_exact:
            what = "exact content match"
        else:
            what = f"near-duplicate match ({self.similarity:.3f} similarity)"
        located = f"; original packaged at {self.package_path}" if self.package_path else ""
        return (
            f"{what} of page {self.page_id} from {where}"
            f"{located} — confirm this is a re-delivery before filing"
        )

    def to_dict(self) -> dict:
        """Stable JSON shape for the review queue payload and the API (AC-O6-5)."""
        return {
            "kind": self.kind,
            "page_id": self.page_id,
            "wave_id": self.wave_id,
            "run_id": self.run_id,
            "document_instance_id": self.document_instance_id,
            "source_file_id": self.source_file_id,
            "source_file_name": self.source_file_name,
            "source_page_number": self.source_page_number,
            "first_seen_at": self.first_seen_at,
            "packaged": self.packaged,
            "package_path": self.package_path,
            "similarity": round(self.similarity, 6),
            "distance": self.distance,
        }


def _iso(value: datetime) -> str:
    return value.isoformat()


def _now() -> datetime:
    return datetime.now(timezone.utc)


class FingerprintStore:
    """Durable cross-wave fingerprints + the duplicate lookup (O-6).

    Construction mirrors :class:`~backend.batch.store.CheckpointStore` and
    :class:`~backend.batch.waves.WaveStore` exactly: ``FingerprintStore(path)`` builds
    a dedicated engine (test isolation), ``FingerprintStore()`` uses the process-wide
    ``DATABASE_URL`` engine. SQLite auto-creates the tables; Postgres gets them from
    Alembic (AC-O6-10).
    """

    def __init__(self, path: str | None = None) -> None:
        if path is None:
            self.path = str(_global_engine.url)
            self._Session = SessionLocal
            self._engine = _global_engine
            self._owns_engine = False
        else:
            self.path = str(path)
            self._engine = build_engine(resolve_store_url(path))
            self._Session = sessionmaker(
                bind=self._engine, expire_on_commit=False, future=True
            )
            self._owns_engine = True
        if is_sqlite_engine(self._engine):
            Base.metadata.create_all(self._engine, tables=list(BATCH_TABLES))

    # ------------------------------------------------------------------ record
    def record(
        self,
        page_id: str,
        fingerprint: Fingerprint,
        *,
        source_file_id: str,
        source_page_number: int,
        source_file_name: str | None = None,
        document_instance_id: str | None = None,
        wave_id: str | None = None,
        run_id: str | None = None,
        now: datetime | None = None,
    ) -> None:
        """Record (or refresh) this page's fingerprint — **exactly once** (AC-O6-1).

        Keyed by ``page_id``, so a resume or a quarantine retry that reprocesses the
        same page updates its single row rather than adding a second instance. That
        idempotency is what stops a resumed run from detecting every reprocessed page
        as a duplicate of itself.

        ``first_seen_at`` is preserved on an update: it records when this content was
        *first* seen, which is the fact a reviewer resolving a duplicate needs. The
        fingerprint columns are refreshed because a re-read of the page (better OCR
        after a retry) can legitimately produce a better fingerprint.
        """
        stamp = _iso(now or _now())
        with self._Session.begin() as s:
            row = s.get(DocumentFingerprintRow, page_id)
            if row is None:
                row = DocumentFingerprintRow(page_id=page_id, first_seen_at=stamp)
                s.add(row)
            row.content_hash = fingerprint.content_hash
            # Stored SIGNED: a SimHash is an unsigned 64-bit bit vector, but SQL
            # BIGINT is signed and would reject the ~half of fingerprints whose top
            # bit is set (see backend.duplicates.to_signed64).
            row.near_hash = (
                None if fingerprint.near_hash is None
                else to_signed64(fingerprint.near_hash)
            )
            row.near_bucket = fingerprint.near_bucket
            row.source_file_id = source_file_id
            row.source_page_number = source_page_number
            row.source_file_name = source_file_name
            row.document_instance_id = document_instance_id
            row.wave_id = wave_id
            row.run_id = run_id

    def get(self, page_id: str) -> DocumentFingerprintRow | None:
        with self._Session() as s:
            return s.get(DocumentFingerprintRow, page_id)

    def count(self) -> int:
        from sqlalchemy import func

        with self._Session() as s:
            return int(s.scalar(select(func.count()).select_from(DocumentFingerprintRow)) or 0)

    # ------------------------------------------------------------------- match
    def match(
        self,
        page_id: str,
        fingerprint: Fingerprint,
        *,
        wave_id: str | None = None,
        scope: str = SCOPE_GLOBAL,
        near_enabled: bool = True,
        near_threshold: float = 0.88,
    ) -> DuplicateMatch | None:
        """The prior instance of this content, or ``None`` — THE duplicate lookup.

        Exact matching is tried first and wins: a byte-identical text match is a
        stronger, cheaper, and unambiguous statement than a similarity score, so
        there is no reason to spend the near query when it holds.

        ``page_id`` is excluded from its own results — a page is never its own
        duplicate (AC-O6-1/AC-O6-4).

        **Only genuinely PRIOR instances count** (AC-O6-1). Excluding the page's own
        row is necessary but not sufficient: once this page has been fingerprinted,
        *later* pages with the same content are recorded too, so a re-processing of it
        (a resume, a quarantine retry, a re-run) would otherwise match one of those
        and be flagged a duplicate of a copy that did not exist when it was first
        seen. Whether a page is a duplicate must not depend on how many times it has
        been processed since. So when this page already has a fingerprint, candidates
        are restricted to those first seen no later than its own ``first_seen_at`` —
        which makes the answer stable across every reprocessing, and keeps the
        original of a set of copies reporting "not a duplicate" rather than the pair
        pointing at each other.

        ``scope=SCOPE_WAVE`` restricts matching to ``wave_id``; ``SCOPE_GLOBAL`` (the
        default) spans every wave — the cross-wave guarantee the story is named for
        (AC-O6-4).

        Returns the **earliest** matching instance (by ``first_seen_at``), so a page
        links to the original rather than to whichever copy the index happened to
        return: with three copies of a document, all later ones point at the first.
        """
        with self._Session() as s:
            # The page's own prior fingerprint, if it has been processed before. Its
            # timestamp is the cut-off that makes re-processing idempotent (above).
            own = s.get(DocumentFingerprintRow, page_id)
            seen_before = own.first_seen_at if own is not None else None
            exact = self._match_exact(
                s, page_id, fingerprint, wave_id, scope, seen_before
            )
            if exact is not None:
                return exact
            if near_enabled and fingerprint.has_near:
                return self._match_near(
                    s, page_id, fingerprint, wave_id, scope, near_threshold, seen_before
                )
        return None

    def _match_exact(
        self,
        s,
        page_id: str,
        fingerprint: Fingerprint,
        wave_id: str | None,
        scope: str,
        seen_before: str | None = None,
    ) -> DuplicateMatch | None:
        """Index hit on ``content_hash`` (+ ``wave_id`` under wave scope)."""
        stmt = select(DocumentFingerprintRow).where(
            DocumentFingerprintRow.content_hash == fingerprint.content_hash,
            DocumentFingerprintRow.page_id != page_id,
        )
        stmt = self._scoped(stmt, wave_id, scope)
        stmt = self._prior_only(stmt, seen_before, page_id)
        # Earliest first: link to the original, not to an arbitrary later copy.
        row = s.scalars(
            stmt.order_by(
                DocumentFingerprintRow.first_seen_at, DocumentFingerprintRow.page_id
            ).limit(1)
        ).first()
        if row is None:
            return None
        return _to_match(row, kind=KIND_EXACT, sim=1.0, distance=0)

    def _match_near(
        self,
        s,
        page_id: str,
        fingerprint: Fingerprint,
        wave_id: str | None,
        scope: str,
        near_threshold: float,
        seen_before: str | None = None,
    ) -> DuplicateMatch | None:
        """Bucketed candidate fetch, then Hamming comparison over the small set.

        The ``IN`` list is the fingerprint's own bucket plus its single-bit
        neighbours — a fixed 17 values, so this stays an index hit whose cost does
        not grow with the corpus (see :func:`backend.duplicates.bucket_probes` for
        the recall trade-off that buys).
        """
        assert fingerprint.near_hash is not None  # guarded by has_near at the call site
        probes = bucket_probes(fingerprint.near_hash)
        stmt = select(DocumentFingerprintRow).where(
            DocumentFingerprintRow.near_bucket.in_(probes),
            DocumentFingerprintRow.page_id != page_id,
            DocumentFingerprintRow.near_hash.is_not(None),
        )
        stmt = self._scoped(stmt, wave_id, scope)
        stmt = self._prior_only(stmt, seen_before, page_id)
        best: DuplicateMatch | None = None
        for row in s.scalars(
            stmt.order_by(
                DocumentFingerprintRow.first_seen_at, DocumentFingerprintRow.page_id
            )
        ):
            # Back to unsigned before any bit comparison (stored signed for BIGINT).
            candidate = from_signed64(int(row.near_hash))
            sim = similarity(fingerprint.near_hash, candidate)
            if sim < near_threshold:
                continue
            # Strictly greater, so among equally-similar candidates the earliest
            # (this query is ordered by first_seen_at) is the one kept — link to the
            # original, consistently with the exact path.
            if best is None or sim > best.similarity:
                best = _to_match(
                    row,
                    kind=KIND_NEAR,
                    sim=sim,
                    distance=hamming_distance(fingerprint.near_hash, candidate),
                )
        return best

    @staticmethod
    def _prior_only(stmt, seen_before: str | None, page_id: str | None = None):
        """Restrict candidates to instances that genuinely PRECEDE this page.

        The idempotency guard for re-processing (see :meth:`match`). ``None`` — this
        page has never been fingerprinted — means every recorded instance is prior, so
        no predicate is added and a first-time page compares against the whole corpus.

        "Precedes" is ``(first_seen_at, page_id)``, not ``first_seen_at`` alone. The
        timestamp by itself is not a total order: a run that fingerprints two copies of
        the same document in the same instant gives them identical stamps, and a
        ``<=`` on the timestamp alone then lets each match the other — so reprocessing
        the *first* copy would flag it as a duplicate of the second (caught by a
        same-timestamp test). Adding ``page_id`` as the tie-break makes the ordering
        total and matches the ``ORDER BY`` both lookups use, so exactly one of a
        same-instant pair is the original and it stays the original however many
        times either is reprocessed.

        Compared as ISO-8601 **strings**, which is sound because the format is
        lexicographically ordered and every writer here stamps it the same way (the
        repo-wide timestamp convention).
        """
        if seen_before is None:
            return stmt
        if page_id is None:  # pragma: no cover - both are passed together
            return stmt.where(DocumentFingerprintRow.first_seen_at <= seen_before)
        return stmt.where(
            sa_tuple(
                DocumentFingerprintRow.first_seen_at, DocumentFingerprintRow.page_id
            )
            < sa_tuple(seen_before, page_id)
        )

    @staticmethod
    def _scoped(stmt, wave_id: str | None, scope: str):
        """Apply ``scope: wave`` as an indexed predicate (AC-O6-4).

        A wave-scoped lookup with no wave id would silently match nothing useful, so
        it is treated as "compare against the wave-less population" by filtering on
        the same NULL — explicit rather than accidental.
        """
        if scope == SCOPE_WAVE:
            if wave_id is None:
                return stmt.where(DocumentFingerprintRow.wave_id.is_(None))
            return stmt.where(DocumentFingerprintRow.wave_id == wave_id)
        return stmt

    # --------------------------------------------------------------- packaging
    def mark_packaged(
        self, page_ids: list[str], *, package_path: str | None = None
    ) -> int:
        """Flag these pages' fingerprints as delivered, with where they landed.

        Called when a wave is packaged, so a *later* duplicate can tell the reviewer
        the original was actually delivered and where (AC-O6-5) — "a duplicate of a
        page that shipped" and "a duplicate of a page still in review" call for
        different decisions.
        """
        if not page_ids:
            return 0
        updated = 0
        with self._Session.begin() as s:
            for page_id in page_ids:
                row = s.get(DocumentFingerprintRow, page_id)
                if row is None:
                    continue
                row.packaged = True
                if package_path is not None:
                    row.package_path = package_path
                updated += 1
        return updated

    def close(self) -> None:
        if self._owns_engine:
            self._engine.dispose()


def _to_match(
    row: DocumentFingerprintRow, *, kind: str, sim: float, distance: int
) -> DuplicateMatch:
    return DuplicateMatch(
        kind=kind,
        page_id=row.page_id,
        wave_id=row.wave_id,
        run_id=row.run_id,
        document_instance_id=row.document_instance_id,
        source_file_id=row.source_file_id,
        source_file_name=row.source_file_name,
        source_page_number=row.source_page_number,
        first_seen_at=row.first_seen_at,
        packaged=bool(row.packaged),
        package_path=row.package_path,
        similarity=sim,
        distance=distance,
    )


# --------------------------------------------------------------------------- #
# The pipeline-facing helper: fingerprint, look up, record — failure-tolerant
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class DuplicateDecision:
    """What duplicate detection concluded for one page.

    ``match`` is the prior instance when this page is a duplicate, else ``None``.
    ``checked`` is False when detection could not run (disabled, or an error) — kept
    distinct from "ran and found nothing" so a log or a test can tell the difference
    between a clean page and an unchecked one.
    """

    match: DuplicateMatch | None
    checked: bool
    fingerprint: Fingerprint | None = None

    @property
    def is_duplicate(self) -> bool:
        return self.match is not None


def detect_and_record(
    store: FingerprintStore,
    page_id: str,
    text: str,
    *,
    source_file_id: str,
    source_page_number: int,
    source_file_name: str | None = None,
    document_instance_id: str | None = None,
    wave_id: str | None = None,
    run_id: str | None = None,
    scope: str = SCOPE_GLOBAL,
    near_enabled: bool = True,
    near_threshold: float = 0.88,
    now: datetime | None = None,
) -> DuplicateDecision:
    """Fingerprint a page, look for a prior instance, and record it — in that order.

    THE call both pipeline paths make, so exact/near matching, scoping, and the
    recording of provenance are defined once and cannot diverge between the
    sequential orchestrator and the parallel worker (AC-O6-7).

    **Order matters and is deliberate.** The lookup happens *before* this page's own
    fingerprint is recorded — otherwise every page would match the row it had just
    written. The record then always happens (even for a page that IS a duplicate), so
    a third copy links to the first rather than going undetected (AC-O6-1).

    **Never raises.** A fingerprinting or lookup failure degrades to
    ``DuplicateDecision(match=None, checked=False)`` and is logged: duplicate
    detection is a safety net, and dropping a page because the net tore would be the
    worse outcome (see the module docstring).
    """
    try:
        fingerprint = fingerprint_text(text)
    except Exception as exc:  # noqa: BLE001 - never fail a page over a fingerprint
        # The page id is safe to log (an opaque content digest); the text is not.
        log_event(
            logger,
            logging.WARNING,
            "duplicates.fingerprint.failed",
            page_id=page_id,
            error_type=type(exc).__name__,
        )
        return DuplicateDecision(match=None, checked=False)

    match: DuplicateMatch | None = None
    checked = True
    try:
        match = store.match(
            page_id,
            fingerprint,
            wave_id=wave_id,
            scope=scope,
            near_enabled=near_enabled,
            near_threshold=near_threshold,
        )
    except Exception as exc:  # noqa: BLE001 - a lookup outage must not fail the page
        checked = False
        log_event(
            logger,
            logging.ERROR,
            "duplicates.lookup.failed",
            page_id=page_id,
            error_type=type(exc).__name__,
        )

    try:
        store.record(
            page_id,
            fingerprint,
            source_file_id=source_file_id,
            source_page_number=source_page_number,
            source_file_name=source_file_name,
            document_instance_id=document_instance_id,
            wave_id=wave_id,
            run_id=run_id,
            now=now,
        )
    except Exception as exc:  # noqa: BLE001 - a write outage must not fail the page
        log_event(
            logger,
            logging.ERROR,
            "duplicates.record.failed",
            page_id=page_id,
            error_type=type(exc).__name__,
        )

    if match is not None:
        # Ids, kind, and similarity only — never the matched text (S-1).
        log_event(
            logger,
            logging.INFO,
            "duplicates.matched",
            page_id=page_id,
            reason=match.kind,
            result=match.page_id,
            status="duplicate",
        )
    return DuplicateDecision(match=match, checked=checked, fingerprint=fingerprint)
