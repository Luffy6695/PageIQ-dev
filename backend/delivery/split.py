"""N-COMBINED T1/T2/T3 — byte-preserved split + separator drop + review hold-back.

Turn the segmentation result into physical documents: for each
:class:`~backend.segment.DocumentInstance` write one standalone PDF containing
exactly that instance's original pages, **byte-for-byte unmodified** (pages are
copied via :meth:`pypdf.PdfWriter.add_page`; nothing is re-rendered, re-encoded,
or reflowed). This is the "splitting is physical, not referential" rule of the
delivery contract (N-COMBINED §1) — the output is documents, not coordinates into
a blob.

Why locators, not a single source path (N-COMBINED §0.3)
--------------------------------------------------------
A run's page order can interleave pages from *many* source PDFs (a folder ingest
streams every blob into one ordered stream — :func:`backend.ingest.iter_blob_dir`),
and ``DocumentInstance.page_indices`` index into that combined order. A single
source path therefore cannot locate every page. Instead we take the ordered
:class:`~backend.models.PageHandle` locators the pipeline already produced — each
carries ``source_file_path`` + ``source_page_number`` — so this stage opens the
*exact* source PDF and selects the *exact* pages (N-COMBINED §0.3). This is why
the story's illustrative ``split_blob(source_pdf_path, ...)`` sketch is realised
here as a locator sequence.

Determinism (N-COMBINED §0.5, AC5)
----------------------------------
For "same input -> same package": instances are written in a stable order
(source_file_id, first source_page_number) and each written PDF has its metadata
**normalized** (fixed producer, no ``/CreationDate`` / ``/ModDate``) so byte
content — and therefore the SHA-256 checksums a later package build computes — is
reproducible across runs. pypdf's :meth:`PdfWriter.add_page` does not import the
source document's ``/Info``, so normalizing the writer's own metadata is
sufficient.

Separator/blank drop (N-COMBINED §1 / AC2, T2)
----------------------------------------------
When page records are supplied and ``delivery.drop_separators`` is on, pages whose
``PageRecord.exception_reason`` is ``blank``/``separator`` are excluded from the
output PDFs. The source of truth is the record's ``exception_reason`` (set upstream
by the segmenter/extract); this stage never re-detects a separator. **Every drop is
recorded** in :attr:`SplitResult.dropped_pages` so the manifest (T5) and
reconciliation (T6) can account for it — a dropped page is never lost silently. A
separator page segments into its own instance upstream, so dropping it simply
yields no document for that instance.

Duplicate withholding (O-6 / AC-O6-6)
-------------------------------------
A page whose content was already delivered — flagged upstream with
``exception_reason: duplicate`` and a ``duplicate_of_page_id`` link by cross-wave
duplicate detection — is excluded from the output tree, so **the destination
repository never receives the same document twice**. Each exclusion is recorded in
:attr:`SplitResult.duplicate_pages` (naming the prior instance) and reconciliation
reports it in its own ``duplicate`` bucket, distinct from the separator drops.

Unlike the separator drop this is not gated on a delivery flag: withholding is the
story's guarantee, not a delivery preference. The tunable part lives upstream in
``settings.duplicates`` (whether detection runs, and how strict near matching is).

Needs-review hold-back (N-COMBINED §1 / AC3, T3)
-----------------------------------------------
A document instance that still contains a ``needs_review`` page (source of truth:
``PageRecord.review_status``) is never quietly shipped as final. A document ships
whole, so a single unresolved page marks the whole instance. Under
``delivery.needs_review_policy``:

* ``"hold"`` — the instance is routed to :attr:`SplitResult.held_documents` and kept
  OUT of the final package until resolved;
* ``"include_flagged"`` — the instance stays in :attr:`SplitResult.documents` with
  ``SplitDocument.needs_review=True`` so downstream marks it flagged, never as
  resolved.

Dropped separator pages are excluded from this check (they are not written into the
document), so a resolved document accompanied by a dropped separator is not held.

Scope
-----
This module performs the *physical split* (T1), *separator/blank drop* (T2), and
*needs_review hold-back* (T3). The remaining record-driven concerns are deliberately
**not** implemented here — they arrive in later tasks and are called out where they
will plug in:

* naming-template / folder placement -> T4 (``backend.delivery.naming``);
* manifest + per-file checksums + package tree -> T5 (``backend.delivery.package``);
* pages-in vs pages-out reconciliation -> T6 (``backend.delivery.reconcile``).

Nothing is lost silently: intentional exclusions are recorded in
:attr:`SplitResult.dropped_pages`, held instances in
:attr:`SplitResult.held_documents`, and faults in :attr:`SplitResult.skipped_pages`.
"""
from __future__ import annotations

import io
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field

from pypdf import PdfReader, PdfWriter
from pypdf.errors import PyPdfError

from backend.config import DeliveryConfig
from backend.models import ExceptionReason, PageHandle, PageRecord, ReviewStatus
from backend.segment import DocumentInstance

logger = logging.getLogger(__name__)

# N-COMBINED §1 / AC2: the exception reasons that mark a page as a blank/separator
# to be excluded from the delivery package. The source of truth is
# ``PageRecord.exception_reason`` (set upstream by the segmenter/extract via the
# orchestrator's tag stage) — this stage never re-detects a separator.
_SEPARATOR_REASONS = frozenset({ExceptionReason.BLANK, ExceptionReason.SEPARATOR})

# N-COMBINED §1 / AC3: needs_review hold-back policies (delivery.needs_review_policy).
# HOLD keeps an unresolved instance OUT of the final package; INCLUDE_FLAGGED ships
# it but marks it flagged. Values mirror the DeliverySchema pattern.
_POLICY_HOLD = "hold"
_POLICY_INCLUDE_FLAGGED = "include_flagged"

# Errors that mean "this source PDF / page could not be opened or copied" rather
# than a bug in our code. Mirrors backend.ingest._READ_ERRORS and
# backend.split._READ_ERRORS: pypdf raises PyPdfError subclasses; OSError covers
# an unreadable/missing file; ValueError a malformed structure; KeyError/IndexError
# a page the reader cannot resolve. Recorded per page, never fatal to the split.
_READ_ERRORS = (PyPdfError, OSError, ValueError, KeyError, IndexError)

# N-COMBINED §0.5: normalized metadata for every written PDF, so byte content (and
# thus checksums) is reproducible. A fixed producer plus NO creation/mod dates
# strips the run-to-run variation pypdf would otherwise carry. Replacing
# ``writer.metadata`` wholesale (rather than merging) guarantees no stray date or
# producer string survives.
_NORMALIZED_METADATA = {"/Producer": "DocSort"}


# --------------------------------------------------------------------------- #
# Result shapes
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class SplitPage:
    """One source page selected into an output document, fully self-locating.

    Carries the provenance a later manifest (T5) joins on — ``source_file_id`` +
    ``source_page_number`` are exactly the key a :class:`~backend.models.PageRecord`
    is addressed by — plus ``page_index`` (the position in the run's page order,
    i.e. the value found in ``DocumentInstance.page_indices``).
    """

    page_index: int  # index into the run's page order (DocumentInstance.page_indices)
    source_file_id: str
    source_file_name: str
    source_file_path: str
    source_page_number: int  # 1-based page number in the source PDF


@dataclass(frozen=True)
class SkippedPage:
    """A page that could not be copied into its output document.

    The split still completes; skipped pages are reported here so nothing
    disappears unaccounted for (the reconciliation report, T6, consumes this).
    """

    instance_id: str
    page_index: int
    source_page_number: int | None
    reason: str


@dataclass(frozen=True)
class DroppedPage:
    """A blank/separator page deliberately excluded from the package (T2 / AC2).

    Distinct from a :class:`SkippedPage` (a fault): a drop is an *intentional*,
    config-driven exclusion (``delivery.drop_separators``) of a page whose
    ``PageRecord.exception_reason`` is ``blank``/``separator``. Every drop is
    recorded here so the manifest (T5) and reconciliation (T6) can account for it —
    nothing disappears unaccounted for (N-COMBINED §1 "the drop is recorded").
    """

    instance_id: str
    page_index: int
    source_file_id: str
    source_page_number: int
    reason: str  # the ExceptionReason value: "blank" | "separator"


@dataclass(frozen=True)
class DuplicatePage:
    """A page excluded because its content was already delivered (O-6 AC-O6-6).

    A third exclusion category, deliberately kept distinct from both
    :class:`DroppedPage` (a blank/separator sheet — structurally not a document) and
    :class:`SkippedPage` (a fault). A duplicate is a *real* document that is being
    withheld because the destination already has it, and reconciliation reports it in
    its own ``duplicate`` bucket so "we withheld 12 pages as already-delivered" is
    never confused with "we dropped 12 separator sheets" or "12 pages failed to copy".

    ``duplicate_of_page_id`` carries the prior instance, so the exclusion is
    self-justifying: the manifest can state not merely that a page was withheld but
    which already-delivered page it duplicates.
    """

    instance_id: str
    page_index: int
    source_file_id: str
    source_page_number: int
    duplicate_of_page_id: str | None
    duplicate_of_wave_id: str | None
    similarity: float | None


@dataclass(frozen=True)
class SplitDocument:
    """One document instance rendered to a standalone, byte-preserved PDF.

    ``pdf_bytes`` is the finished PDF content (pages copied unmodified, metadata
    normalized per §0.5). It is deliberately in-memory and *unnamed*: naming (T4)
    and writing/checksumming into the package tree (T5) are separate stages, so
    this stage commits to no filename or on-disk location.

    ``needs_review`` is True when this instance still holds a ``needs_review`` page
    (T3 / AC3). Under the ``include_flagged`` policy such a document appears in
    :attr:`SplitResult.documents` carrying this flag (packaged, but never presented
    as resolved); under ``hold`` it is routed to :attr:`SplitResult.held_documents`
    instead, so a flagged document in ``documents`` only ever occurs under
    ``include_flagged``.
    """

    instance_id: str
    document_type: str
    document_family: str
    pages: list[SplitPage]
    pdf_bytes: bytes
    boundary_reason: str | None = None
    needs_review: bool = False

    @property
    def page_count(self) -> int:
        return len(self.pages)

    @property
    def source_page_numbers(self) -> list[int]:
        """1-based source page numbers written into this document, in order."""
        return [p.source_page_number for p in self.pages]


@dataclass
class SplitResult:
    """The outcome of splitting a run: the byte-preserved documents + any skips."""

    documents: list[SplitDocument] = field(default_factory=list)
    # Instances held OUT of the final package because they still contain a
    # needs_review page, under the "hold" policy (T3 / AC3). Recorded (with pages)
    # so reconciliation can account for held-for-review pages. Under
    # "include_flagged" this stays empty and such documents sit in `documents`
    # flagged instead.
    held_documents: list[SplitDocument] = field(default_factory=list)
    # Pages that could not be copied (out-of-range index, unreadable source, ...).
    # The split still completes; these are reported so nothing is silently lost.
    skipped_pages: list[SkippedPage] = field(default_factory=list)
    # Blank/separator pages intentionally excluded per delivery.drop_separators
    # (T2 / AC2). Recorded so the manifest can account for every dropped page.
    dropped_pages: list[DroppedPage] = field(default_factory=list)
    # O-6 AC-O6-6: pages withheld because their content was already delivered. Its
    # own list (not folded into dropped_pages) so reconciliation can report a
    # `duplicate` bucket distinct from the separator drops — see DuplicatePage.
    duplicate_pages: list[DuplicatePage] = field(default_factory=list)

    @property
    def document_count(self) -> int:
        return len(self.documents)

    @property
    def held_count(self) -> int:
        return len(self.held_documents)

    @property
    def pages_written(self) -> int:
        return sum(d.page_count for d in self.documents)

    @property
    def pages_held(self) -> int:
        """Pages held out of the package for review (T3 / AC3)."""
        return sum(d.page_count for d in self.held_documents)

    @property
    def pages_dropped(self) -> int:
        return len(self.dropped_pages)

    @property
    def pages_duplicate(self) -> int:
        """Pages withheld as already-delivered duplicates (O-6 AC-O6-6)."""
        return len(self.duplicate_pages)

    def summary(self) -> str:
        """One-line human summary for CLI/API output."""
        held = f", {self.held_count} document(s) held for review" if self.held_documents else ""
        dropped = f", {self.pages_dropped} separator/blank page(s) dropped" if self.dropped_pages else ""
        duplicate = (
            f", {self.pages_duplicate} duplicate page(s) withheld"
            if self.duplicate_pages else ""
        )
        skipped = f", {len(self.skipped_pages)} page(s) skipped" if self.skipped_pages else ""
        return (
            f"{self.document_count} document(s), {self.pages_written} page(s) "
            f"byte-preserved{held}{dropped}{duplicate}{skipped}."
        )


# --------------------------------------------------------------------------- #
# Core splitter — copy original pages, unmodified, into per-instance PDFs
# --------------------------------------------------------------------------- #
class BlobSplitter:
    """Writes one byte-preserved PDF per document instance from source locators.

    ``locators`` are the ordered :class:`~backend.models.PageHandle` for the run
    (index = position in the run's page order); ``instances`` is the C4
    segmentation result over those same pages (its ``page_indices`` reference the
    same positions). Each source PDF is opened once (readers are cached by path)
    and every instance's pages are copied unmodified.

    ``config`` (:class:`~backend.config.DeliveryConfig`) drives delivery-policy
    behaviour: ``drop_separators`` (T2 / AC2) and ``needs_review_policy`` (T3 /
    AC3). It defaults to the shipped defaults so a caller that only wants the
    physical split (T1) need not supply it.
    """

    def __init__(self, config: DeliveryConfig | None = None) -> None:
        self.config = config or DeliveryConfig()

    def split(
        self,
        instances: Sequence[DocumentInstance],
        locators: Sequence[PageHandle],
        records: Sequence[PageRecord] | None = None,
    ) -> SplitResult:
        """Split ``instances`` into byte-preserved PDFs, in deterministic order.

        When ``records`` are supplied and ``delivery.drop_separators`` is on,
        blank/separator pages (``exception_reason`` in ``blank``/``separator``) are
        excluded from the output and each exclusion is recorded in
        :attr:`SplitResult.dropped_pages` (AC2).

        An instance that still contains a ``needs_review`` page is not shipped as
        resolved (AC3): under ``delivery.needs_review_policy`` ``"hold"`` it is
        routed to :attr:`SplitResult.held_documents` (kept out of the package);
        under ``"include_flagged"`` it stays in :attr:`SplitResult.documents` with
        ``needs_review=True``. Without ``records`` no page is a separator or in
        review, so every page is kept and every document shipped (the T1 behaviour).
        """
        result = SplitResult()
        drop_by_key = self._drop_keys(records)
        duplicate_by_key = self._duplicate_keys(records)
        needs_review_keys = self._needs_review_keys(records)
        readers: dict[str, PdfReader | None] = {}  # source_file_path -> cached reader
        try:
            for instance in self._ordered(instances, locators):
                document = self._split_instance(
                    instance, locators, drop_by_key, duplicate_by_key,
                    needs_review_keys, readers, result,
                )
                if document is None:
                    continue
                # T3 / AC3: an unresolved instance is held out of the package under
                # "hold"; otherwise it ships (flagged when it needs review).
                if document.needs_review and self.config.needs_review_policy == _POLICY_HOLD:
                    result.held_documents.append(document)
                    logger.info(
                        "delivery.split: instance %s (%s) held for review; "
                        "kept out of the package (policy=hold)",
                        document.instance_id, document.document_type,
                    )
                else:
                    result.documents.append(document)
        finally:
            for reader in readers.values():
                if reader is not None:
                    reader.stream.close()
        return result

    def _drop_keys(
        self, records: Sequence[PageRecord] | None
    ) -> dict[tuple[str, int], str]:
        """Map ``(source_file_id, source_page_number) -> reason`` for pages to drop.

        Keyed on the page's stable source identity (not its position) so it joins
        the same way a manifest will. Empty when ``drop_separators`` is off or no
        records are supplied — so the split keeps every page and records no drops.
        """
        drop_by_key: dict[tuple[str, int], str] = {}
        if records and self.config.drop_separators:
            for record in records:
                if record.exception_reason in _SEPARATOR_REASONS:
                    drop_by_key[(record.source_file_id, record.source_page_number)] = (
                        record.exception_reason.value
                    )
        return drop_by_key

    @staticmethod
    def _duplicate_keys(
        records: Sequence[PageRecord] | None,
    ) -> dict[tuple[str, int], PageRecord]:
        """Identities of pages already delivered elsewhere (O-6 AC-O6-6).

        Keyed on ``(source_file_id, source_page_number)`` like the other lookups. A
        page qualifies when O-6 recorded a duplicate link on it — read from the
        *record*, exactly as the separator drop reads ``exception_reason``: this stage
        never re-runs detection, it only honours what the pipeline decided.

        **Unconditional, unlike the separator drop.** There is no
        ``delivery.drop_duplicates`` switch to consult, because "the destination
        repository never receives the same document twice" is the story's guarantee
        rather than a delivery preference. The tunable part is upstream — whether
        detection runs at all (``duplicates.enabled``) and how strict near matching is
        — so an operator who does not want duplicates withheld turns detection off,
        and one who does gets the guarantee without having to also discover a second
        delivery flag.

        Returns the whole record (not just the key) so the recorded exclusion can name
        the prior instance it duplicates.
        """
        keys: dict[tuple[str, int], PageRecord] = {}
        if records:
            for record in records:
                if (
                    record.exception_reason is ExceptionReason.DUPLICATE
                    or record.duplicate_of_page_id is not None
                ):
                    keys[(record.source_file_id, record.source_page_number)] = record
        return keys

    @staticmethod
    def _needs_review_keys(
        records: Sequence[PageRecord] | None,
    ) -> set[tuple[str, int]]:
        """Identities of pages still in ``needs_review`` (T3 / AC3).

        Keyed on ``(source_file_id, source_page_number)``, like the drop lookup, so
        an instance's hold status is derived from its written pages. Empty when no
        records are supplied. Independent of policy — the policy (hold vs
        include_flagged) is applied when a document is placed, not here.
        """
        keys: set[tuple[str, int]] = set()
        if records:
            for record in records:
                if record.review_status is ReviewStatus.NEEDS_REVIEW:
                    keys.add((record.source_file_id, record.source_page_number))
        return keys

    def _ordered(
        self, instances: Sequence[DocumentInstance], locators: Sequence[PageHandle]
    ) -> list[DocumentInstance]:
        """Instances in a stable write order (N-COMBINED §0.5).

        Keyed on the first page's ``(source_file_id, source_page_number)`` so a
        re-run over the same input writes documents in the same order — a
        precondition for the identical-package idempotency (AC5). Instances with no
        page indices sort last and are handled (skipped) by the writer.
        """

        def key(instance: DocumentInstance) -> tuple[str, int, str]:
            locator = self._first_locator(instance, locators)
            if locator is None:
                # No resolvable first page: sort deterministically to the end by
                # instance_id, so ordering is still stable.
                return ("￿", 2**31, instance.instance_id)
            return (locator.source_file_id, locator.source_page_number, instance.instance_id)

        return sorted(instances, key=key)

    @staticmethod
    def _first_locator(
        instance: DocumentInstance, locators: Sequence[PageHandle]
    ) -> PageHandle | None:
        for page_index in instance.page_indices:
            if 0 <= page_index < len(locators):
                return locators[page_index]
        return None

    def _split_instance(
        self,
        instance: DocumentInstance,
        locators: Sequence[PageHandle],
        drop_by_key: dict[tuple[str, int], str],
        duplicate_by_key: dict[tuple[str, int], PageRecord],
        needs_review_keys: set[tuple[str, int]],
        readers: dict[str, PdfReader | None],
        result: SplitResult,
    ) -> SplitDocument | None:
        """Copy one instance's pages into a byte-preserved PDF. None if empty."""
        writer = PdfWriter()
        pages: list[SplitPage] = []
        dropped = 0  # blank/separator pages intentionally excluded (AC2)
        duplicates = 0  # already-delivered pages withheld (O-6 AC-O6-6)
        skipped = 0  # pages lost to a fault (out-of-range / unreadable)

        for page_index in instance.page_indices:
            if not 0 <= page_index < len(locators):
                result.skipped_pages.append(
                    SkippedPage(instance.instance_id, page_index, None, "page index out of range")
                )
                skipped += 1
                logger.warning(
                    "delivery.split: page index %d out of range for instance %s; skipping",
                    page_index, instance.instance_id,
                )
                continue

            locator = locators[page_index]

            # AC2 — drop blank/separator pages per delivery.drop_separators, before
            # opening the source: a dropped page is never read, and every drop is
            # recorded so the manifest can account for it (nothing lost silently).
            reason = drop_by_key.get((locator.source_file_id, locator.source_page_number))
            if reason is not None:
                result.dropped_pages.append(
                    DroppedPage(
                        instance_id=instance.instance_id,
                        page_index=page_index,
                        source_file_id=locator.source_file_id,
                        source_page_number=locator.source_page_number,
                        reason=reason,
                    )
                )
                dropped += 1
                logger.debug(
                    "delivery.split: dropped %s page (source page %s of %s) from instance %s",
                    reason, locator.source_page_number, locator.source_file_name,
                    instance.instance_id,
                )
                continue

            # O-6 AC-O6-6 — withhold a page whose content was already delivered, so
            # the destination repository never receives the same document twice. Like
            # the separator drop this happens BEFORE the source is opened (a withheld
            # page is never read) and every exclusion is recorded, naming the prior
            # instance, so reconciliation can account for it in its own bucket.
            duplicate_record = duplicate_by_key.get(
                (locator.source_file_id, locator.source_page_number)
            )
            if duplicate_record is not None:
                result.duplicate_pages.append(
                    DuplicatePage(
                        instance_id=instance.instance_id,
                        page_index=page_index,
                        source_file_id=locator.source_file_id,
                        source_page_number=locator.source_page_number,
                        duplicate_of_page_id=duplicate_record.duplicate_of_page_id,
                        duplicate_of_wave_id=duplicate_record.duplicate_of_wave_id,
                        similarity=duplicate_record.duplicate_similarity,
                    )
                )
                duplicates += 1
                # Ids only — never the page's content or filename beyond the locator
                # the operator needs to find it.
                logger.info(
                    "delivery.split: withheld duplicate page %s of instance %s "
                    "(duplicates %s)",
                    locator.source_page_number, instance.instance_id,
                    duplicate_record.duplicate_of_page_id,
                )
                continue

            reader = self._reader_for(locator.source_file_path, readers)
            if reader is None:
                result.skipped_pages.append(
                    SkippedPage(
                        instance.instance_id,
                        page_index,
                        locator.source_page_number,
                        f"source PDF unreadable: {locator.source_file_path}",
                    )
                )
                skipped += 1
                continue

            reader_index = locator.source_page_number - 1  # 1-based -> 0-based
            if not 0 <= reader_index < len(reader.pages):
                result.skipped_pages.append(
                    SkippedPage(
                        instance.instance_id,
                        page_index,
                        locator.source_page_number,
                        "source page number out of range",
                    )
                )
                skipped += 1
                logger.warning(
                    "delivery.split: source page %s out of range in %s; skipping",
                    locator.source_page_number, locator.source_file_path,
                )
                continue

            try:
                writer.add_page(reader.pages[reader_index])  # byte-preserved copy
            except _READ_ERRORS as exc:  # a single bad page must not kill the split
                result.skipped_pages.append(
                    SkippedPage(
                        instance.instance_id,
                        page_index,
                        locator.source_page_number,
                        f"{type(exc).__name__}: {exc}",
                    )
                )
                skipped += 1
                logger.warning(
                    "delivery.split: could not copy source page %s of %s (%s); skipping",
                    locator.source_page_number, locator.source_file_path, exc,
                )
                continue

            pages.append(
                SplitPage(
                    page_index=page_index,
                    source_file_id=locator.source_file_id,
                    source_file_name=locator.source_file_name,
                    source_file_path=locator.source_file_path,
                    source_page_number=locator.source_page_number,
                )
            )

        if not pages:
            if duplicates and not skipped:
                # O-6 AC-O6-6: the whole document was already delivered, so no
                # document reaches the output tree — the guarantee, working as
                # intended, not a fault.
                logger.info(
                    "delivery.split: instance %s (%s) fully withheld as an "
                    "already-delivered duplicate; no document produced",
                    instance.instance_id, instance.document_type,
                )
            elif dropped and not skipped:
                # A pure blank/separator instance dropped in full — intentional,
                # not an error (separator pages segment into their own instances).
                logger.info(
                    "delivery.split: instance %s (%s) fully dropped as blank/separator; "
                    "no document produced", instance.instance_id, instance.document_type,
                )
            else:
                logger.warning(
                    "delivery.split: instance %s (%s) had no writable pages; no document produced",
                    instance.instance_id, instance.document_type,
                )
            return None

        # T3 / AC3: the instance is unresolved if any of its WRITTEN pages is still
        # needs_review (dropped pages are excluded — they are not in `pages`). One
        # unresolved page marks the whole document, since a document ships whole.
        needs_review = any(
            (p.source_file_id, p.source_page_number) in needs_review_keys for p in pages
        )

        pdf_bytes = self._render(writer)
        return SplitDocument(
            instance_id=instance.instance_id,
            document_type=instance.document_type,
            document_family=instance.document_family,
            pages=pages,
            pdf_bytes=pdf_bytes,
            boundary_reason=instance.boundary_reason,
            needs_review=needs_review,
        )

    @staticmethod
    def _reader_for(
        source_file_path: str, readers: dict[str, PdfReader | None]
    ) -> PdfReader | None:
        """Open (and cache) the reader for a source path; None if it cannot be read.

        A source that fails to open is cached as ``None`` so its every page is
        recorded once and we never retry a known-bad file per page.
        """
        if source_file_path in readers:
            return readers[source_file_path]
        try:
            reader = PdfReader(source_file_path, strict=False)
            # Touch the page tree so a corrupt structure fails here (and is cached
            # as unreadable) rather than deep inside the copy loop.
            _ = len(reader.pages)
        except _READ_ERRORS as exc:
            logger.warning(
                "delivery.split: could not open source PDF %s (%s); "
                "its pages will be recorded as skipped",
                source_file_path, exc,
            )
            readers[source_file_path] = None
            return None
        readers[source_file_path] = reader
        return reader

    @staticmethod
    def _render(writer: PdfWriter) -> bytes:
        """Serialize the writer to bytes with normalized metadata (§0.5).

        Replacing ``writer.metadata`` wholesale strips any producer/date pypdf would
        otherwise emit, so identical input yields byte-identical output (and thus a
        stable SHA-256 for the later package build).
        """
        writer.metadata = _NORMALIZED_METADATA
        buffer = io.BytesIO()
        writer.write(buffer)
        return buffer.getvalue()


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def split_blob(
    instances: Sequence[DocumentInstance],
    locators: Sequence[PageHandle],
    records: Sequence[PageRecord] | None = None,
    *,
    config: DeliveryConfig | None = None,
) -> SplitResult:
    """Split a run's segmentation result into one byte-preserved PDF per instance.

    ``instances`` is the C4 segmentation result (``DocumentInstance`` runs, whose
    ``page_indices`` index into the run's page order); ``locators`` are the ordered
    :class:`~backend.models.PageHandle` for that same run (index = page position),
    each carrying ``source_file_path`` + ``source_page_number`` so the exact source
    PDF and page are selected (N-COMBINED §0.3). ``records`` are that run's
    :class:`~backend.models.PageRecord` (any order — joined by source identity); when
    supplied, blank/separator pages are dropped per ``delivery.drop_separators`` and
    recorded in :attr:`SplitResult.dropped_pages` (T2 / AC2), and an instance still
    holding a ``needs_review`` page is held out of the package (or shipped flagged)
    per ``delivery.needs_review_policy`` (T3 / AC3). ``config`` selects delivery
    policy (defaults to the shipped settings).

    Returns a :class:`SplitResult` whose ``documents`` hold the finished,
    byte-preserved PDF bytes (metadata normalized for determinism, §0.5) in a stable
    order, with unresolved instances in ``held_documents``; pages that could not be
    copied are recorded in ``skipped_pages`` rather than dropped silently. Physical
    splitting (T1), separator/blank drop (T2), and needs_review hold-back (T3) are
    implemented here — naming (T4), packaging/manifest (T5), and reconciliation (T6)
    are later tasks that consume this result.
    """
    return BlobSplitter(config).split(instances, locators, records)
