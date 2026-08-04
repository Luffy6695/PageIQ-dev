"""F-4 — Blob splitting: one input PDF -> one output PDF per document instance.

The pipeline already *identifies* where one document ends and the next begins:
C4 (:mod:`backend.segment`) groups consecutive pages into
:class:`~backend.segment.DocumentInstance` runs (no separator pages needed — the
boundary is inferred from type change + page-number continuity + the vision
boundary detector). This module turns that grouping into physical files: for each
instance it writes a standalone PDF containing exactly that instance's original
pages, **byte-for-byte unmodified** (pages are copied via ``pypdf``'s
``PdfWriter.add_page``; nothing is re-rendered, re-encoded, or reflowed).

Design (matches the repo's conventions):

* **Reuses the existing stages.** :func:`split_blob` runs C1..C4 (ingest -> extract
  -> classify -> segment) over a single blob via the orchestrator's classifier and
  segmenter, so splitting honours ``CLASSIFIER_IMPL`` (baseline / vision / ml) and
  every config knob with no duplicated logic.
* **Streaming + fault tolerant.** Pages are streamed one handle at a time (bounded
  memory on 1000+ page blobs). A corrupt/encrypted/unreadable source raises a clear
  :class:`~backend.ingest.CorruptPDFError`; a single page that cannot be copied is
  recorded and skipped, never crashing the whole split.
* **Deterministic, collision-safe names.** Output files are named from the
  instance's ``document_type`` (sanitised to a filesystem-safe slug), de-duplicated
  with a numeric suffix, so a re-run on the same blob produces the same file set.

Output preserves original pages without modification, per the F-4 acceptance.
"""
from __future__ import annotations

import logging
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from pypdf import PdfReader, PdfWriter
from pypdf.errors import PyPdfError

from backend.config import Settings, Taxonomy, load_settings, load_taxonomy
from backend.ingest import iter_pages
from backend.models import ExtractedPage
from backend.segment import DocumentInstance, SegmentationResult, Segmenter

logger = logging.getLogger(__name__)

# Errors that mean "this source PDF page could not be read/copied" (mirrors
# backend.ingest._READ_ERRORS) — recorded per page, never fatal to the batch.
_READ_ERRORS = (PyPdfError, OSError, ValueError, KeyError, IndexError)

# Fallback slug when a document_type sanitises to nothing (e.g. only punctuation).
_UNNAMED_SLUG = "document"

# Max length of the type-derived part of an output filename (keeps paths sane on
# every OS; the numeric suffix + ".pdf" are added on top).
_MAX_SLUG_LEN = 80


# --------------------------------------------------------------------------- #
# Result shapes
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class SplitDocument:
    """One written output document (one segmented instance -> one PDF file)."""

    instance_id: str
    document_type: str
    document_family: str
    path: Path
    page_count: int
    # 1-based page numbers (in the SOURCE blob) that went into this file, in order.
    source_page_numbers: list[int] = field(default_factory=list)
    boundary_reason: str | None = None


@dataclass
class SplitResult:
    """The outcome of splitting one blob: the files written + any skipped pages."""

    source_path: Path
    output_dir: Path
    documents: list[SplitDocument] = field(default_factory=list)
    # Pages that could not be copied (source page number -> reason). The split
    # still completes; these are reported so nothing is silently lost.
    skipped_pages: dict[int, str] = field(default_factory=dict)

    @property
    def document_count(self) -> int:
        return len(self.documents)

    @property
    def pages_written(self) -> int:
        return sum(d.page_count for d in self.documents)

    def summary(self) -> str:
        """One-line human summary for CLI/API output."""
        skipped = f", {len(self.skipped_pages)} page(s) skipped" if self.skipped_pages else ""
        return (
            f"{self.source_path.name}: {self.document_count} document(s), "
            f"{self.pages_written} page(s) written to {self.output_dir}{skipped}."
        )


# --------------------------------------------------------------------------- #
# Filename derivation (pure, deterministic)
# --------------------------------------------------------------------------- #
def _slugify(document_type: str) -> str:
    """Turn a document_type into a filesystem-safe, human-readable filename stem.

    Keeps letters/digits, collapses every other run of characters to a single
    underscore, trims leading/trailing underscores, and caps the length. Empty or
    punctuation-only types fall back to ``document`` so a name is always produced.
    Deterministic: the same type always yields the same slug.
    """
    slug = re.sub(r"[^0-9A-Za-z]+", "_", (document_type or "").strip()).strip("_")
    if not slug:
        return _UNNAMED_SLUG
    return slug[:_MAX_SLUG_LEN].strip("_") or _UNNAMED_SLUG


def _assign_filenames(instances: Iterable[DocumentInstance]) -> list[str]:
    """Deterministic, collision-free ``<slug>.pdf`` / ``<slug>_2.pdf`` names.

    Two instances of the same type get ``Physician_Statement.pdf`` and
    ``Physician_Statement_2.pdf`` (in instance order), so no file overwrites
    another and re-runs are reproducible.
    """
    seen: dict[str, int] = {}
    names: list[str] = []
    for inst in instances:
        slug = _slugify(inst.document_type)
        count = seen.get(slug, 0) + 1
        seen[slug] = count
        names.append(f"{slug}.pdf" if count == 1 else f"{slug}_{count}.pdf")
    return names


# --------------------------------------------------------------------------- #
# Core writer — copy original pages, unmodified, into per-instance PDFs
# --------------------------------------------------------------------------- #
class PdfSplitter:
    """Writes one output PDF per document instance from a source blob.

    ``page_handles`` are the ordered :class:`~backend.models.PageHandle` for the
    blob (index = position in the source stream), and ``segmentation`` is the C4
    result over those same pages (its ``instances[*].page_indices`` reference the
    same positions). The splitter opens the source once, then writes each instance
    by copying its pages unmodified.
    """

    def __init__(self, *, chunk_readers: bool = True) -> None:
        # chunk_readers is reserved for a future per-source-file reader cache when
        # a blob spans multiple source PDFs; a single-blob split opens one reader.
        self._chunk_readers = chunk_readers

    def write(
        self,
        source_path: Path,
        page_handles: list,
        segmentation: SegmentationResult,
        output_dir: Path,
    ) -> SplitResult:
        """Write every instance in ``segmentation`` to ``output_dir`` and report."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        result = SplitResult(source_path=Path(source_path), output_dir=output_dir)

        # One reader for the whole blob; pypdf reads pages lazily so this does not
        # decode all pages up front. Opened once, reused for every instance.
        reader = PdfReader(str(source_path), strict=False)
        n_pages = len(reader.pages)

        filenames = _assign_filenames(segmentation.instances)
        for inst, filename in zip(segmentation.instances, filenames):
            doc = self._write_instance(
                reader, n_pages, inst, page_handles, output_dir / filename, result
            )
            if doc is not None:
                result.documents.append(doc)
        return result

    def _write_instance(
        self,
        reader: PdfReader,
        n_pages: int,
        instance: DocumentInstance,
        page_handles: list,
        out_path: Path,
        result: SplitResult,
    ) -> SplitDocument | None:
        """Copy one instance's pages into ``out_path`` unmodified. None if empty."""
        writer = PdfWriter()
        written_page_numbers: list[int] = []

        for page_index in instance.page_indices:
            # Map the stream position to the SOURCE page number via its handle,
            # falling back to the stream index when a handle is unavailable.
            source_page_number = self._source_page_number(page_handles, page_index)
            reader_index = source_page_number - 1
            if not 0 <= reader_index < n_pages:
                result.skipped_pages[source_page_number] = "page index out of range"
                logger.warning(
                    "split: page %d out of range for %s (%d pages); skipping",
                    source_page_number, result.source_path.name, n_pages,
                )
                continue
            try:
                writer.add_page(reader.pages[reader_index])  # unmodified copy
                written_page_numbers.append(source_page_number)
            except _READ_ERRORS as exc:  # a single bad page must not kill the split
                result.skipped_pages[source_page_number] = f"{type(exc).__name__}: {exc}"
                logger.warning(
                    "split: could not copy page %d of %s (%s); skipping",
                    source_page_number, result.source_path.name, exc,
                )

        if not written_page_numbers:
            logger.warning(
                "split: instance %s (%s) had no writable pages; no file created",
                instance.instance_id, instance.document_type,
            )
            return None

        with open(out_path, "wb") as fh:
            writer.write(fh)

        return SplitDocument(
            instance_id=instance.instance_id,
            document_type=instance.document_type,
            document_family=instance.document_family,
            path=out_path,
            page_count=len(written_page_numbers),
            source_page_numbers=written_page_numbers,
            boundary_reason=instance.boundary_reason,
        )

    @staticmethod
    def _source_page_number(page_handles: list, page_index: int) -> int:
        """Source (1-based) page number for a stream position, robust to gaps."""
        if 0 <= page_index < len(page_handles):
            handle = page_handles[page_index]
            num = getattr(handle, "source_page_number", None)
            if isinstance(num, int) and num >= 1:
                return num
        return page_index + 1  # fallback: stream order is the page order


# --------------------------------------------------------------------------- #
# End-to-end entry point — one blob -> per-document PDFs
# --------------------------------------------------------------------------- #
def split_blob(
    source_path: Path | str,
    output_dir: Path | str,
    *,
    settings: Settings | None = None,
    taxonomy: Taxonomy | None = None,
    classifier=None,
) -> SplitResult:
    """Split a single PDF blob into one output PDF per detected document.

    Runs the real C1..C4 stages over the blob — ingest (stream page handles),
    extract (text + layout + optional OCR), classify (the configured
    ``CLASSIFIER_IMPL``: baseline / vision / ml), segment (group into instances) —
    then writes each instance to ``output_dir`` with its original pages unmodified.

    ``classifier`` is injectable (DI) for tests / alternate models; when omitted it
    is built from the taxonomy via the factory, honouring ``CLASSIFIER_IMPL`` and
    ``settings.vision``. Raises :class:`~backend.ingest.CorruptPDFError` if the blob
    cannot be opened at all; individual unreadable pages are recorded in
    :attr:`SplitResult.skipped_pages` and skipped.
    """
    from backend.classify import build_classifier, make_ocr_selector  # local: avoid cycle
    from backend.extract import extract_page
    from backend.ocr import build_handwriting_engine, build_ocr_engine

    source_path = Path(source_path)
    if not source_path.is_file():
        raise FileNotFoundError(f"Source PDF not found: {source_path}")

    settings = settings or load_settings()
    taxonomy = taxonomy or load_taxonomy()
    if classifier is None:
        classify_cfg = settings.classify
        classifier = build_classifier(
            taxonomy,
            confidence_floor=classify_cfg.min_confidence,
            weights=(
                classify_cfg.keyword_weight,
                classify_cfg.form_code_weight,
                classify_cfg.layout_weight,
            ),
            max_alternatives=classify_cfg.max_alternatives,
            vision_config=settings.vision,
            ml_config=settings.ml,
            settings_impl=classify_cfg.impl,
            fuzzy_keywords=classify_cfg.fuzzy_keywords,
            fuzzy_threshold=classify_cfg.fuzzy_threshold,
        )

    # C1: stream page handles (raises CorruptPDFError on an unreadable blob).
    handles = list(iter_pages(source_path))

    # F-6/F-7: build the OCR engines + classifier-backed selector ONCE so handwritten
    # pages get the same multi-PSM/HTR boost here as in the batch orchestrator (before
    # this, split ran single-pass OCR and silently under-read handwritten pages).
    base_engine = build_ocr_engine(settings.extract)
    hw_engine = build_handwriting_engine(settings.extract)
    ocr_select = make_ocr_selector(classifier)

    # C2 + C3: extract then classify each page, in source order.
    pages: list[tuple[ExtractedPage, object]] = []
    for handle in handles:
        extracted = extract_page(
            handle,
            settings.extract,
            ocr_select=ocr_select,
            ocr_engine=base_engine,
            handwriting_engine=hw_engine,
        )
        pages.append((extracted, classifier.classify(extracted)))

    # C4: segment into document instances.
    segmentation = Segmenter(settings.segment).run(pages)
    logger.info(
        "split: %s -> %d document instance(s) from %d page(s)",
        source_path.name, len(segmentation.instances), len(handles),
    )

    return PdfSplitter().write(source_path, handles, segmentation, Path(output_dir))
