"""C1 — Ingest.

Read PDF blob(s) from an on-prem path; split into pages; assign stable source
references. See docs/context/05_COMPONENTS.md (C1) and the page-record contract
in docs/context/04_DATA_MODEL.md (§4.1).

Acceptance criteria met here:
  - Handle multi-hundred-page PDFs and batches without loading everything into
    memory at once. Source ids are hashed in chunks and pages are *streamed*:
    C1 only ever emits a lightweight ``PageHandle`` (id + name + page number),
    never decoded page content, so memory stays bounded regardless of PDF size.
  - Preserve page order exactly; ``source_file_id`` is stable across reruns
    because it is the SHA-256 of the file's bytes (content-addressed): the same
    bytes always produce the same id, independent of filename, path, or mtime.
  - Corrupt/unreadable PDFs are reported, never silently skipped — single-file
    reads raise ``CorruptPDFError``; batch reads collect an ``ErrorManifest``
    entry (path, error type, message) and continue with the remaining files.

Public surface:
  - ``FolderScanner``        — deterministic walk of a directory's PDFs.
  - ``PDFPageStreamer``      — per-PDF page streamer (id + ordered handles).
  - ``compute_source_file_id`` — chunked SHA-256 over the file bytes.
  - ``iter_pages`` / ``iter_blob_dir`` — the entry points other stages call.
  - ``ErrorManifest`` / ``IngestError`` / ``CorruptPDFError`` — error reporting.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PyPdfError

from backend.models import PageHandle

# Recognised PDF extension (case-insensitive on disk).
_PDF_SUFFIX = ".pdf"

# Read the file in bounded chunks when hashing so a multi-hundred-MB blob never
# lands in memory whole (acceptance: bounded memory for large PDFs).
_HASH_CHUNK_SIZE = 1024 * 1024  # 1 MiB

# Failures that mean "this source PDF is corrupt / unreadable" rather than a bug
# in our code. pypdf raises PyPdfError subclasses (PdfReadError, PdfStreamError,
# EmptyFileError, ...); OSError covers unreadable files; ValueError covers the
# odd malformed-structure parse error. These are reported, never swallowed.
_READ_ERRORS = (PyPdfError, OSError, ValueError)


# --------------------------------------------------------------------------- #
# Error reporting
# --------------------------------------------------------------------------- #
class CorruptPDFError(Exception):
    """A single PDF could not be read. Raised by the single-file entry point.

    Batch ingestion does not raise this — it records an ``IngestError`` and
    continues — but single-file callers get a loud failure with the original
    exception preserved on ``__cause__`` and ``.original``.
    """

    def __init__(self, path: Path | str, original: BaseException) -> None:
        self.path = Path(path)
        self.original = original
        super().__init__(
            f"Could not read PDF {self.path}: "
            f"{type(original).__name__}: {original}"
        )


@dataclass(frozen=True)
class IngestError:
    """One entry in the error manifest for a PDF that could not be ingested."""

    path: str
    error_type: str
    message: str


class ErrorManifest:
    """Collects corrupt/unreadable PDFs encountered during a batch ingest.

    Corrupt files are *reported here, not silently skipped* (C1 acceptance).
    The manifest is append-only during a run and serialises to JSON for audit.
    """

    def __init__(self) -> None:
        self.errors: list[IngestError] = []

    def record(self, path: Path | str, exc: BaseException) -> IngestError:
        """Record a failure for ``path`` and return the created entry."""
        entry = IngestError(
            path=str(path),
            error_type=type(exc).__name__,
            message=str(exc),
        )
        self.errors.append(entry)
        return entry

    def to_list(self) -> list[dict]:
        """Plain dicts, suitable for JSON / a report table."""
        return [asdict(e) for e in self.errors]

    def write_json(self, path: Path | str) -> None:
        """Persist the manifest as pretty JSON (one array of error objects)."""
        Path(path).write_text(
            json.dumps(self.to_list(), indent=2), encoding="utf-8"
        )

    def __iter__(self) -> Iterator[IngestError]:
        return iter(self.errors)

    def __len__(self) -> int:
        return len(self.errors)

    def __bool__(self) -> bool:
        return bool(self.errors)


# --------------------------------------------------------------------------- #
# Stable, content-addressed source ids
# --------------------------------------------------------------------------- #
def compute_source_file_id(
    path: Path | str, *, chunk_size: int = _HASH_CHUNK_SIZE
) -> str:
    """Return a stable ``source_file_id`` for ``path``: SHA-256 of its bytes.

    The hash is computed over the raw file bytes read in ``chunk_size`` chunks,
    so the whole file is never held in memory. Being content-addressed, the id
    is identical across reruns and identical for two copies of the same bytes —
    exactly what re-ingest idempotency and dedup need (C1 acceptance).
    """
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


# --------------------------------------------------------------------------- #
# Folder walk (deterministic order)
# --------------------------------------------------------------------------- #
class FolderScanner:
    """Walk an input directory and yield its PDF files in a stable order.

    Order is deterministic across platforms and reruns: files are sorted by
    their POSIX-style path relative to the root, so the batch is processed the
    same way every time (which keeps downstream ids and audit logs stable).
    """

    def __init__(self, root: Path | str, *, recursive: bool = True) -> None:
        self.root = Path(root)
        self.recursive = recursive

    def pdf_files(self) -> Iterator[Path]:
        """Yield each ``*.pdf`` file under ``root`` in deterministic order."""
        if not self.root.exists():
            raise FileNotFoundError(f"Input directory not found: {self.root}")
        if not self.root.is_dir():
            raise NotADirectoryError(f"Not a directory: {self.root}")

        glob = self.root.rglob("*") if self.recursive else self.root.glob("*")
        candidates = [
            p
            for p in glob
            if p.is_file() and p.suffix.lower() == _PDF_SUFFIX
        ]
        # Sort by the relative POSIX path: stable regardless of OS walk order.
        for path in sorted(
            candidates, key=lambda p: p.relative_to(self.root).as_posix()
        ):
            yield path

    def __iter__(self) -> Iterator[Path]:
        return self.pdf_files()


# --------------------------------------------------------------------------- #
# Per-PDF page streaming
# --------------------------------------------------------------------------- #
class PDFPageStreamer:
    """Open one PDF and stream its pages in order as ``PageHandle`` objects.

    C1 never needs page *content* — only how many pages there are and their
    order — so this resolves the page count once (the parse that surfaces
    corruption) and then emits handles lazily by index. The file handle is
    closed before any handle is yielded, so nothing stays open while the rest of
    the pipeline consumes the stream (and on Windows the file can be moved/
    deleted while iterating).
    """

    def __init__(
        self, path: Path | str, *, source_file_id: str | None = None
    ) -> None:
        self.path = Path(path)
        self._source_file_id = source_file_id

    @property
    def source_file_id(self) -> str:
        """Stable id for this PDF (computed once, then cached)."""
        if self._source_file_id is None:
            self._source_file_id = compute_source_file_id(self.path)
        return self._source_file_id

    def page_count(self) -> int:
        """Number of pages in the PDF. May raise on a corrupt/unreadable file."""
        # Read within the ``with`` block so the file is closed as soon as the
        # page tree has been parsed; we deliberately do not hold the reader.
        with open(self.path, "rb") as fh:
            reader = PdfReader(fh, strict=False)
            return len(reader.pages)

    def pages(self) -> Iterator[PageHandle]:
        """Return an iterator of ordered ``PageHandle`` for this PDF.

        Note this method is *not itself a generator*: the id hash and page-count
        parse (the steps that can fail on a corrupt file) run eagerly when it is
        called, so callers can wrap the call in try/except. The returned
        iterator only walks a known integer range and cannot fail.
        """
        source_file_id = self.source_file_id
        n_pages = self.page_count()
        source_file_name = self.path.name
        source_file_path = str(self.path)  # locator so C2 can reopen this page
        return (
            PageHandle(
                source_file_id=source_file_id,
                source_file_name=source_file_name,
                source_page_number=i + 1,  # 1-based per 04_DATA_MODEL.md §4.1
                source_file_path=source_file_path,
            )
            for i in range(n_pages)
        )


# --------------------------------------------------------------------------- #
# Entry points (consumed by the orchestrator, C10)
# --------------------------------------------------------------------------- #
def iter_pages(path: Path) -> Iterator[PageHandle]:
    """Yield one PageHandle per page of a single PDF, in order.

    ``source_file_id`` is the SHA-256 of the file bytes, so re-ingesting the
    same blob produces the same ids. An unreadable PDF is reported by raising
    ``CorruptPDFError`` (single-file callers want a loud failure).
    """
    try:
        return PDFPageStreamer(path).pages()
    except _READ_ERRORS as exc:
        raise CorruptPDFError(path, exc) from exc


def iter_blob_dir(
    directory: Path, *, errors: ErrorManifest | None = None
) -> Iterator[PageHandle]:
    """Yield PageHandles for every PDF under ``directory``, blob by blob.

    Files are visited in ``FolderScanner`` order and each PDF's pages are
    streamed in order, so the overall sequence is deterministic across reruns.

    Corrupt/unreadable PDFs are never silently skipped:
      - pass an ``ErrorManifest`` and each bad file is recorded (path, error
        type, message) and the batch continues with the remaining files;
      - omit it and the first bad file raises ``CorruptPDFError`` (fail loud).
    """
    for pdf_path in FolderScanner(directory).pdf_files():
        try:
            page_stream = PDFPageStreamer(pdf_path).pages()
        except _READ_ERRORS as exc:
            if errors is None:
                raise CorruptPDFError(pdf_path, exc) from exc
            errors.record(pdf_path, exc)
            continue
        yield from page_stream
