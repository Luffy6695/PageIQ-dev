"""C1 — Ingest tests.

Covers the acceptance criteria from docs/context/05_COMPONENTS.md (C1):
  - page order preserved exactly;
  - source_file_id stable across reruns (content-addressed SHA-256);
  - corrupt PDFs reported in an error manifest, never silently skipped;
  - streaming / bounded memory (handles are produced lazily, not as a list).

Fixtures are built with pypdf's PdfWriter (a project dependency) so the unit
suite needs no checked-in binaries. (The shipped smoke-test blobs live in
test.docs/; see its README.)
"""
from __future__ import annotations

import hashlib
from collections.abc import Iterator
from pathlib import Path

import pytest
from pypdf import PdfWriter

from backend.ingest import (
    CorruptPDFError,
    ErrorManifest,
    FolderScanner,
    IngestError,
    PDFPageStreamer,
    compute_source_file_id,
    iter_blob_dir,
    iter_pages,
)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _make_pdf(path: Path, n_pages: int) -> Path:
    """Write a valid ``n_pages``-page PDF to ``path`` and return it."""
    writer = PdfWriter()
    for _ in range(n_pages):
        writer.add_blank_page(width=72, height=72)
    with open(path, "wb") as fh:
        writer.write(fh)
    return path


def _make_corrupt_pdf(path: Path) -> Path:
    """Write bytes that look like a PDF but cannot be parsed."""
    path.write_bytes(b"%PDF-1.7\nthis is not a real pdf body\n")
    return path


# --------------------------------------------------------------------------- #
# 1) A normal multi-page PDF
# --------------------------------------------------------------------------- #
def test_iter_pages_preserves_order_and_count(tmp_path: Path):
    pdf = _make_pdf(tmp_path / "multipage.pdf", n_pages=5)

    handles = list(iter_pages(pdf))

    assert [h.source_page_number for h in handles] == [1, 2, 3, 4, 5]
    assert all(h.source_file_name == "multipage.pdf" for h in handles)
    # Every page of one PDF shares the one source_file_id.
    assert len({h.source_file_id for h in handles}) == 1


def test_page_count_is_exact_for_a_large_multipage_pdf(tmp_path: Path):
    # C1 must handle multi-hundred-page PDFs (05_COMPONENTS.md). Assert the
    # count is exact — no pages dropped, no off-by-one — and that page numbers
    # form the contiguous 1..N sequence the segmenter (C4) relies on.
    n_pages = 250
    pdf = _make_pdf(tmp_path / "long.pdf", n_pages=n_pages)

    handles = list(iter_pages(pdf))

    assert len(handles) == n_pages
    assert PDFPageStreamer(pdf).page_count() == n_pages
    assert [h.source_page_number for h in handles] == list(range(1, n_pages + 1))


def test_page_handle_carries_source_file_path(tmp_path: Path):
    # C1 must populate the source locator so C2 (extract) can reopen the page.
    pdf = _make_pdf(tmp_path / "located.pdf", n_pages=2)
    handles = list(iter_pages(pdf))
    assert handles, "expected page handles"
    for h in handles:
        assert h.source_file_path == str(pdf)
        assert Path(h.source_file_path).is_file()


def test_source_file_id_is_sha256_of_file_bytes(tmp_path: Path):
    pdf = _make_pdf(tmp_path / "doc.pdf", n_pages=2)
    expected = hashlib.sha256(pdf.read_bytes()).hexdigest()

    handle = next(iter_pages(pdf))

    assert handle.source_file_id == expected
    assert compute_source_file_id(pdf) == expected


def test_source_file_id_stable_across_reruns(tmp_path: Path):
    pdf = _make_pdf(tmp_path / "doc.pdf", n_pages=3)

    first = [h.source_file_id for h in iter_pages(pdf)]
    second = [h.source_file_id for h in iter_pages(pdf)]

    assert first == second
    assert len(set(first)) == 1


def test_identical_bytes_get_same_id_regardless_of_name(tmp_path: Path):
    a = _make_pdf(tmp_path / "a.pdf", n_pages=2)
    b = tmp_path / "renamed.pdf"
    b.write_bytes(a.read_bytes())  # same bytes, different name

    assert compute_source_file_id(a) == compute_source_file_id(b)


# --------------------------------------------------------------------------- #
# 2) A folder containing multiple PDFs
# --------------------------------------------------------------------------- #
def test_iter_blob_dir_visits_all_pdfs_in_deterministic_order(tmp_path: Path):
    _make_pdf(tmp_path / "b.pdf", n_pages=1)
    _make_pdf(tmp_path / "a.pdf", n_pages=2)
    _make_pdf(tmp_path / "c.pdf", n_pages=3)

    handles = list(iter_blob_dir(tmp_path))

    # Grouped by file in sorted (a, b, c) order; page numbers reset per file.
    assert [(h.source_file_name, h.source_page_number) for h in handles] == [
        ("a.pdf", 1),
        ("a.pdf", 2),
        ("b.pdf", 1),
        ("c.pdf", 1),
        ("c.pdf", 2),
        ("c.pdf", 3),
    ]

    # Reruns produce the exact same sequence.
    rerun = [
        (h.source_file_id, h.source_file_name, h.source_page_number)
        for h in iter_blob_dir(tmp_path)
    ]
    again = [
        (h.source_file_id, h.source_file_name, h.source_page_number)
        for h in iter_blob_dir(tmp_path)
    ]
    assert rerun == again


def test_folder_scanner_is_deterministic_and_filters_non_pdfs(tmp_path: Path):
    _make_pdf(tmp_path / "z.pdf", n_pages=1)
    _make_pdf(tmp_path / "a.pdf", n_pages=1)
    (tmp_path / "notes.txt").write_text("ignore me", encoding="utf-8")
    nested = tmp_path / "sub"
    nested.mkdir()
    _make_pdf(nested / "m.pdf", n_pages=1)

    names = [p.relative_to(tmp_path).as_posix() for p in FolderScanner(tmp_path)]

    assert names == ["a.pdf", "sub/m.pdf", "z.pdf"]


def test_folder_scanner_non_recursive_skips_subdirs(tmp_path: Path):
    _make_pdf(tmp_path / "top.pdf", n_pages=1)
    nested = tmp_path / "sub"
    nested.mkdir()
    _make_pdf(nested / "deep.pdf", n_pages=1)

    names = [
        p.name for p in FolderScanner(tmp_path, recursive=False).pdf_files()
    ]

    assert names == ["top.pdf"]


# --------------------------------------------------------------------------- #
# 3) Corrupt PDF -> error manifest entry (never silently skipped)
# --------------------------------------------------------------------------- #
def test_corrupt_pdf_recorded_in_manifest_and_batch_continues(tmp_path: Path):
    _make_pdf(tmp_path / "good.pdf", n_pages=2)
    _make_corrupt_pdf(tmp_path / "broken.pdf")

    errors = ErrorManifest()
    handles = list(iter_blob_dir(tmp_path, errors=errors))

    # The good PDF's pages still come through.
    assert [(h.source_file_name, h.source_page_number) for h in handles] == [
        ("good.pdf", 1),
        ("good.pdf", 2),
    ]

    # The bad PDF is reported, not skipped: path, error type, and message.
    assert len(errors) == 1
    entry = errors.errors[0]
    assert isinstance(entry, IngestError)
    assert entry.path.endswith("broken.pdf")
    assert entry.error_type  # e.g. "PdfStreamError"
    assert entry.message


def test_empty_file_is_reported(tmp_path: Path):
    _make_pdf(tmp_path / "good.pdf", n_pages=1)
    (tmp_path / "empty.pdf").write_bytes(b"")  # 0-byte file

    errors = ErrorManifest()
    handles = list(iter_blob_dir(tmp_path, errors=errors))

    assert [h.source_file_name for h in handles] == ["good.pdf"]
    assert len(errors) == 1
    assert errors.errors[0].path.endswith("empty.pdf")


def test_iter_blob_dir_without_manifest_raises_on_corrupt(tmp_path: Path):
    _make_corrupt_pdf(tmp_path / "broken.pdf")

    with pytest.raises(CorruptPDFError):
        list(iter_blob_dir(tmp_path))  # no manifest -> fail loud, not silent


def test_iter_pages_raises_corrupt_for_unreadable_single_file(tmp_path: Path):
    bad = _make_corrupt_pdf(tmp_path / "broken.pdf")

    with pytest.raises(CorruptPDFError) as exc_info:
        list(iter_pages(bad))

    assert exc_info.value.path == bad
    assert exc_info.value.original is not None


def test_manifest_serialises_to_json(tmp_path: Path):
    _make_corrupt_pdf(tmp_path / "broken.pdf")
    errors = ErrorManifest()
    list(iter_blob_dir(tmp_path, errors=errors))

    out = tmp_path / "errors.json"
    errors.write_json(out)

    import json

    payload = json.loads(out.read_text(encoding="utf-8"))
    assert len(payload) == 1
    assert {"path", "error_type", "message"} == set(payload[0])


# --------------------------------------------------------------------------- #
# Streaming / bounded memory
# --------------------------------------------------------------------------- #
def test_iter_pages_streams_lazily(tmp_path: Path):
    pdf = _make_pdf(tmp_path / "doc.pdf", n_pages=4)

    stream = iter_pages(pdf)

    # An iterator, not a materialised list — pages are produced on demand.
    assert isinstance(stream, Iterator)
    assert not isinstance(stream, list)
    first = next(stream)
    assert first.source_page_number == 1


def test_pdf_page_streamer_accepts_precomputed_id(tmp_path: Path):
    pdf = _make_pdf(tmp_path / "doc.pdf", n_pages=2)
    streamer = PDFPageStreamer(pdf, source_file_id="fixed-id")

    handles = list(streamer.pages())

    assert [h.source_file_id for h in handles] == ["fixed-id", "fixed-id"]
    assert streamer.page_count() == 2
