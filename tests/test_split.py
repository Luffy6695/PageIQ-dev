"""Tests for F-4 blob splitting: one PDF blob -> one PDF per detected document.

Unit tests for the pure helpers (slug + filename assignment) and the PdfSplitter,
integration tests for the end-to-end split_blob (real C1..C4), and coverage of the
fault-tolerance paths (corrupt blob, out-of-range page). CLI + API split are tested
in test_cli.py-style and via TestClient below.
"""
from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import pytest
from pypdf import PdfReader, PdfWriter

from backend.ingest import CorruptPDFError, iter_pages
from backend.segment import DocumentInstance, SegmentationResult
from backend.split import (
    PdfSplitter,
    SplitResult,
    _assign_filenames,
    _slugify,
    split_blob,
)
from tests.test_extract_documents import _valid_text_pdf


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _make_blob(tmp_path: Path, page_texts: list[str], name: str = "blob.pdf") -> Path:
    """Assemble a single multi-page PDF blob, one page per text string."""
    writer = PdfWriter()
    for i, text in enumerate(page_texts):
        part = _valid_text_pdf(tmp_path / f"_part_{i}.pdf", text)
        for page in PdfReader(str(part)).pages:
            writer.add_page(page)
    blob = tmp_path / name
    with open(blob, "wb") as fh:
        writer.write(fh)
    return blob


# --------------------------------------------------------------------------- #
# Pure helpers
# --------------------------------------------------------------------------- #
def test_slugify_basic():
    assert _slugify("Physician Statement") == "Physician_Statement"


def test_slugify_strips_punctuation_and_collapses():
    assert _slugify("PF Form / Retirement!!") == "PF_Form_Retirement"


def test_slugify_empty_and_punctuation_only_fall_back():
    assert _slugify("") == "document"
    assert _slugify("   ") == "document"
    assert _slugify("///") == "document"


def test_slugify_caps_length():
    assert len(_slugify("A" * 500)) <= 80


def test_assign_filenames_dedupes_same_type():
    instances = [
        DocumentInstance("i1", "Physician Statement", "Medical", [0]),
        DocumentInstance("i2", "Physician Statement", "Medical", [1]),
        DocumentInstance("i3", "W-4P", "Pension", [2]),
    ]
    names = _assign_filenames(instances)
    assert names == ["Physician_Statement.pdf", "Physician_Statement_2.pdf", "W_4P.pdf"]


def test_assign_filenames_is_deterministic():
    instances = [DocumentInstance(f"i{i}", "PF Form", "Pension", [i]) for i in range(3)]
    assert _assign_filenames(instances) == _assign_filenames(instances)


# --------------------------------------------------------------------------- #
# PdfSplitter (direct, with a hand-built segmentation)
# --------------------------------------------------------------------------- #
def _segmentation_two_docs() -> SegmentationResult:
    """A segmentation grouping pages [0,1] and [2] into two instances."""
    return SegmentationResult(
        pages=[],  # not read by the writer
        instances=[
            DocumentInstance("inst-a", "Disability Application", "Pension", [0, 1], "first_page"),
            DocumentInstance("inst-b", "Physician Statement", "Medical", [2], "type_change"),
        ],
    )


def test_splitter_writes_one_pdf_per_instance_preserving_pages(tmp_path):
    blob = _make_blob(tmp_path, ["doc a p1", "doc a p2", "doc b p1"])
    handles = list(iter_pages(blob))
    out_dir = tmp_path / "out"

    result = PdfSplitter().write(blob, handles, _segmentation_two_docs(), out_dir)

    assert result.document_count == 2
    assert result.pages_written == 3
    assert not result.skipped_pages
    a = out_dir / "Disability_Application.pdf"
    b = out_dir / "Physician_Statement.pdf"
    assert a.is_file() and b.is_file()
    assert len(PdfReader(str(a)).pages) == 2  # pages 1-2
    assert len(PdfReader(str(b)).pages) == 1  # page 3


def test_splitter_records_source_page_numbers(tmp_path):
    blob = _make_blob(tmp_path, ["a", "b", "c"])
    handles = list(iter_pages(blob))
    result = PdfSplitter().write(blob, handles, _segmentation_two_docs(), tmp_path / "out")
    assert result.documents[0].source_page_numbers == [1, 2]
    assert result.documents[1].source_page_numbers == [3]


def test_splitter_skips_out_of_range_page_without_crashing(tmp_path):
    blob = _make_blob(tmp_path, ["only one page"])
    handles = list(iter_pages(blob))
    seg = SegmentationResult(
        pages=[],
        instances=[DocumentInstance("i", "Unknown", "Exception Classes", [0, 5], "first_page")],
    )
    result = PdfSplitter().write(blob, handles, seg, tmp_path / "out")
    # Page 0 written; page index 5 (source page 6) is out of range -> skipped.
    assert result.pages_written == 1
    assert 6 in result.skipped_pages


def test_splitter_creates_no_file_for_all_unwritable_instance(tmp_path):
    blob = _make_blob(tmp_path, ["one page"])
    handles = list(iter_pages(blob))
    seg = SegmentationResult(
        pages=[],
        instances=[DocumentInstance("i", "Ghost", "X", [99], "first_page")],
    )
    result = PdfSplitter().write(blob, handles, seg, tmp_path / "out")
    assert result.document_count == 0
    assert not list((tmp_path / "out").glob("*.pdf"))


# --------------------------------------------------------------------------- #
# End-to-end split_blob (real ingest -> extract -> classify -> segment -> write)
# --------------------------------------------------------------------------- #
def test_split_blob_end_to_end_groups_by_continuity(tmp_path):
    # Pages 1-2 = one Disability Application (with page-of-N continuity), page 3 =
    # a Physician Statement. The real segmenter should produce two documents.
    blob = _make_blob(
        tmp_path,
        [
            "Application for Disability Retirement Page 1 of 2",
            "Application for Disability Retirement Page 2 of 2",
            "Physician Statement medical evidence report",
        ],
    )
    result = split_blob(blob, tmp_path / "out")
    assert isinstance(result, SplitResult)
    assert result.document_count == 2
    assert result.pages_written == 3
    # Original page bytes are preserved: total output pages == source pages.
    total_out = sum(len(PdfReader(str(d.path)).pages) for d in result.documents)
    assert total_out == len(PdfReader(str(blob)).pages)


def test_split_blob_preserves_every_source_page(tmp_path):
    texts = [f"Document type page {i}" for i in range(6)]
    blob = _make_blob(tmp_path, texts)
    result = split_blob(blob, tmp_path / "out")
    written = sorted(n for d in result.documents for n in d.source_page_numbers)
    assert written == [1, 2, 3, 4, 5, 6]  # every page assigned exactly once


def test_split_blob_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        split_blob(tmp_path / "nope.pdf", tmp_path / "out")


def test_split_blob_corrupt_pdf_raises_corrupt_error(tmp_path):
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"%PDF-1.7 not a real pdf")
    with pytest.raises(CorruptPDFError):
        split_blob(bad, tmp_path / "out")


def test_split_blob_is_deterministic(tmp_path):
    blob = _make_blob(tmp_path, ["Physician Statement a", "Physician Statement b"])
    first = split_blob(blob, tmp_path / "out1")
    second = split_blob(blob, tmp_path / "out2")
    assert [d.path.name for d in first.documents] == [d.path.name for d in second.documents]
    assert [d.source_page_numbers for d in first.documents] == [
        d.source_page_numbers for d in second.documents
    ]


def test_split_blob_honors_injected_classifier(tmp_path):
    # A single-type classifier collapses everything to one type; with page-of-N
    # continuity absent the conservative segmenter still splits, but the TYPE and
    # thus the file slug must come from the injected classifier.
    from backend.classify.base import DocumentClassifier
    from backend.models import Alternative, ClassificationResult

    class FixedClassifier(DocumentClassifier):
        def classify(self, page):  # noqa: ARG002
            return ClassificationResult(
                document_type="Nomination Form",
                document_family="Beneficiary",
                classification_confidence=0.9,
                alternatives=[Alternative("Other", 0.1)],
            )

    blob = _make_blob(tmp_path, ["Page 1 of 2 x", "Page 2 of 2 x"])
    result = split_blob(blob, tmp_path / "out", classifier=FixedClassifier())
    assert result.document_count >= 1
    assert all(d.document_type == "Nomination Form" for d in result.documents)
    assert any(d.path.name.startswith("Nomination_Form") for d in result.documents)


# --------------------------------------------------------------------------- #
# CLI split command
# --------------------------------------------------------------------------- #
def test_cli_split_writes_documents(tmp_path, capsys):
    from backend.cli import main

    blob = _make_blob(
        tmp_path,
        [
            "Application for Disability Retirement Page 1 of 2",
            "Application for Disability Retirement Page 2 of 2",
            "Physician Statement",
        ],
    )
    out_dir = tmp_path / "out"
    rc = main(["split", "--input", str(blob), "--output", str(out_dir), "--log-level", "ERROR"])
    assert rc == 0
    captured = capsys.readouterr().out
    assert "document(s)" in captured
    assert list(out_dir.glob("*.pdf"))


def test_cli_split_missing_input_returns_error(tmp_path, capsys):
    from backend.cli import main

    rc = main(["split", "--input", str(tmp_path / "gone.pdf"), "--output", str(tmp_path / "o")])
    assert rc == 1
    assert "error:" in capsys.readouterr().err


# --------------------------------------------------------------------------- #
# POST /api/split
# --------------------------------------------------------------------------- #
def test_api_split_returns_zip_and_manifest(tmp_path):
    from fastapi.testclient import TestClient

    from backend.api.app import create_app

    blob = _make_blob(
        tmp_path,
        [
            "Application for Disability Retirement Page 1 of 2",
            "Application for Disability Retirement Page 2 of 2",
            "Physician Statement medical",
        ],
    )
    with TestClient(create_app()) as client, open(blob, "rb") as fh:
        resp = client.post("/api/split", files={"file": ("blob.pdf", fh, "application/pdf")})

    assert resp.status_code == 200
    assert resp.headers["content-type"] == "application/zip"
    manifest = json.loads(resp.headers["x-split-manifest"])
    assert manifest["document_count"] == 2
    assert manifest["pages_written"] == 3

    zf = zipfile.ZipFile(io.BytesIO(resp.content))
    names = zf.namelist()
    assert len(names) == 2
    # Each returned member is a valid, page-preserving PDF.
    total = 0
    for n in names:
        total += len(PdfReader(io.BytesIO(zf.read(n))).pages)
    assert total == 3


def test_api_split_rejects_non_pdf(tmp_path):
    from fastapi.testclient import TestClient

    from backend.api.app import create_app

    with TestClient(create_app()) as client:
        resp = client.post(
            "/api/split",
            files={"file": ("bad.pdf", io.BytesIO(b"not a pdf at all"), "application/pdf")},
        )
    assert resp.status_code == 400


def test_api_split_cleans_up_temp_workspace(tmp_path):
    from fastapi.testclient import TestClient

    from backend.api.app import UPLOAD_ROOT, create_app

    blob = _make_blob(tmp_path, ["Physician Statement one page"])
    before = set(UPLOAD_ROOT.glob("split-*")) if UPLOAD_ROOT.exists() else set()
    with TestClient(create_app()) as client, open(blob, "rb") as fh:
        resp = client.post("/api/split", files={"file": ("blob.pdf", fh, "application/pdf")})
    assert resp.status_code == 200
    after = set(UPLOAD_ROOT.glob("split-*")) if UPLOAD_ROOT.exists() else set()
    # No new split-* workspace left behind.
    assert after == before
