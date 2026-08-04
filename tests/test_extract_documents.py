"""Epic A end-to-end — read a folder of PDFs (C1 ingest -> C2 extract).

Proves the "Step 1 — Read the Documents" flow: point at a folder, every page is
read in order, native text is used directly, image-only pages are OCR'd and
poor scans flagged, layout signals (form code, revision) are recorded, and a
corrupt PDF is reported (not silently skipped) without aborting the batch.

OCR is mocked so the run is deterministic regardless of the Tesseract binary.
"""
from __future__ import annotations

from pathlib import Path

from pypdf import PdfWriter

import backend.extract as extract_mod
from backend.extract import EXTRACTION_METHOD_NATIVE, EXTRACTION_METHOD_OCR, extract_documents
from backend.models import ExceptionReason


def _valid_text_pdf(path: Path, text: str) -> Path:
    """A text-layer PDF with a correct xref — readable by BOTH pypdf and pdfplumber."""
    stream = f"BT /F1 24 Tf 72 700 Td ({text}) Tj ET".encode("latin-1")
    objs = [
        b"<</Type/Catalog/Pages 2 0 R>>",
        b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
        b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]"
        b"/Resources<</Font<</F1 4 0 R>>>>/Contents 5 0 R>>",
        b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>",
        b"<</Length %d>>stream\n%s\nendstream" % (len(stream), stream),
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objs, 1):
        offsets.append(len(out))
        out += (b"%d 0 obj" % i) + body + b"\nendobj\n"
    xref = len(out)
    n = len(objs) + 1
    out += b"xref\n0 %d\n0000000000 65535 f \n" % n
    for off in offsets:
        out += b"%010d 00000 n \n" % off
    out += b"trailer<</Size %d/Root 1 0 R>>\nstartxref\n%d\n%%%%EOF" % (n, xref)
    path.write_bytes(bytes(out))
    return path


def _blank_pdf(path: Path) -> Path:
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    with open(path, "wb") as fh:
        writer.write(fh)
    return path


def test_read_documents_folder_end_to_end(tmp_path, monkeypatch):
    # Folder with a native page, an image-only page, and a corrupt file.
    _valid_text_pdf(tmp_path / "a_native.pdf", "Notice of Participation FPF 185 Rev 5/21")
    _blank_pdf(tmp_path / "b_scan.pdf")
    (tmp_path / "c_broken.pdf").write_bytes(b"%PDF-1.7 not a real pdf")

    # Force OCR ON with a poor-quality result so the scan is flagged.
    monkeypatch.setattr(extract_mod, "ocr_available", lambda cfg=None: True)
    monkeypatch.setattr(
        "pytesseract.image_to_data",
        lambda *a, **k: {"conf": [20, 15, -1], "text": ["blur", "blur", ""]},
    )

    run = extract_documents(tmp_path)

    # Two readable pages, in deterministic (sorted) order; corrupt file reported.
    assert [p.extracted.handle.source_file_name for p in run.pages] == [
        "a_native.pdf",
        "b_scan.pdf",
    ]
    assert len(run.errors) == 1
    assert run.errors.errors[0].path.endswith("c_broken.pdf")

    # Native page: text layer used, form code + revision captured, not flagged.
    native = run.pages[0]
    assert native.extracted.extraction_method == EXTRACTION_METHOD_NATIVE
    assert "FPF 185" in native.extracted.layout.form_code_candidates
    assert any("5/21" in r for r in native.extracted.layout.revision_candidates)
    assert native.needs_ocr_review is False

    # Image-only page: OCR'd, poor quality -> flagged unreadable for review.
    scan = run.pages[1]
    assert scan.extracted.extraction_method == EXTRACTION_METHOD_OCR
    assert scan.needs_ocr_review is True
    assert scan.exception_reason is ExceptionReason.UNREADABLE


def test_read_documents_degrades_without_tesseract(tmp_path, monkeypatch):
    _blank_pdf(tmp_path / "scan.pdf")
    monkeypatch.setattr(extract_mod, "ocr_available", lambda cfg=None: False)
    run = extract_documents(tmp_path)  # must not crash
    assert len(run.pages) == 1
    assert run.pages[0].extracted.extraction_method == EXTRACTION_METHOD_OCR
    assert run.pages[0].needs_ocr_review is True  # degraded -> flagged for review


def test_read_documents_empty_folder(tmp_path):
    run = extract_documents(tmp_path)
    assert run.pages == []
    assert len(run.errors) == 0
