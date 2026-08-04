"""C2 — Extract: mixed-content coverage.

Exercises the four page kinds a real blob mixes together and asserts C2 annotates
each correctly:
  * native text page          -> extraction_method "native", not flagged
  * notary page               -> layout.notary_block_present True
  * image-only page (good OCR) -> "ocr", high ocr_quality_score, not flagged
  * image-only page (poor OCR) -> "ocr", low score, flagged UNREADABLE
  * OCR unavailable            -> degrades (empty text) and is flagged, never crashes

A true multi-modal single PDF (embedded text AND a rasterized image page) can't be
hand-crafted without extra tooling, so the mix is modelled as distinct page handles.
OCR is mocked (pytesseract) so the suite is deterministic with or without the
Tesseract binary installed; real-binary behaviour is covered by the gated test below.
"""
from __future__ import annotations

from pathlib import Path

import pytest
from pypdf import PdfWriter

import backend.extract as extract_mod
from backend.config import load_settings
from backend.extract import (
    EXTRACTION_METHOD_NATIVE,
    EXTRACTION_METHOD_OCR,
    extract_page,
    flag_low_quality,
    ocr_available,
)
from backend.models import ExceptionReason, PageHandle


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
def _text_pdf(path: Path, text: str) -> Path:
    stream = f"BT /F1 24 Tf 72 700 Td ({text}) Tj ET".encode("latin-1")
    path.write_bytes(
        b"%PDF-1.4\n"
        b"1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
        b"2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj\n"
        b"3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]"
        b"/Resources<</Font<</F1 4 0 R>>>>/Contents 5 0 R>>endobj\n"
        b"4 0 obj<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>endobj\n"
        b"5 0 obj<</Length " + str(len(stream)).encode() + b">>stream\n"
        + stream
        + b"\nendstream endobj\ntrailer<</Size 6/Root 1 0 R>>\n%%EOF"
    )
    return path


def _blank_pdf(path: Path) -> Path:
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    with open(path, "wb") as fh:
        writer.write(fh)
    return path


def _handle_for(path: Path, page_number: int = 1) -> PageHandle:
    return PageHandle("blob", path.name, page_number, source_file_path=str(path))


def _fake_tsv(conf: list, text: list):
    return lambda *a, **k: {"conf": conf, "text": text}


@pytest.fixture
def cfg():
    return load_settings().extract


# --------------------------------------------------------------------------- #
# Native pages
# --------------------------------------------------------------------------- #
def test_native_text_page(tmp_path, cfg):
    pdf = _text_pdf(tmp_path / "native.pdf", "Application for Service Retirement")
    page = extract_page(_handle_for(pdf), cfg)
    assert page.extraction_method == EXTRACTION_METHOD_NATIVE
    assert "Service Retirement" in page.page_text
    assert page.ocr_quality_score is None
    assert flag_low_quality(page, cfg) is None  # native pages are never flagged here


def test_notary_page_detected(tmp_path, cfg):
    pdf = _text_pdf(tmp_path / "notary.pdf", "Sworn before me this day - Notary Public")
    page = extract_page(_handle_for(pdf), cfg)
    assert page.layout.notary_block_present is True
    assert page.extraction_method == EXTRACTION_METHOD_NATIVE


# --------------------------------------------------------------------------- #
# OCR pages (mocked pytesseract; render is real via pypdfium2)
# --------------------------------------------------------------------------- #
def test_image_only_good_ocr(tmp_path, cfg, monkeypatch):
    monkeypatch.setattr(extract_mod, "ocr_available", lambda cfg=None: True)
    monkeypatch.setattr(
        "pytesseract.image_to_data",
        _fake_tsv(conf=[95, 92, 88, -1], text=["Death", "Benefit", "Claim", ""]),
    )
    pdf = _blank_pdf(tmp_path / "scan_good.pdf")
    page = extract_page(_handle_for(pdf), cfg)
    assert page.extraction_method == EXTRACTION_METHOD_OCR
    assert page.page_text == "Death Benefit Claim"
    assert page.ocr_quality_score == 0.9167  # mean(95,92,88)/100
    assert flag_low_quality(page, cfg) is None  # above threshold -> not flagged


def test_image_only_poor_quality_is_flagged(tmp_path, cfg, monkeypatch):
    monkeypatch.setattr(extract_mod, "ocr_available", lambda cfg=None: True)
    monkeypatch.setattr(
        "pytesseract.image_to_data",
        _fake_tsv(conf=[22, 18, -1, 12], text=["blur", "blur", "", "x"]),
    )
    pdf = _blank_pdf(tmp_path / "scan_poor.pdf")
    page = extract_page(_handle_for(pdf), cfg)
    assert page.extraction_method == EXTRACTION_METHOD_OCR
    assert page.ocr_quality_score is not None and page.ocr_quality_score < cfg.ocr_min_quality
    assert flag_low_quality(page, cfg) is ExceptionReason.UNREADABLE


def test_image_only_degrades_without_binary(tmp_path, cfg, monkeypatch):
    monkeypatch.setattr(extract_mod, "ocr_available", lambda cfg=None: False)
    pdf = _blank_pdf(tmp_path / "scan_nobin.pdf")
    page = extract_page(_handle_for(pdf), cfg)  # must not crash
    assert page.extraction_method == EXTRACTION_METHOD_OCR
    assert page.page_text == ""
    assert flag_low_quality(page, cfg) is ExceptionReason.UNREADABLE


# --------------------------------------------------------------------------- #
# The whole mix in one pass — pipeline annotates each page correctly
# --------------------------------------------------------------------------- #
def test_mixed_batch_annotations(tmp_path, cfg, monkeypatch):
    monkeypatch.setattr(extract_mod, "ocr_available", lambda cfg=None: True)
    calls = iter(
        [
            {"conf": [96, 94], "text": ["Beneficiary", "Form"]},  # good OCR
            {"conf": [15, 10, -1], "text": ["x", "y", ""]},  # poor OCR
        ]
    )
    monkeypatch.setattr("pytesseract.image_to_data", lambda *a, **k: next(calls))

    native = extract_page(_handle_for(_text_pdf(tmp_path / "a.pdf", "FPF 185 Notice")), cfg)
    good = extract_page(_handle_for(_blank_pdf(tmp_path / "b.pdf")), cfg)
    poor = extract_page(_handle_for(_blank_pdf(tmp_path / "c.pdf")), cfg)

    # native: has a form code, no OCR score, not flagged
    assert "FPF 185" in native.layout.form_code_candidates
    assert flag_low_quality(native, cfg) is None
    # good OCR: scored, not flagged
    assert good.ocr_quality_score == 0.95 and flag_low_quality(good, cfg) is None
    # poor OCR: flagged unreadable
    assert flag_low_quality(poor, cfg) is ExceptionReason.UNREADABLE


@pytest.mark.skipif(not ocr_available(), reason="tesseract binary not installed / not on PATH")
def test_real_ocr_smoke(tmp_path, cfg):
    # Real-binary smoke test (skipped where Tesseract is absent). A blank page has
    # no legible text -> low/None score -> flagged; the point is it runs end to end.
    pdf = _blank_pdf(tmp_path / "real.pdf")
    page = extract_page(_handle_for(pdf), cfg)
    assert page.extraction_method == EXTRACTION_METHOD_OCR
    assert flag_low_quality(page, cfg) is ExceptionReason.UNREADABLE
