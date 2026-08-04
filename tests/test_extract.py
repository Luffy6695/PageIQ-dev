"""C2 — Extract: text-layer detection + page reading.

Covers the character-count heuristic (detect_text_layer) and the page-read
plumbing of extract_page: it opens the PDF via the handle's ``source_file_path``,
selects ``source_page_number``, returns native text, and routes image-only pages
to the OCR seam (still a stub until A-2).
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
    _MIN_NATIVE_CHARS,
    _score_from_conf,
    _significant_char_count,
    detect_text_layer,
    extract_layout_features,
    extract_page,
    flag_low_quality,
)
from backend.models import ExceptionReason, ExtractedPage, LayoutFeatures, PageHandle


# --------------------------------------------------------------------------- #
# Happy path — a real text layer is detected as native
# --------------------------------------------------------------------------- #
def test_native_text_layer_detected():
    assert detect_text_layer("Application for Service Retirement") is True


def test_native_label_constant_value():
    # The task mandates the exact literal returned/recorded.
    assert EXTRACTION_METHOD_NATIVE == "native"
    assert EXTRACTION_METHOD_OCR == "ocr"


# --------------------------------------------------------------------------- #
# Boundary — exactly at / just below the threshold
# --------------------------------------------------------------------------- #
def test_at_threshold_is_native():
    text = "x" * _MIN_NATIVE_CHARS
    assert detect_text_layer(text) is True


def test_just_below_threshold_is_not_native():
    text = "x" * (_MIN_NATIVE_CHARS - 1)  # 0 chars at default threshold of 1
    assert detect_text_layer(text) is False


def test_custom_threshold_is_respected():
    assert detect_text_layer("abc", min_chars=3) is True
    assert detect_text_layer("ab", min_chars=3) is False


# --------------------------------------------------------------------------- #
# Negative / empty / null — image-only pages fall back to OCR (never raise)
# --------------------------------------------------------------------------- #
def test_empty_string_is_not_native():
    assert detect_text_layer("") is False


def test_none_is_not_native():
    # pdfplumber's extract_text() returns None for a page with no text objects.
    assert detect_text_layer(None) is False


@pytest.mark.parametrize("blank", ["   ", "\n\n", "\t", " \n \t \r ", " " * 0])
def test_whitespace_only_is_not_native(blank):
    # Whitespace-only text layers (empty text object on an image-only page) are
    # not a genuine text layer.
    assert detect_text_layer(blank) is False


# --------------------------------------------------------------------------- #
# Character counting — unicode / multi-language / mixed content
# --------------------------------------------------------------------------- #
def test_significant_char_count_ignores_whitespace():
    assert _significant_char_count("a b\tc\nd") == 4


def test_significant_char_count_none_and_empty():
    assert _significant_char_count(None) == 0
    assert _significant_char_count("") == 0


def test_unicode_and_multilanguage_counts_as_native():
    # Non-ASCII characters are real characters and count.
    assert detect_text_layer("Beneficiario ñoël 中文") is True
    assert _significant_char_count("中文") == 2  # 2 CJK glyphs, no space


def test_partial_text_layer_above_threshold_is_native():
    # A page with only a little real text (e.g. a stamp caption) still counts as
    # native at the default threshold; tune min_chars per pilot data if needed.
    assert detect_text_layer("FPF 185", min_chars=3) is True


# --------------------------------------------------------------------------- #
# Contract — new extraction_method field is backward compatible
# --------------------------------------------------------------------------- #
def _handle() -> PageHandle:
    return PageHandle("blob_001", "blob_001.pdf", 1)


def test_extraction_method_defaults_to_none():
    # Existing constructions (e.g. baseline tests) omit extraction_method.
    page = ExtractedPage(handle=_handle(), page_text="x", layout=LayoutFeatures())
    assert page.extraction_method is None


def test_extraction_method_can_be_set_native():
    page = ExtractedPage(
        handle=_handle(),
        page_text="Service Retirement Application",
        layout=LayoutFeatures(),
        extraction_method=EXTRACTION_METHOD_NATIVE,
    )
    assert page.extraction_method == "native"


# --------------------------------------------------------------------------- #
# extract_page — opens the PDF via the handle locator and selects the page
# --------------------------------------------------------------------------- #
def _text_pdf(path: Path, text: str) -> Path:
    """Write a 1-page PDF with a real embedded text layer (no extra deps)."""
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
        + b"\nendstream endobj\n"
        b"trailer<</Size 6/Root 1 0 R>>\n%%EOF"
    )
    return path


def _blank_pdf(path: Path, n_pages: int = 1) -> Path:
    """Write an image-only (no text layer) PDF of n blank pages."""
    writer = PdfWriter()
    for _ in range(n_pages):
        writer.add_blank_page(width=612, height=792)
    with open(path, "wb") as fh:
        writer.write(fh)
    return path


def _handle_for(path: Path, page_number: int = 1) -> PageHandle:
    return PageHandle("blob_001", path.name, page_number, source_file_path=str(path))


def test_extract_page_reads_native_text_layer(tmp_path):
    pdf = _text_pdf(tmp_path / "form.pdf", "Service Retirement Application")
    page = extract_page(_handle_for(pdf))
    assert "Service Retirement Application" in page.page_text
    assert page.extraction_method == EXTRACTION_METHOD_NATIVE
    assert page.ocr_quality_score is None  # native text is not OCR'd
    assert page.handle.source_page_number == 1  # handle preserved on the output


def test_extract_page_image_only_degrades_when_ocr_unavailable(tmp_path, monkeypatch):
    # A blank page has no text layer -> OCR path. With Tesseract gated OFF it must
    # degrade gracefully (empty text, no score, method "ocr"), never crash.
    monkeypatch.setattr(extract_mod, "ocr_available", lambda cfg=None: False)
    pdf = _blank_pdf(tmp_path / "scan.pdf")
    page = extract_page(_handle_for(pdf))
    assert page.extraction_method == EXTRACTION_METHOD_OCR
    assert page.page_text == ""
    assert page.ocr_quality_score is None
    # config-driven low-quality flag -> unreadable
    assert flag_low_quality(page, load_settings().extract) is ExceptionReason.UNREADABLE


# --------------------------------------------------------------------------- #
# Layout features (config-driven patterns) + OCR quality score
# --------------------------------------------------------------------------- #
def test_extract_layout_features_from_config():
    cfg = load_settings().extract
    lf = extract_layout_features("Form FPF 185 Rev 5/21\nNotary Public\nPage 2 of 3", cfg)
    assert "FPF 185" in lf.form_code_candidates
    assert any("5/21" in r for r in lf.revision_candidates)  # A-3 revision code
    assert lf.notary_block_present is True
    assert lf.signature_block_present is False
    assert lf.page_x_of_y == "2/3"
    assert lf.header_text == "Form FPF 185 Rev 5/21"
    # D-1: "Rev 5/21" is a revision code, NOT a date — the date patterns require a
    # full 4-digit year, so nothing is mistaken for document_date here.
    assert lf.document_date is None


def test_ocr_available_autodiscovers_common_path(tmp_path, monkeypatch):
    # Not on PATH, but present at a known install location -> still found.
    fake = tmp_path / "tesseract.exe"
    fake.write_text("stub", encoding="utf-8")
    monkeypatch.setattr(extract_mod.shutil, "which", lambda _name: None)
    monkeypatch.setattr(extract_mod, "_COMMON_TESSERACT_PATHS", [str(fake)])
    assert extract_mod.ocr_available() is True


def test_ocr_available_false_when_nothing_found(tmp_path, monkeypatch):
    monkeypatch.setattr(extract_mod.shutil, "which", lambda _name: None)
    monkeypatch.setattr(extract_mod, "_COMMON_TESSERACT_PATHS", [str(tmp_path / "nope.exe")])
    monkeypatch.delenv("TESSERACT_CMD", raising=False)
    assert extract_mod.ocr_available() is False


def test_extract_layout_signature_detected():
    cfg = load_settings().extract
    assert extract_layout_features("Please sign here below", cfg).signature_block_present is True


# --------------------------------------------------------------------------- #
# D-1 — document_date extraction (config-driven patterns, parsed to date)
# --------------------------------------------------------------------------- #
from datetime import date  # noqa: E402


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Signed this 2024-03-09 before a notary", date(2024, 3, 9)),  # ISO
        ("Dated 03/09/2024 at the office", date(2024, 3, 9)),          # US numeric
        ("Executed on 3-9-2024", date(2024, 3, 9)),                    # dashes
        ("Received March 9, 2024 by mail", date(2024, 3, 9)),          # long form
        ("Filed Mar 9 2024", date(2024, 3, 9)),                        # abbrev, no comma
        ("as of December 31, 1999", date(1999, 12, 31)),               # boundary-ish
    ],
)
def test_document_date_parses_common_formats(text, expected):
    cfg = load_settings().extract
    assert extract_layout_features(text, cfg).document_date == expected


@pytest.mark.parametrize(
    "text",
    [
        "no date on this page at all",
        "Rev 5/21",                 # revision code, 2-digit year -> not a date
        "call 555-12-3456 today",   # SSN-shaped, not a date
        "13/40/2024 is impossible", # invalid month/day -> rejected by _build_date
        "the year 1850-06-01",      # year below the 1900 floor -> rejected
    ],
)
def test_document_date_none_for_non_dates(text):
    cfg = load_settings().extract
    assert extract_layout_features(text, cfg).document_date is None


def test_document_date_first_valid_match_wins():
    # A junk match that fails to parse is skipped in favor of a later real date.
    cfg = load_settings().extract
    text = "ref 99/99/2024 (invalid) then dated 2023-07-04"
    assert extract_layout_features(text, cfg).document_date == date(2023, 7, 4)


def test_document_date_flows_into_page_record():
    # D-1 end-to-end through Tag: the parsed date lands on the PageRecord.
    from datetime import datetime, timezone

    from backend.models import ClassificationResult
    from backend.tag import build_record

    cfg = load_settings()
    handle = PageHandle(source_file_id="f1", source_file_name="d.pdf", source_page_number=1)
    layout = extract_layout_features("Dated 2024-03-09", cfg.extract)
    page = ExtractedPage(handle=handle, page_text="Dated 2024-03-09", layout=layout)
    result = ClassificationResult(
        document_type="Court Order", document_family="Legal / Compliance / Notary",
        classification_confidence=0.9,
    )
    rec = build_record(
        page, result, document_instance_id="f1__doc_01", page_of_document="1/1",
        classifier_version="baseline-0.1", settings=cfg,
        classified_at=datetime(2026, 7, 6, tzinfo=timezone.utc),
    )
    assert rec.document_date == date(2024, 3, 9)


def test_score_from_conf_drops_negative_and_normalizes():
    assert _score_from_conf([95, 90, -1, 80]) == 0.8833  # mean of 95,90,80 / 100
    assert _score_from_conf([100, 100]) == 1.0
    assert _score_from_conf(["-1", -1]) is None  # only sentinels -> no score
    assert _score_from_conf([]) is None
    assert _score_from_conf(None) is None


def test_extract_page_requires_source_file_path():
    # A handle with no locator is a clear error, not a mysterious downstream crash.
    with pytest.raises(ValueError, match="source_file_path"):
        extract_page(PageHandle("blob_001", "blob_001.pdf", 1))


def test_extract_page_missing_file():
    handle = PageHandle("x", "gone.pdf", 1, source_file_path="does/not/exist.pdf")
    with pytest.raises(FileNotFoundError):
        extract_page(handle)


def test_extract_page_page_out_of_range(tmp_path):
    pdf = _blank_pdf(tmp_path / "one.pdf", n_pages=1)
    with pytest.raises(ValueError, match="out of range"):
        extract_page(_handle_for(pdf, page_number=99))


# --------------------------------------------------------------------------- #
# Performance-ish — a large text layer is handled without issue
# --------------------------------------------------------------------------- #
def test_large_text_layer_is_native():
    big = "lorem ipsum " * 100_000  # ~1.2M chars
    assert detect_text_layer(big) is True
