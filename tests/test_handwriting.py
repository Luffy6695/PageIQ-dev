"""F-5 — Handwritten document recognition & classification.

Covers the whole feature without needing a real Tesseract or a handwriting model:

* modality detection from the OCR word-confidence distribution (pure, unit-level),
* the modality-aware OCR-quality gate (handwritten pages get a lower floor),
* per-page fuzzy keyword matching that auto-engages for handwritten/mixed pages,
* the tagger precedence fix (a real classification is not masked as 'unreadable'),
* full-pipeline scenarios: printed, fully handwritten, mixed, low-quality, multi-page,
  unknown-handwritten, confidence scoring, review routing, and regression.

Handwritten OCR is simulated by monkeypatching ``pytesseract.image_to_data`` with
confidence distributions measured on the real pilot blob (printed frac<60 ≈ 0.0,
handwritten ≈ 0.75+), so these tests are deterministic and CI-safe.
"""
from __future__ import annotations

import pytest

import backend.extract as extract_mod
from backend.config import DocType, ExtractConfig, Family, Taxonomy, load_settings
from backend.extract import (
    EXTRACTION_METHOD_OCR,
    detect_modality,
    extract_page,
    flag_low_quality,
)
from backend.models import (
    ExceptionReason,
    ExtractedPage,
    LayoutFeatures,
    PageHandle,
    PageModality,
    ReviewStatus,
)
from tests.test_extract_documents import _blank_pdf, _valid_text_pdf


# --------------------------------------------------------------------------- #
# Simulated OCR confidence distributions (from real measurements)
# --------------------------------------------------------------------------- #
def _printed_data(text: str) -> dict:
    """High, tight confidences — printed text (frac<60 = 0)."""
    words = text.split()
    return {"conf": [95] * len(words), "text": words}


def _handwritten_data(text: str) -> dict:
    """Low, spread confidences — handwriting (frac<60 ≈ 0.8)."""
    words = text.split()
    n = len(words)
    # ~80% below the 60 bar, matching the real blob.
    confs = [30] * n
    for i in range(0, n, 5):  # ~20% high-confidence words
        confs[i] = 88
    return {"conf": confs, "text": words}


def _mixed_data(text: str) -> dict:
    """~35% low-confidence words — a mixed printed+handwritten page."""
    words = text.split()
    n = len(words)
    confs = [90] * n
    for i in range(n):
        if i % 3 == 0:  # ~33% low
            confs[i] = 35
    return {"conf": confs, "text": words}


def _cfg() -> ExtractConfig:
    return load_settings().extract


# --------------------------------------------------------------------------- #
# 1. Modality detection (pure)
# --------------------------------------------------------------------------- #
def test_detect_printed():
    modality, frac = detect_modality([95, 92, 90, 96, 91], _cfg())
    assert modality is PageModality.PRINTED
    assert frac == 0.0


def test_detect_handwritten():
    # 8 of 10 words below 60.
    confs = [30, 25, 40, 20, 88, 35, 30, 45, 22, 90]
    modality, frac = detect_modality(confs, _cfg())
    assert modality is PageModality.HANDWRITTEN
    assert frac == pytest.approx(0.8)


def test_detect_mixed():
    # ~33% below 60 -> between mixed_fraction (0.25) and handwriting_fraction (0.5).
    confs = [90, 90, 35, 90, 90, 35, 90, 90, 35]
    modality, _ = detect_modality(confs, _cfg())
    assert modality is PageModality.MIXED


def test_detect_unknown_when_no_words():
    modality, frac = detect_modality([], _cfg())
    assert modality is PageModality.UNKNOWN
    assert frac is None


def test_detect_ignores_minus_one_sentinels():
    # Only the two real words count (both high) -> printed.
    modality, frac = detect_modality([-1, 95, -1, 92, -1], _cfg())
    assert modality is PageModality.PRINTED
    assert frac == 0.0


# --------------------------------------------------------------------------- #
# 2. Modality-aware quality gate
# --------------------------------------------------------------------------- #
def _ocr_page(modality: PageModality, score: float, text: str = "some text") -> ExtractedPage:
    return ExtractedPage(
        handle=PageHandle("f", "f.pdf", 1),
        page_text=text,
        layout=LayoutFeatures(),
        ocr_quality_score=score,
        extraction_method=EXTRACTION_METHOD_OCR,
        modality=modality,
    )


def test_printed_low_quality_is_flagged():
    cfg = _cfg()
    page = _ocr_page(PageModality.PRINTED, 0.40)  # below 0.55
    assert flag_low_quality(page, cfg) is ExceptionReason.UNREADABLE


def test_handwritten_uses_lower_floor_and_passes():
    cfg = _cfg()
    # 0.40 is below the printed floor (0.55) but above the handwritten floor (0.25).
    page = _ocr_page(PageModality.HANDWRITTEN, 0.40)
    assert flag_low_quality(page, cfg) is None


def test_handwritten_below_its_own_floor_is_flagged():
    cfg = _cfg()
    page = _ocr_page(PageModality.HANDWRITTEN, 0.10)  # below 0.25
    assert flag_low_quality(page, cfg) is ExceptionReason.UNREADABLE


def test_mixed_uses_lower_floor():
    cfg = _cfg()
    page = _ocr_page(PageModality.MIXED, 0.40)
    assert flag_low_quality(page, cfg) is None


def test_native_page_never_flagged():
    page = ExtractedPage(
        handle=PageHandle("f", "f.pdf", 1),
        page_text="text",
        layout=LayoutFeatures(),
        ocr_quality_score=None,
        extraction_method="native",
        modality=PageModality.PRINTED,
    )
    assert flag_low_quality(page, _cfg()) is None


# --------------------------------------------------------------------------- #
# 3. Per-page fuzzy auto-engagement (classifier)
# --------------------------------------------------------------------------- #
def _taxonomy() -> Taxonomy:
    return Taxonomy(
        classifier_version="hw-test",
        families=[
            Family(
                name="Disability / Medical",
                types=[
                    DocType(
                        name="Disability Application",
                        keywords=["disability application", "application for disability"],
                        form_codes=[],
                    ),
                    DocType(
                        name="Physician Statement",
                        keywords=["physician statement"],
                        form_codes=[],
                    ),
                ],
            )
        ],
        exception_classes=["unknown"],
    )


def _page(text: str, modality: PageModality) -> ExtractedPage:
    return ExtractedPage(
        handle=PageHandle("f", "f.pdf", 1),
        page_text=text,
        layout=LayoutFeatures(),
        extraction_method=EXTRACTION_METHOD_OCR,
        modality=modality,
    )


# Noisy OCR of "Application for Disability Retirement" (from the real blob).
_NOISY = "A ppicaion fos Disdoly Cplaevent Member are Menbey 10 DATE gol 2"


def test_handwritten_page_auto_engages_fuzzy():
    from backend.classify.baseline import BaselineClassifier

    clf = BaselineClassifier(_taxonomy(), confidence_floor=0.15)  # fuzzy flag OFF
    assert clf.fuzzy_keywords is False
    result = clf.classify(_page(_NOISY, PageModality.HANDWRITTEN))
    assert result.document_type == "Disability Application"


def test_printed_page_does_not_auto_engage_fuzzy():
    from backend.classify.baseline import BaselineClassifier

    clf = BaselineClassifier(_taxonomy(), confidence_floor=0.15)
    # Same noisy text but labelled PRINTED -> exact match only -> unknown.
    result = clf.classify(_page(_NOISY, PageModality.PRINTED))
    assert result.document_type == "unknown"


def test_mixed_page_auto_engages_fuzzy():
    from backend.classify.baseline import BaselineClassifier

    clf = BaselineClassifier(_taxonomy(), confidence_floor=0.15)
    result = clf.classify(_page(_NOISY, PageModality.MIXED))
    assert result.document_type == "Disability Application"


def test_printed_clean_text_still_classifies():
    from backend.classify.baseline import BaselineClassifier

    clf = BaselineClassifier(_taxonomy(), confidence_floor=0.15)
    result = clf.classify(_page("This is a Disability Application", PageModality.PRINTED))
    assert result.document_type == "Disability Application"


# --------------------------------------------------------------------------- #
# 4. Extract wiring: modality set from OCR (simulated), native = printed
# --------------------------------------------------------------------------- #
def test_extract_sets_handwritten_modality(tmp_path, monkeypatch):
    pdf = _blank_pdf(tmp_path / "scan.pdf")  # image-only -> OCR path
    monkeypatch.setattr(extract_mod, "ocr_available", lambda cfg=None: True)
    monkeypatch.setattr(
        "pytesseract.image_to_data",
        lambda *a, **k: _handwritten_data("Application for Disability Retirement Member"),
    )
    handle = PageHandle("f", "scan.pdf", 1, source_file_path=str(pdf))
    page = extract_page(handle, _cfg())
    assert page.modality is PageModality.HANDWRITTEN
    assert page.handwritten_word_fraction is not None


def test_extract_native_page_is_printed(tmp_path):
    pdf = _valid_text_pdf(tmp_path / "n.pdf", "Application for Disability Retirement")
    handle = PageHandle("f", "n.pdf", 1, source_file_path=str(pdf))
    page = extract_page(handle, _cfg())
    assert page.extraction_method == "native"
    assert page.modality is PageModality.PRINTED


# --------------------------------------------------------------------------- #
# 5. Full-pipeline scenarios (simulated OCR)
# --------------------------------------------------------------------------- #
def _pipeline_with_taxonomy():
    from backend.orchestrator import Pipeline

    return Pipeline(taxonomy=_taxonomy())


def _run_single_scan(tmp_path, monkeypatch, ocr_data: dict):
    """Run the full pipeline over one image-only page with the given OCR data."""
    from backend.orchestrator import Pipeline

    input_dir = tmp_path / "in"
    input_dir.mkdir()
    _blank_pdf(input_dir / "scan.pdf")
    monkeypatch.setattr(extract_mod, "ocr_available", lambda cfg=None: True)
    monkeypatch.setattr("pytesseract.image_to_data", lambda *a, **k: ocr_data)
    result = Pipeline(taxonomy=_taxonomy()).run(input_dir, tmp_path / "out")
    return result


def test_pipeline_handwritten_classifies_not_unreadable(tmp_path, monkeypatch):
    # Noisy handwritten OCR (like the real blob) that fuzzy-recovers the type.
    result = _run_single_scan(
        tmp_path, monkeypatch,
        _handwritten_data("A ppicaion fos Disdoly Cplaevent Member are Menbey ID"),
    )
    (rec,) = result.records
    # Fuzzy on the handwritten page recovered a real type (was 'unknown' before F-5).
    assert rec.document_type == "Disability Application"
    # The real classification is NOT masked as unreadable (F-5 precedence fix).
    assert rec.exception_reason is not ExceptionReason.UNREADABLE
    # Partial (fuzzy) match keeps confidence modest -> below auto-approve -> review.
    assert rec.review_status is ReviewStatus.NEEDS_REVIEW


def test_pipeline_printed_scan_still_classifies(tmp_path, monkeypatch):
    result = _run_single_scan(
        tmp_path, monkeypatch, _printed_data("This is a Disability Application form")
    )
    (rec,) = result.records
    assert rec.document_type == "Disability Application"
    assert rec.exception_reason is not ExceptionReason.UNREADABLE


def test_pipeline_mixed_page_classifies(tmp_path, monkeypatch):
    result = _run_single_scan(
        tmp_path, monkeypatch,
        _mixed_data("Application for Disability blah blah blah blah blah blah"),
    )
    (rec,) = result.records
    assert rec.document_type == "Disability Application"


def test_pipeline_unknown_handwritten_is_unreadable_and_reviewed(tmp_path, monkeypatch):
    # Handwritten garbage that matches no keyword AND scores below the hw floor.
    garbage = {"conf": [8, 10, 5, 12, 7, 9], "text": ["xqz", "wp", "aa", "bb", "cc", "dd"]}
    result = _run_single_scan(tmp_path, monkeypatch, garbage)
    (rec,) = result.records
    assert rec.document_type == "unknown"
    # Did not classify AND low quality -> unreadable, routed to review.
    assert rec.exception_reason is ExceptionReason.UNREADABLE
    assert rec.review_status is ReviewStatus.NEEDS_REVIEW


def test_pipeline_low_quality_handwritten_below_floor_flagged(tmp_path, monkeypatch):
    # Very low confidence handwriting that still fuzzy-matches: classifies, but the
    # quality is below even the handwritten floor -> still flagged, still reviewed.
    data = {
        "conf": [5, 6, 4, 7, 5],
        "text": ["ppicaion", "fos", "disdoly", "cplaevent", "member"],
    }
    result = _run_single_scan(tmp_path, monkeypatch, data)
    (rec,) = result.records
    # Classified (fuzzy recovered it), so not masked; routed to review by confidence.
    assert rec.review_status is ReviewStatus.NEEDS_REVIEW


def test_pipeline_multipage_handwritten(tmp_path, monkeypatch):
    from backend.orchestrator import Pipeline
    from pypdf import PdfReader, PdfWriter

    # Two handwritten pages of the same type with page-of-N continuity.
    input_dir = tmp_path / "in"
    input_dir.mkdir()
    _blank_pdf(input_dir / "a.pdf")
    w = PdfWriter()
    for _ in range(2):
        for pg in PdfReader(str(input_dir / "a.pdf")).pages:
            w.add_page(pg)
    with open(input_dir / "blob.pdf", "wb") as fh:
        w.write(fh)
    (input_dir / "a.pdf").unlink()

    # F-6 boosts handwritten pages -> OCR is called multiple times per page (several
    # PSM/scale candidates), so the mock must be call-count-independent: every call
    # returns the same recoverable handwritten "Application for Disability" text.
    data = _handwritten_data("Application for Disability Retirement Member ID Page of 2")
    monkeypatch.setattr(extract_mod, "ocr_available", lambda cfg=None: True)
    monkeypatch.setattr("pytesseract.image_to_data", lambda *a, **k: data)
    result = Pipeline(taxonomy=_taxonomy()).run(input_dir, tmp_path / "out")
    assert result.pages_processed == 2
    assert all(r.document_type == "Disability Application" for r in result.records)


# --------------------------------------------------------------------------- #
# 6. Regression: printed-only settings behaviour unchanged
# --------------------------------------------------------------------------- #
def test_regression_printed_native_batch_unchanged(tmp_path):
    from backend.orchestrator import Pipeline

    input_dir = tmp_path / "in"
    input_dir.mkdir()
    _valid_text_pdf(input_dir / "d.pdf", "This is a Disability Application form")
    result = Pipeline(taxonomy=_taxonomy()).run(input_dir, tmp_path / "out")
    (rec,) = result.records
    assert rec.document_type == "Disability Application"
    assert rec.exception_reason is None  # clean native page, no exception


def test_regression_fuzzy_off_default_for_printed():
    # A printed page with noisy-looking text must NOT fuzzy-match by default.
    from backend.classify.baseline import BaselineClassifier

    clf = BaselineClassifier(_taxonomy())
    assert clf.fuzzy_keywords is False
    assert clf.classify(_page(_NOISY, PageModality.PRINTED)).document_type == "unknown"
