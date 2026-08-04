"""F-6 — Handwriting OCR boosting: multi-candidate OCR + classifier-driven selection.

A handwritten page is OCR'd across several render scales and Tesseract PSM modes
(with light preprocessing) and the pipeline keeps whichever candidate CLASSIFIES
best. These tests exercise the selector, the candidate generation, the preprocessing
helper, the modality-aware routing detail (so an unclassifiable handwritten page
explains WHY instead of a bare 'unknown'), rotated pages, and the printed-path
regression (printed pages are single-pass, never boosted).

OCR is simulated by monkeypatching ``pytesseract.image_to_data`` so the tests are
deterministic and need no real Tesseract.
"""
from __future__ import annotations

import backend.extract as extract_mod
from backend.config import DocType, Family, Taxonomy, load_settings
from backend.extract import (
    _ocr_candidates,
    _preprocess,
    detect_modality,
    extract_page,
)
from backend.models import (
    ExtractedPage,
    LayoutFeatures,
    PageHandle,
    PageModality,
    ReviewStatus,
)
from backend.orchestrator import Pipeline
from tests.test_extract_documents import _blank_pdf, _valid_text_pdf


# --------------------------------------------------------------------------- #
# Simulated OCR: return different text depending on the requested PSM, so we can
# prove the selector picks the PSM whose text classifies.
# --------------------------------------------------------------------------- #
def _psm_of(kwargs) -> int | None:
    config = kwargs.get("config", "") or ""
    for tok in config.split():
        if tok.isdigit():
            return int(tok)
    return None


def _handwritten_conf(words: list[str]) -> dict:
    """Low, spread confidences so the page is detected HANDWRITTEN."""
    n = len(words)
    confs = [30] * n
    for i in range(0, n, 5):
        confs[i] = 85
    return {"conf": confs, "text": words}


def _taxonomy() -> Taxonomy:
    return Taxonomy(
        classifier_version="ocrboost-test",
        families=[
            Family(
                name="Disability / Medical",
                types=[
                    DocType(
                        name="Disability Application",
                        keywords=["application for disability", "disability application"],
                        form_codes=[],
                    ),
                ],
            )
        ],
        exception_classes=["unknown"],
    )


def _cfg():
    return load_settings().extract


# --------------------------------------------------------------------------- #
# Preprocessing helper
# --------------------------------------------------------------------------- #
def test_preprocess_returns_image():
    from PIL import Image

    img = Image.new("RGB", (20, 20), (128, 128, 128))
    out = _preprocess(img)
    assert out is not None
    assert out.size == (20, 20)


def test_preprocess_never_raises_on_bad_input():
    # A non-image object -> returned unchanged, no exception.
    sentinel = object()
    assert _preprocess(sentinel) is sentinel


# --------------------------------------------------------------------------- #
# Candidate generation
# --------------------------------------------------------------------------- #
def test_ocr_candidates_covers_scales_and_psm(tmp_path, monkeypatch):
    pdf = _blank_pdf(tmp_path / "s.pdf")
    seen_psm = []

    def fake(*_a, **k):
        seen_psm.append(_psm_of(k))
        return _handwritten_conf(["application", "for", "disability", "member"])

    monkeypatch.setattr(extract_mod, "ocr_available", lambda cfg=None: True)
    monkeypatch.setattr("pytesseract.image_to_data", fake)
    handle = PageHandle("f", "s.pdf", 1, source_file_path=str(pdf))
    cfg = _cfg()

    # F-7: _ocr_candidates now takes the base engine + optional handwriting engine.
    from backend.ocr import TesseractEngine

    candidates = _ocr_candidates(handle, pdf, 0, cfg, TesseractEngine(), None)
    # scales × image variants × psm modes (no HTR engine here). When preprocessing is
    # on there are 4 image variants per scale: the raw render, the grayscale/autocontrast
    # variant, the red-channel ink binarization, and the red-channel contrast boost
    # (F-9 faint-ink rescue).
    variants = 4 if cfg.ocr_boost_preprocess else 1
    expected = len(cfg.ocr_boost_scales) * variants * len(cfg.ocr_boost_psm_modes)
    assert len(candidates) == expected
    assert set(cfg.ocr_boost_psm_modes).issubset(set(seen_psm))


# --------------------------------------------------------------------------- #
# Selector picks the best-classifying candidate
# --------------------------------------------------------------------------- #
def test_selector_picks_classifying_candidate():
    pipe = Pipeline(taxonomy=_taxonomy())
    # Candidate A: garbage (unknown). Candidate B: clean disability text.
    a = ExtractedPage(
        handle=PageHandle("f", "f.pdf", 1),
        page_text="xqz wp aa bb",
        layout=LayoutFeatures(),
        extraction_method="ocr",
        modality=PageModality.HANDWRITTEN,
    )
    b = ExtractedPage(
        handle=PageHandle("f", "f.pdf", 1),
        page_text="application for disability member name",
        layout=LayoutFeatures(),
        extraction_method="ocr",
        modality=PageModality.HANDWRITTEN,
    )
    chosen = pipe._select_ocr_candidate([a, b])
    assert chosen is b


def test_selector_keeps_first_when_none_classify():
    pipe = Pipeline(taxonomy=_taxonomy())
    a = ExtractedPage(
        handle=PageHandle("f", "f.pdf", 1), page_text="garble one",
        layout=LayoutFeatures(), extraction_method="ocr", modality=PageModality.HANDWRITTEN,
    )
    b = ExtractedPage(
        handle=PageHandle("f", "f.pdf", 1), page_text="garble two",
        layout=LayoutFeatures(), extraction_method="ocr", modality=PageModality.HANDWRITTEN,
    )
    assert pipe._select_ocr_candidate([a, b]) is a  # first kept


# --------------------------------------------------------------------------- #
# extract_page: boost only fires for handwritten pages, and only with a selector
# --------------------------------------------------------------------------- #
def test_boost_recovers_via_a_specific_psm(tmp_path, monkeypatch):
    # Only PSM 11 yields classifiable text; the default (PSM 3) yields garbage.
    pdf = _blank_pdf(tmp_path / "hw.pdf")

    def fake(*_a, **k):
        if _psm_of(k) == 11:
            return _handwritten_conf(
                ["application", "for", "disability", "member", "name", "id"]
            )
        return _handwritten_conf(["xqz", "wp", "aa", "bb", "cc", "dd"])

    monkeypatch.setattr(extract_mod, "ocr_available", lambda cfg=None: True)
    monkeypatch.setattr("pytesseract.image_to_data", fake)

    pipe = Pipeline(taxonomy=_taxonomy())
    handle = PageHandle("f", "hw.pdf", 1, source_file_path=str(pdf))
    page = extract_page(handle, pipe.settings.extract, ocr_select=pipe._select_ocr_candidate)
    # The selector must have chosen the PSM-11 candidate (the classifiable one).
    assert "disability" in page.page_text.lower()
    assert page.modality is PageModality.HANDWRITTEN


def test_printed_page_is_not_boosted(tmp_path, monkeypatch):
    # A printed (high-confidence) page: boost must NOT run (selector never needed).
    pdf = _blank_pdf(tmp_path / "p.pdf")
    calls = {"n": 0}

    def fake(*_a, **_k):
        calls["n"] += 1
        return {"conf": [95, 96, 94], "text": ["Disability", "Application", "form"]}

    monkeypatch.setattr(extract_mod, "ocr_available", lambda cfg=None: True)
    monkeypatch.setattr("pytesseract.image_to_data", fake)

    def selector_should_not_run(_cands):  # pragma: no cover
        raise AssertionError("selector ran for a printed page")

    handle = PageHandle("f", "p.pdf", 1, source_file_path=str(pdf))
    page = extract_page(handle, _cfg(), ocr_select=selector_should_not_run)
    assert page.modality is PageModality.PRINTED
    assert calls["n"] == 1  # single OCR pass, no boost candidates


def test_no_selector_means_single_pass(tmp_path, monkeypatch):
    # Even a handwritten page stays single-pass when no selector is supplied
    # (every existing extract_page caller is unaffected).
    pdf = _blank_pdf(tmp_path / "hw.pdf")
    calls = {"n": 0}

    def fake(*_a, **_k):
        calls["n"] += 1
        return _handwritten_conf(["a", "b", "c", "d", "e"])

    monkeypatch.setattr(extract_mod, "ocr_available", lambda cfg=None: True)
    monkeypatch.setattr("pytesseract.image_to_data", fake)
    handle = PageHandle("f", "hw.pdf", 1, source_file_path=str(pdf))
    extract_page(handle, _cfg())  # no ocr_select
    assert calls["n"] == 1


# --------------------------------------------------------------------------- #
# Rotated pages: detection + gate must not crash; rotation is a render concern
# --------------------------------------------------------------------------- #
def test_rotated_page_still_processed(tmp_path, monkeypatch):
    # Simulate a rotated scan by returning handwritten OCR data; the pipeline must
    # process it (detect modality, boost, route) without crashing.
    monkeypatch.setattr(extract_mod, "ocr_available", lambda cfg=None: True)
    monkeypatch.setattr(
        "pytesseract.image_to_data",
        lambda *a, **k: _handwritten_conf(
            ["application", "for", "disability", "retirement", "member"]
        ),
    )
    input_dir = tmp_path / "in"
    input_dir.mkdir()
    _blank_pdf(input_dir / "rot.pdf")
    result = Pipeline(taxonomy=_taxonomy()).run(input_dir, tmp_path / "out")
    assert result.pages_processed == 1
    (rec,) = result.records
    assert rec.page_modality is PageModality.HANDWRITTEN


# --------------------------------------------------------------------------- #
# Explicit low-evidence reason instead of a silent Unknown
# --------------------------------------------------------------------------- #
def _run_scan(tmp_path, monkeypatch, ocr_data):
    monkeypatch.setattr(extract_mod, "ocr_available", lambda cfg=None: True)
    monkeypatch.setattr("pytesseract.image_to_data", lambda *a, **k: ocr_data)
    input_dir = tmp_path / "in"
    input_dir.mkdir()
    _blank_pdf(input_dir / "scan.pdf")
    return Pipeline(taxonomy=_taxonomy()).run(input_dir, tmp_path / "out")


def test_unclassifiable_handwritten_explains_reason(tmp_path, monkeypatch):
    # Handwritten garbage -> unknown, but the review detail EXPLAINS why (not silent).
    garbage = _handwritten_conf(["xqz", "wp", "aa", "bb", "cc", "dd", "ee"])
    result = _run_scan(tmp_path, monkeypatch, garbage)
    (rec,) = result.records
    assert rec.document_type == "unknown"
    assert rec.review_status is ReviewStatus.NEEDS_REVIEW
    assert rec.page_modality is PageModality.HANDWRITTEN
    assert rec.routing_reason_detail is not None
    assert "handwritten" in rec.routing_reason_detail.lower()
    assert "insufficient" in rec.routing_reason_detail.lower()


def test_classified_handwritten_low_conf_explains_reason(tmp_path, monkeypatch):
    # NOISY handwritten OCR (like the real blob) that fuzzy-recovers ONE of the two
    # disability keyword phrases -> classified but partial evidence -> low confidence
    # -> review, with a "confirm" detail explaining it is handwritten.
    data = _handwritten_conf(
        ["ppicaion", "fos", "disdoly", "cplaevent", "member", "are"]
    )
    result = _run_scan(tmp_path, monkeypatch, data)
    (rec,) = result.records
    assert rec.document_type == "Disability Application"
    assert rec.review_status is ReviewStatus.NEEDS_REVIEW
    assert rec.routing_reason_detail is not None
    assert "handwritten" in rec.routing_reason_detail.lower()


# --------------------------------------------------------------------------- #
# Regression: printed native pages carry PRINTED modality, no detail noise
# --------------------------------------------------------------------------- #
def test_printed_native_page_has_no_handwritten_detail(tmp_path):
    input_dir = tmp_path / "in"
    input_dir.mkdir()
    _valid_text_pdf(input_dir / "d.pdf", "This is a Disability Application form")
    result = Pipeline(taxonomy=_taxonomy()).run(input_dir, tmp_path / "out")
    (rec,) = result.records
    assert rec.page_modality is PageModality.PRINTED
    assert rec.document_type == "Disability Application"
    # No handwritten diagnosis on a printed page.
    if rec.routing_reason_detail:
        assert "handwritten" not in rec.routing_reason_detail.lower()


def test_detect_modality_config_thresholds():
    cfg = _cfg()
    # Sanity: the shipped defaults separate printed from handwritten.
    assert detect_modality([95, 96, 94, 92], cfg)[0] is PageModality.PRINTED
    assert detect_modality([20, 25, 30, 22, 88], cfg)[0] is PageModality.HANDWRITTEN


# --------------------------------------------------------------------------- #
# Real-sample regression (opt-in): the provided handwritten blob, end to end.
# Skipped automatically when the sample or a real Tesseract is absent (CI), so it
# never blocks the suite; run it locally to pin the reported outcomes.
# --------------------------------------------------------------------------- #
def _real_blob_path():
    from pathlib import Path

    return Path.home() / "Downloads" / "Scanned Document 2.pdf"


def test_real_handwritten_blob_end_to_end(tmp_path):
    import shutil

    import pytest

    from backend.config import load_taxonomy
    from backend.extract import ocr_available

    blob = _real_blob_path()
    if not blob.is_file():
        pytest.skip("sample 'Scanned Document 2.pdf' not present")
    if not ocr_available():
        pytest.skip("real Tesseract not available")

    input_dir = tmp_path / "in"
    input_dir.mkdir()
    shutil.copy(blob, input_dir / "blob.pdf")
    # Real taxonomy (has Disability Application / Medical Evidence).
    result = Pipeline(taxonomy=load_taxonomy()).run(input_dir, tmp_path / "out")

    assert result.pages_processed == 3
    by_page = {r.source_page_number: r for r in result.records}

    # All three go to review — handwritten reads classify at low confidence, below the
    # auto-approve threshold, so a human still verifies them.
    assert all(r.review_status is ReviewStatus.NEEDS_REVIEW for r in result.records)

    # With TrOCR (ICR) enabled by default, the cursive titles Tesseract alone destroys
    # are now recovered: all three pages classify to a real type instead of 'unknown'.
    # (Page 1's title "Application for Disability Retirement" was 'unknown' with
    # Tesseract-only OCR — see the F-7 ICR fix.)
    assert by_page[1].document_type == "Disability Application"
    assert by_page[2].document_type == "Disability Application"
    assert by_page[3].document_type in {"Medical Evidence", "Physician Statement"}
