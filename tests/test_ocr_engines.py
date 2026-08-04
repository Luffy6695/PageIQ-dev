"""F-7 — Pluggable OCR engines + handwriting (TrOCR) integration.

Covers the engine interface, the selection factory (incl. the weights-gated TrOCR
fallback to Tesseract), and the end-to-end handwriting path via a deterministic MOCK
HTR engine — which exercises exactly the wiring real TrOCR uses, without torch or
model weights (unavailable in CI / this env). The one thing these tests cannot cover
is real TrOCR *accuracy*; that is validated only where weights are provisioned.
"""
from __future__ import annotations

import backend.extract as extract_mod
from backend.config import DocType, Family, Taxonomy, load_settings
from backend.extract import extract_page
from backend.ocr import (
    MockHtrEngine,
    OcrResult,
    TesseractEngine,
    TrocrEngine,
    build_handwriting_engine,
    build_ocr_engine,
    supported_engines,
)
from backend.ocr.factory import HANDWRITING_ENGINE_ENV
from backend.models import PageHandle, PageModality
from tests.test_extract_documents import _blank_pdf, _valid_text_pdf


# --------------------------------------------------------------------------- #
# OcrResult
# --------------------------------------------------------------------------- #
def test_ocr_result_text_normalizes_whitespace():
    r = OcrResult(tokens=["A", "  ", "ppicaion", "fos"], confidences=[90, -1, 30, 30])
    assert r.text == "A ppicaion fos"


def test_ocr_result_empty():
    assert OcrResult().text == ""


# --------------------------------------------------------------------------- #
# Engines: interface conformance + availability
# --------------------------------------------------------------------------- #
def test_tesseract_engine_supports_psm():
    eng = TesseractEngine()
    assert eng.name == "tesseract"
    assert eng.supports_psm is True


def test_mock_htr_engine_reads_injected_text():
    eng = MockHtrEngine(lambda _img: "application for disability")
    assert eng.name == "mock-htr"
    assert eng.available is True
    assert eng.supports_psm is False
    result = eng.recognize(object())
    assert "disability" in result.text
    assert len(result.confidences) == len(result.tokens)


def test_mock_htr_engine_recognizer_failure_is_safe():
    def boom(_img):
        raise RuntimeError("model exploded")

    eng = MockHtrEngine(boom)
    assert eng.recognize(object()).text == ""  # degrades, no raise


def test_trocr_unavailable_without_weights():
    eng = TrocrEngine(weights_path=None)
    assert eng.name == "trocr"
    assert eng.available is False  # no weights -> unavailable
    # recognize on an unavailable engine returns empty, never raises.
    assert eng.recognize(object()).text == ""


def test_trocr_unavailable_with_missing_weights_dir(tmp_path):
    eng = TrocrEngine(weights_path=str(tmp_path / "does-not-exist"))
    assert eng.available is False


def test_trocr_line_mode_reads_each_detected_line(monkeypatch):
    """TrOCR is single-line: recognize() must crop each detected line and read it.

    Weights/torch are unavailable here, so we stub the load + the two collaborators
    (line detection and single-line read) to prove the *wiring*: one TrOCR pass per
    detected line, joined into the page text — the behaviour that lets a page whose
    title Tesseract destroys still yield classifiable words.
    """
    from PIL import Image

    eng = TrocrEngine(weights_path="/pretend/weights")
    # Bypass the real (weights-gated) load and the availability probe.
    monkeypatch.setattr(eng, "_ensure_loaded", lambda: True)
    # Two detected lines; each maps to a distinct single-line read.
    monkeypatch.setattr(
        eng, "_detect_line_boxes",
        lambda _rgb: [(0, 0, 40, 20), (0, 20, 40, 40)],
    )
    # All detected line-crops are read in ONE batched pass (order preserved).
    # _read_lines now returns (text, confidence) per line (F-6: real decoder scores).
    monkeypatch.setattr(
        eng, "_read_lines",
        lambda crops: [("application for", 88.0), ("disability retirement", 88.0)][: len(crops)],
    )

    result = eng.recognize(Image.new("RGB", (40, 40)))
    assert result.text == "application for disability retirement"
    # A per-token confidence is emitted for every token (inherited from its line).
    assert len(result.confidences) == len(result.tokens) == 4


def test_trocr_line_mode_falls_back_to_whole_image_when_no_lines(monkeypatch):
    """No detectable lines -> read the whole image once (best effort), never crash."""
    from PIL import Image

    eng = TrocrEngine(weights_path="/pretend/weights")
    monkeypatch.setattr(eng, "_ensure_loaded", lambda: True)
    monkeypatch.setattr(eng, "_detect_line_boxes", lambda _rgb: [])
    calls = []

    def one_batch(crops):
        calls.append(crops)
        return [("whole page text", 75.0)] * len(crops)

    monkeypatch.setattr(eng, "_read_lines", one_batch)
    result = eng.recognize(Image.new("RGB", (40, 40)))
    assert result.text == "whole page text"
    assert len(calls) == 1  # exactly one batched read
    assert len(calls[0]) == 1  # of exactly one crop (the whole image)


# --------------------------------------------------------------------------- #
# Factory: base engine + handwriting-engine selection & fallback
# --------------------------------------------------------------------------- #
def _cfg():
    return load_settings().extract


def test_build_ocr_engine_is_tesseract():
    assert build_ocr_engine(_cfg()).name == "tesseract"


def test_supported_engines():
    assert set(supported_engines()) == {"none", "tesseract", "trocr"}


def test_handwriting_engine_disabled_selects_none():
    # "tesseract"/"none" -> no specialised HTR engine (base engine handles handwriting).
    cfg = _cfg()
    object.__setattr__(cfg, "handwriting_ocr_engine", "tesseract")
    assert build_handwriting_engine(cfg) is None


def test_handwriting_engine_trocr_without_weights_falls_back(monkeypatch):
    monkeypatch.delenv(HANDWRITING_ENGINE_ENV, raising=False)
    cfg = _cfg()
    object.__setattr__(cfg, "handwriting_ocr_engine", "trocr")
    object.__setattr__(cfg, "trocr_weights_path", None)
    # TrOCR selected but no weights -> unavailable -> None (fall back to Tesseract).
    assert build_handwriting_engine(cfg) is None


def test_handwriting_engine_env_override_disables(monkeypatch):
    cfg = _cfg()
    object.__setattr__(cfg, "handwriting_ocr_engine", "trocr")
    monkeypatch.setenv(HANDWRITING_ENGINE_ENV, "tesseract")
    assert build_handwriting_engine(cfg) is None


def test_handwriting_engine_unknown_name_falls_back(monkeypatch):
    cfg = _cfg()
    object.__setattr__(cfg, "handwriting_ocr_engine", "bogus-engine")
    monkeypatch.delenv(HANDWRITING_ENGINE_ENV, raising=False)
    assert build_handwriting_engine(cfg) is None


# --------------------------------------------------------------------------- #
# End-to-end HTR path via mock engine (simulates TrOCR)
# --------------------------------------------------------------------------- #
def _taxonomy():
    return Taxonomy(
        classifier_version="ocr-engine-test",
        families=[
            Family(
                name="Disability / Medical",
                types=[
                    DocType(
                        name="Disability Application",
                        keywords=["application for disability", "disability application"],
                        form_codes=[],
                    )
                ],
            )
        ],
        exception_classes=["unknown"],
    )


def _handwritten_conf(words):
    n = len(words)
    confs = [30] * n
    for i in range(0, n, 5):
        confs[i] = 85
    return {"conf": confs, "text": words}


def test_htr_engine_recovers_page_tesseract_cannot(tmp_path, monkeypatch):
    """The core F-7 win: Tesseract yields garbage, the HTR engine reads the title,
    and the classifier-backed selector keeps the HTR candidate."""
    from backend.orchestrator import Pipeline

    pdf = _blank_pdf(tmp_path / "hw.pdf")
    # Tesseract returns unclassifiable garbage for every PSM/scale.
    monkeypatch.setattr(extract_mod, "ocr_available", lambda cfg=None: True)
    monkeypatch.setattr(
        "pytesseract.image_to_data",
        lambda *a, **k: _handwritten_conf(["wear", "fos", "alo", "ewer", "ye", "demo"]),
    )
    pipe = Pipeline(taxonomy=_taxonomy())
    # Mock HTR "reads" the real title (as TrOCR would).
    htr = MockHtrEngine(
        lambda _img: "Application for Disability Retirement Member Name ID"
    )
    handle = PageHandle("f", "hw.pdf", 1, source_file_path=str(pdf))
    page = extract_page(
        handle, pipe.settings.extract,
        ocr_select=pipe._select_ocr_candidate,
        ocr_engine=pipe.ocr_engine,
        handwriting_engine=htr,
    )
    result = pipe.classifier.classify(page)
    assert "disability" in page.page_text.lower()  # HTR candidate was chosen
    assert result.document_type == "Disability Application"


def test_htr_read_is_tagged_handwritten_not_printed(tmp_path, monkeypatch):
    """An HTR engine emits a uniform synthetic confidence, so the modality detector
    would call its read 'printed' — which disables the handwritten-page fuzzy keyword
    matcher and buries the read as 'unknown'. The HTR candidate must be forced to
    HANDWRITTEN so fuzzy matching engages and the page classifies. Regression for the
    exact page-1 failure: TrOCR read the title but the page stayed unknown."""
    from backend.orchestrator import Pipeline

    pdf = _blank_pdf(tmp_path / "hw.pdf")
    monkeypatch.setattr(extract_mod, "ocr_available", lambda cfg=None: True)
    # Tesseract sees a handwritten page (so the boost path engages) but reads garbage.
    monkeypatch.setattr(
        "pytesseract.image_to_data",
        lambda *a, **k: _handwritten_conf(["wear", "fos", "alo", "ewer", "ye", "demo"]),
    )
    pipe = Pipeline(taxonomy=_taxonomy())
    # HTR read has the keywords but slightly noisy/shuffled — needs FUZZY to match,
    # and fuzzy only runs for handwritten/mixed pages.
    htr = MockHtrEngine(lambda _img: "isability ication for disability appl member")
    handle = PageHandle("f", "hw.pdf", 1, source_file_path=str(pdf))
    page = extract_page(
        handle, pipe.settings.extract,
        ocr_select=pipe._select_ocr_candidate,
        ocr_engine=pipe.ocr_engine,
        handwriting_engine=htr,
    )
    # The chosen (HTR) candidate is tagged handwritten, and it classifies.
    assert page.modality is PageModality.HANDWRITTEN
    result = pipe.classifier.classify(page)
    assert result.document_type == "Disability Application"


def test_selector_prefers_least_ambiguous_on_confidence_tie():
    """On a tie in top-1 confidence, the candidate whose classification is LEAST
    ambiguous (fewest types tied at the top score) wins. This is what lets a clean
    TrOCR read beat a noisy Tesseract read that fuzzily hits several types at the
    same low confidence — the page-1 selection bug."""
    from backend.config import DocType, Family, Taxonomy
    from backend.models import ExtractedPage
    from backend.orchestrator import Pipeline

    # Two types share a keyword pattern so a noisy read hits BOTH; a clean read hits one.
    tax = Taxonomy(
        classifier_version="tie-test",
        families=[
            Family(
                name="F",
                types=[
                    DocType(name="Disability Application",
                            keywords=["disability application"], form_codes=[]),
                    DocType(name="Retirement Application",
                            keywords=["retirement application"], form_codes=[]),
                ],
            )
        ],
        exception_classes=["unknown"],
    )
    pipe = Pipeline(taxonomy=tax)

    def _page(text):
        return ExtractedPage(
            handle=None,
            page_text=text,
            layout=extract_mod.extract_layout_features(text, pipe.settings.extract),
            ocr_quality_score=0.7,
            extraction_method="ocr",
            modality=PageModality.HANDWRITTEN,
        )

    # Ambiguous read: matches BOTH types at the same top confidence (a tie).
    ambiguous = _page("disability application and retirement application member")
    # Clean read: matches ONLY Disability Application (no tie).
    clean = _page("disability application member name id demo")

    ar = pipe.classifier.classify(ambiguous)
    cr = pipe.classifier.classify(clean)
    tied_ambiguous = sum(
        1 for alt in (ar.alternatives or []) if abs(alt.confidence - ar.classification_confidence) < 1e-9
    )
    # Precondition: both classify at the same top confidence, ambiguous has >=1 tied alt.
    assert ar.classification_confidence == cr.classification_confidence
    assert tied_ambiguous >= 1

    # The selector is order-agnostic: whichever order, the clean (least-ambiguous) wins.
    assert pipe._select_ocr_candidate([ambiguous, clean]) is clean
    assert pipe._select_ocr_candidate([clean, ambiguous]) is clean


def test_htr_not_used_for_printed_page(tmp_path, monkeypatch):
    """A printed page is single-pass and never invokes the HTR engine."""
    from backend.orchestrator import Pipeline

    pdf = _blank_pdf(tmp_path / "p.pdf")
    monkeypatch.setattr(extract_mod, "ocr_available", lambda cfg=None: True)
    monkeypatch.setattr(
        "pytesseract.image_to_data",
        lambda *a, **k: {"conf": [95, 96, 94], "text": ["Disability", "Application", "form"]},
    )

    def htr_should_not_run(_img):  # pragma: no cover
        raise AssertionError("HTR engine ran for a printed page")

    pipe = Pipeline(taxonomy=_taxonomy())
    handle = PageHandle("f", "p.pdf", 1, source_file_path=str(pdf))
    page = extract_page(
        handle, pipe.settings.extract,
        ocr_select=pipe._select_ocr_candidate,
        ocr_engine=pipe.ocr_engine,
        handwriting_engine=MockHtrEngine(htr_should_not_run),
    )
    assert page.modality is PageModality.PRINTED


def test_unavailable_htr_engine_is_skipped(tmp_path, monkeypatch):
    """An HTR engine reporting available=False is never called; Tesseract is used."""
    from backend.orchestrator import Pipeline

    pdf = _blank_pdf(tmp_path / "hw.pdf")
    monkeypatch.setattr(extract_mod, "ocr_available", lambda cfg=None: True)
    monkeypatch.setattr(
        "pytesseract.image_to_data",
        lambda *a, **k: _handwritten_conf(["a", "b", "c", "d", "e"]),
    )

    def htr_should_not_run(_img):  # pragma: no cover
        raise AssertionError("unavailable HTR engine was called")

    pipe = Pipeline(taxonomy=_taxonomy())
    handle = PageHandle("f", "hw.pdf", 1, source_file_path=str(pdf))
    page = extract_page(
        handle, pipe.settings.extract,
        ocr_select=pipe._select_ocr_candidate,
        ocr_engine=pipe.ocr_engine,
        handwriting_engine=MockHtrEngine(htr_should_not_run, available=False),
    )
    assert page is not None  # completed via Tesseract, no crash


# --------------------------------------------------------------------------- #
# Regression: engine refactor leaves printed + native behaviour unchanged
# --------------------------------------------------------------------------- #
def test_native_page_bypasses_ocr_engines(tmp_path):
    pdf = _valid_text_pdf(tmp_path / "n.pdf", "This is a Disability Application form")
    handle = PageHandle("f", "n.pdf", 1, source_file_path=str(pdf))
    page = extract_page(handle, _cfg())
    assert page.extraction_method == "native"
    assert page.modality is PageModality.PRINTED
    assert "disability application" in page.page_text.lower()


def test_default_extract_uses_tesseract_only(tmp_path, monkeypatch):
    # With default config (no TrOCR), a handwritten page is handled by Tesseract;
    # no HTR engine is constructed/used. Proven by the page still processing.
    pdf = _blank_pdf(tmp_path / "hw.pdf")
    monkeypatch.setattr(extract_mod, "ocr_available", lambda cfg=None: True)
    monkeypatch.setattr(
        "pytesseract.image_to_data",
        lambda *a, **k: _handwritten_conf(["some", "handwritten", "words", "here", "now"]),
    )
    handle = PageHandle("f", "hw.pdf", 1, source_file_path=str(pdf))
    page = extract_page(handle, _cfg())  # no engines injected, no selector
    assert page.extraction_method == "ocr"
    assert page.modality is PageModality.HANDWRITTEN
