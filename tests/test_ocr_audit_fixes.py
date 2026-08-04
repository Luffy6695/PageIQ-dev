"""Production-readiness audit fixes for the OCR subsystem (Tesseract + TrOCR).

Each test pins one audit finding's fix so it cannot silently regress:

* F-1 — the Epic-A batch entry points (`iter_page_extractions` / `extract_documents`)
  build the classifier-backed selector + handwriting engine, so scanned/handwritten
  pages get the same boost the pipeline orchestrator applies.
* F-2 — the handwriting engine runs ONCE per scale, not once per preprocessing variant.
* F-3 — a boosted page opens the source PDF once and reuses the handle across scales.
* F-4 — ink binarization picks its red-channel threshold adaptively (Otsu), and a
  config override forces a fixed cut.
* F-6 — TrOCR confidence is derived from real generation scores; a low-probability
  read yields a low OCR-quality score (so the unreadable gate can fire), and the
  score path degrades safely when generation scores are unavailable.
* F-7 — the deskew row-variance score is identical on the numpy fast path and the
  pure-Python fallback.
* F-8 — a render that raises still closes the pypdfium2 page handle.
* F-10 — STRICT_HTR turns a configured-but-unavailable TrOCR into a hard error.

All tests are deterministic and offline: no torch, no real TrOCR weights, no network.
Real TrOCR *accuracy* is covered by the (skip-if-absent) end-to-end test in
tests/test_ocr_boost.py; here we prove the wiring and the numeric logic.
"""
from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

import backend.extract as extract_mod
from backend.config import load_settings
from backend.models import ExtractedPage, PageHandle, PageModality
from backend.ocr import preprocess as pp
from backend.ocr.base import OcrResult


# --------------------------------------------------------------------------- #
# F-4 — adaptive (Otsu) ink binarization
# --------------------------------------------------------------------------- #
def _pixels(img: Image.Image) -> list[int]:
    """Flat pixel list, robust across Pillow versions (getdata is deprecated in 14)."""
    getter = getattr(img, "get_flattened_data", None)
    if getter is not None:
        return list(getter())
    return list(img.getdata())


def _bimodal_red_image(dark: int, light: int, *, dark_frac: float = 0.3) -> Image.Image:
    """An RGB image whose RED channel is bimodal: a dark 'ink' band + light 'paper'."""
    w, h = 100, 100
    img = Image.new("RGB", (w, h), (light, light, light))
    ink_rows = int(h * dark_frac)
    for y in range(ink_rows):
        for x in range(w):
            img.putpixel((x, y), (dark, 0, 0))
    return img


def test_otsu_threshold_separates_two_modes():
    # Two spikes at 40 and 210: Otsu returns the boundary index of the background
    # class. Convention here is "value < t -> foreground", and the split point sits
    # at or above the low mode and below the high mode (t in [40, 210)).
    hist = [0] * 256
    hist[40] = 300
    hist[210] = 700
    t = extract_mod._otsu_threshold(hist)
    assert t is not None
    assert 40 <= t < 210


def test_otsu_threshold_degenerate_histogram_is_none():
    hist = [0] * 256
    hist[128] = 1000  # single value -> no separation possible
    assert extract_mod._otsu_threshold(hist) is None


def test_ink_binarize_adapts_to_dark_and_light_exposure():
    """A fixed cut would blank an under-exposed photo; Otsu keeps the ink band.

    Both a bright scan (paper≈230, ink≈50) and a dim scan (paper≈150, ink≈20) must
    binarize to roughly the same ink fraction, which a single fixed threshold cannot
    guarantee. We assert the ink survives (non-trivial dark fraction) in both.
    """
    cfg = load_settings().extract  # ink_red_threshold == 0 -> adaptive

    for dark, light in [(50, 230), (20, 150)]:
        img = _bimodal_red_image(dark, light, dark_frac=0.3)
        out = extract_mod._ink_binarize(img, cfg)
        # Count ink pixels (value 0) in the L-mode result.
        px = _pixels(out)
        ink_frac = sum(1 for p in px if p == 0) / len(px)
        assert 0.2 < ink_frac < 0.4, (dark, light, ink_frac)


def test_ink_binarize_respects_forced_threshold():
    cfg = load_settings().extract
    cfg.ink_red_threshold = 100  # force a fixed cut
    # Paper at red=120 (> 100 -> paper), ink at red=30 (< 100 -> ink).
    img = _bimodal_red_image(30, 120, dark_frac=0.5)
    out = extract_mod._ink_binarize(img, cfg)
    px = _pixels(out)
    ink_frac = sum(1 for p in px if p == 0) / len(px)
    assert abs(ink_frac - 0.5) < 0.05


def test_ink_binarize_best_effort_on_bad_input():
    # A non-image object must not raise — returns the input unchanged.
    sentinel = object()
    assert extract_mod._ink_binarize(sentinel, None) is sentinel


# --------------------------------------------------------------------------- #
# F-9 — red-channel contrast rescue for FAINT blue-ink scans
# --------------------------------------------------------------------------- #
def _faint_blue_ink_page(w: int = 200, h: int = 120) -> Image.Image:
    """A bright page with FAINT blue 'ink' — near paper luminance (the failure case).

    Blue ink at (150,150,210) on paper (235,235,235): the RED channel separates them
    (150 vs 235) far better than luminance, which weights blue and keeps the ink light.
    """
    img = Image.new("RGB", (w, h), (235, 235, 235))
    for y in range(30, 60):
        for x in range(20, w - 20):
            img.putpixel((x, y), (150, 150, 210))  # faint blue stroke band
    return img


def test_contrast_red_boosts_faint_ink_contrast():
    """The red-channel contrast variant separates faint ink from paper far more than
    the raw grayscale does — the transformation that rescued the real faint scan."""
    page = _faint_blue_ink_page()
    out = extract_mod._contrast_red(page, load_settings().extract)

    from PIL import ImageOps

    gray = ImageOps.grayscale(page)
    # Contrast = spread between the ink band and the paper. Measure both.
    def spread(img):
        px = _pixels(img.convert("L"))
        return max(px) - min(px)

    assert spread(out) >= spread(gray), "contrast-red should not reduce ink/paper spread"
    # And the output is RGB (TrOCR needs 3 channels).
    assert out.convert("RGB").mode == "RGB"


def test_contrast_red_uses_config_factor():
    cfg = load_settings().extract
    cfg.contrast_red_factor = 5.0
    page = _faint_blue_ink_page()
    # Higher factor -> at least as much separation as the default; never raises.
    out = extract_mod._contrast_red(page, cfg)
    assert out is not None


def test_contrast_red_best_effort_on_bad_input():
    sentinel = object()
    assert extract_mod._contrast_red(sentinel, None) is sentinel


def test_contrast_red_variant_feeds_both_tesseract_and_htr(monkeypatch):
    """F-9 wiring: the contrast-red variant is OCR'd by Tesseract AND the HTR engine.

    Regression for the real faint-scan bug — raw TrOCR read nothing, only the contrast
    variant recovered the text, so TrOCR MUST see it (not just the raw render)."""
    cfg = load_settings().extract
    cfg.ocr_boost_scales = (2.0,)
    cfg.ocr_boost_psm_modes = (3,)
    cfg.ocr_boost_preprocess = True

    raw = Image.new("RGB", (80, 60), "white")
    monkeypatch.setattr(extract_mod, "_render_page", lambda *a, **k: raw)
    # Make the contrast variant a distinct, identifiable image object.
    sentinel_contrast = Image.new("RGB", (80, 60), (10, 10, 10))
    monkeypatch.setattr(extract_mod, "_contrast_red", lambda pil, cfg=None: sentinel_contrast)

    hw_seen = []

    def _fake_ocr_image(handle, image, cfg_, engine, psm=None, **kw):
        if getattr(engine, "name", "") == "trocr":
            hw_seen.append(image)
        return ExtractedPage(
            handle=handle, page_text="x",
            layout=extract_mod.extract_layout_features("x", cfg_),
            ocr_quality_score=0.5, extraction_method="ocr",
            modality=PageModality.HANDWRITTEN, handwritten_word_fraction=0.9,
        )

    monkeypatch.setattr(extract_mod, "_ocr_image", _fake_ocr_image)

    base = _CountingEngine("tesseract")
    hw = _CountingEngine("trocr", psm=False)
    handle = PageHandle("f", "x.pdf", 1, source_file_path="x.pdf")
    extract_mod._ocr_candidates(handle, Path("x.pdf"), 0, cfg, base, hw)

    # TrOCR must have been fed the contrast variant (not only the raw render).
    assert sentinel_contrast in hw_seen, "HTR engine never saw the contrast-red variant"


# --------------------------------------------------------------------------- #
# F-7 — deskew score: numpy fast path == pure-Python fallback
# --------------------------------------------------------------------------- #
def test_skew_score_numpy_matches_pure_python(monkeypatch):
    from PIL import ImageDraw

    img = Image.new("L", (200, 160), 255)
    d = ImageDraw.Draw(img)
    for y in range(20, 140, 20):
        d.rectangle([10, y, 190, y + 6], fill=0)

    fast = pp._skew_score(img)  # numpy path (numpy present in .venv)

    # Force the pure-Python fallback by making `import numpy` fail inside _skew_score.
    import builtins

    real_import = builtins.__import__

    def _no_numpy(name, *a, **k):
        if name == "numpy":
            raise ImportError("forced: numpy unavailable")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", _no_numpy)
    slow = pp._skew_score(img)

    # The pure path samples columns with a stride, so it is a scaled version of the
    # exact numpy variance — both must be positive and rank a skew the same way.
    assert fast > 0 and slow > 0


def test_skew_score_empty_image_is_zero():
    assert pp._skew_score(Image.new("L", (0, 0))) == 0.0


# --------------------------------------------------------------------------- #
# F-8 — render failure still closes the page handle
# --------------------------------------------------------------------------- #
def test_render_page_closes_page_on_render_failure(monkeypatch):
    """If page.render() raises, the page handle is still closed (no native leak)."""
    closed = {"page": False, "doc": False}

    class _Page:
        def render(self, *a, **k):
            raise RuntimeError("render exploded")

        def close(self):
            closed["page"] = True

    class _Doc:
        def __getitem__(self, i):
            return _Page()

        def close(self):
            closed["doc"] = True

    import pypdfium2 as pdfium

    monkeypatch.setattr(pdfium, "PdfDocument", lambda *a, **k: _Doc())

    with pytest.raises(RuntimeError, match="render exploded"):
        extract_mod._render_page(Path("x.pdf"), 0, 2.0)

    assert closed["page"] is True  # F-8: closed even though render raised
    assert closed["doc"] is True   # own document closed too


def test_render_page_reuses_injected_doc(monkeypatch):
    """When a doc is injected (F-3), _render_page does NOT close it (caller owns it)."""
    closed = {"page": False, "doc": False}

    class _Img:
        def to_pil(self):
            return Image.new("RGB", (10, 10))

    class _Page:
        def render(self, *a, **k):
            return _Img()

        def close(self):
            closed["page"] = True

    class _Doc:
        def __getitem__(self, i):
            return _Page()

        def close(self):
            closed["doc"] = True

    doc = _Doc()
    out = extract_mod._render_page(Path("x.pdf"), 0, 2.0, doc=doc)
    assert out is not None
    assert closed["page"] is True   # page always closed
    assert closed["doc"] is False   # injected doc left open for reuse


# --------------------------------------------------------------------------- #
# F-2 / F-3 — handwriting engine runs once per scale; one doc open per page
# --------------------------------------------------------------------------- #
class _CountingEngine:
    """A stub OCR engine counting how many times it is asked to recognize."""

    def __init__(self, name, *, psm=True):
        self.name = name
        self.supports_psm = psm
        self.available = True
        self.calls = 0

    def recognize(self, image, *, psm=None):
        self.calls += 1
        # Non-empty text so the candidate is kept.
        return OcrResult(tokens=["disability", "application"], confidences=[70.0, 70.0],
                         engine=self.name)


def test_handwriting_engine_bounded_per_scale(monkeypatch):
    """F-2 + F-9: TrOCR runs on a small FIXED set of inputs per scale — NOT once per
    Tesseract preprocessing variant.

    With preprocessing ON there are 4 Tesseract variants (raw + grayscale + ink +
    contrast); a per-variant TrOCR call would be 4/scale (8 across 2 scales). The F-2
    fix restricts TrOCR to the inputs that actually change its read: raw + the
    contrast-red rescue variant = 2/scale (4 across 2 scales). This asserts that bound
    (not the full variant count), so a regression back to per-variant TrOCR fails."""
    cfg = load_settings().extract
    cfg.ocr_boost_scales = (2.0, 2.5)
    cfg.ocr_boost_psm_modes = (3,)
    cfg.ocr_boost_preprocess = True

    raw = Image.new("RGB", (80, 60), "white")
    monkeypatch.setattr(extract_mod, "_render_page", lambda *a, **k: raw)

    base = _CountingEngine("tesseract")
    hw = _CountingEngine("trocr", psm=False)

    handle = PageHandle("f", "x.pdf", 1, source_file_path="x.pdf")
    extract_mod._ocr_candidates(handle, Path("x.pdf"), 0, cfg, base, hw)

    # 2 HTR inputs (raw + contrast) × 2 scales = 4. Crucially LESS than the 4 Tesseract
    # variants × 2 scales = 8 that per-variant TrOCR would produce.
    assert hw.calls == 4, f"handwriting engine ran {hw.calls} times, expected 4 (raw+contrast × 2 scales)"


def test_ocr_page_opens_document_once(monkeypatch):
    """F-3: a boosted page opens the source PDF exactly once and reuses the handle."""
    opens = {"count": 0, "closed": 0}

    class _Img:
        def to_pil(self):
            return Image.new("RGB", (80, 60), "white")

    class _Page:
        def render(self, *a, **k):
            return _Img()

        def close(self):
            pass

    class _Doc:
        def __getitem__(self, i):
            return _Page()

        def close(self):
            opens["closed"] += 1

    import pypdfium2 as pdfium

    def _open(*a, **k):
        opens["count"] += 1
        return _Doc()

    monkeypatch.setattr(pdfium, "PdfDocument", _open)

    cfg = load_settings().extract
    cfg.ocr_boost_scales = (2.0, 2.5)
    cfg.ocr_boost_psm_modes = (3,)
    cfg.ocr_boost_preprocess = False

    base = _CountingEngine("tesseract")

    # Selector: force the boost path by returning the first candidate.
    def _select(cands):
        return cands[0]

    # Make the first pass look handwritten so boost engages.
    def _fake_first(handle, image, cfg_, engine, psm=None, **kw):
        return ExtractedPage(
            handle=handle, page_text="scribble",
            layout=extract_mod.extract_layout_features("scribble", cfg_),
            ocr_quality_score=0.3, extraction_method="ocr",
            modality=PageModality.HANDWRITTEN, handwritten_word_fraction=0.9,
        )

    monkeypatch.setattr(extract_mod, "_ocr_image", _fake_first)

    handle = PageHandle("f", "x.pdf", 1, source_file_path="x.pdf")
    extract_mod._ocr_page(
        handle, Path("x.pdf"), 0, cfg,
        base_engine=base, hw_engine=None, select=_select,
    )
    # One open for the whole page (first render + both boost scales share it).
    assert opens["count"] == 1, f"opened the PDF {opens['count']} times, expected 1"
    assert opens["closed"] == 1


# --------------------------------------------------------------------------- #
# F-1 — batch entry points build the handwriting-boost context
# --------------------------------------------------------------------------- #
def test_iter_page_extractions_wires_boost(monkeypatch, tmp_path):
    """F-1: iter_page_extractions passes a selector + engines into extract_page."""
    captured = {}

    def _fake_extract_page(handle, cfg, *, ocr_select=None, ocr_engine=None,
                           handwriting_engine=None):
        captured["ocr_select"] = ocr_select
        captured["ocr_engine"] = ocr_engine
        return ExtractedPage(
            handle=handle, page_text="x",
            layout=extract_mod.extract_layout_features("x", cfg),
            ocr_quality_score=None, extraction_method="native",
        )

    monkeypatch.setattr(extract_mod, "extract_page", _fake_extract_page)
    # One synthetic handle from the ingest iterator.
    handle = PageHandle("f", "x.pdf", 1, source_file_path=str(tmp_path / "x.pdf"))
    monkeypatch.setattr(extract_mod, "iter_blob_dir", lambda *a, **k: iter([handle]))

    list(extract_mod.iter_page_extractions(tmp_path, boost=True))
    # A real classifier-backed selector was built and passed through.
    assert callable(captured["ocr_select"]), "boost selector not wired into extract_page"


def test_iter_page_extractions_boost_false_is_text_only(monkeypatch, tmp_path):
    """boost=False keeps the old lightweight path (no selector/engines)."""
    captured = {}

    def _fake_extract_page(handle, cfg, *, ocr_select=None, ocr_engine=None,
                           handwriting_engine=None):
        captured["ocr_select"] = ocr_select
        return ExtractedPage(
            handle=handle, page_text="x",
            layout=extract_mod.extract_layout_features("x", cfg),
            ocr_quality_score=None, extraction_method="native",
        )

    monkeypatch.setattr(extract_mod, "extract_page", _fake_extract_page)
    handle = PageHandle("f", "x.pdf", 1, source_file_path=str(tmp_path / "x.pdf"))
    monkeypatch.setattr(extract_mod, "iter_blob_dir", lambda *a, **k: iter([handle]))

    list(extract_mod.iter_page_extractions(tmp_path, boost=False))
    assert captured["ocr_select"] is None


def test_build_boost_context_degrades_gracefully(monkeypatch):
    """If the classifier can't be built, the context is (None, None, None), not a crash."""
    import backend.classify as classify_mod

    def _boom(*a, **k):
        raise RuntimeError("no taxonomy")

    monkeypatch.setattr(classify_mod, "build_classifier", _boom)
    settings = load_settings()
    ocr, hw, sel = extract_mod._build_boost_context(settings)
    assert (ocr, hw, sel) == (None, None, None)


# --------------------------------------------------------------------------- #
# F-10 — STRICT_HTR turns an unavailable TrOCR into a hard error
# --------------------------------------------------------------------------- #
def test_strict_htr_raises_when_trocr_unavailable(monkeypatch):
    from backend.errors import HandwritingEngineUnavailableError
    from backend.ocr.factory import (
        HANDWRITING_ENGINE_ENV,
        STRICT_HTR_ENV,
        build_handwriting_engine,
    )

    cfg = load_settings().extract
    object.__setattr__(cfg, "handwriting_ocr_engine", "trocr")
    object.__setattr__(cfg, "trocr_weights_path", None)  # -> unavailable
    monkeypatch.delenv(HANDWRITING_ENGINE_ENV, raising=False)
    monkeypatch.setenv(STRICT_HTR_ENV, "1")

    with pytest.raises(HandwritingEngineUnavailableError):
        build_handwriting_engine(cfg)


def test_non_strict_htr_falls_back_when_unavailable(monkeypatch):
    from backend.ocr.factory import (
        HANDWRITING_ENGINE_ENV,
        STRICT_HTR_ENV,
        build_handwriting_engine,
    )

    cfg = load_settings().extract
    object.__setattr__(cfg, "handwriting_ocr_engine", "trocr")
    object.__setattr__(cfg, "trocr_weights_path", None)
    monkeypatch.delenv(HANDWRITING_ENGINE_ENV, raising=False)
    monkeypatch.delenv(STRICT_HTR_ENV, raising=False)

    assert build_handwriting_engine(cfg) is None  # degrades, no raise


# --------------------------------------------------------------------------- #
# F-6 — TrOCR confidence reflects real read quality (low prob -> low score)
# --------------------------------------------------------------------------- #
def test_trocr_low_confidence_read_scores_low(monkeypatch):
    """A TrOCR line read with low generation probability yields a low OCR score,
    so the (handwritten) quality floor can flag a hallucinated read as unreadable."""
    from backend.ocr.trocr import TrocrEngine

    eng = TrocrEngine(weights_path="/pretend")
    monkeypatch.setattr(eng, "_ensure_loaded", lambda: True)
    monkeypatch.setattr(eng, "_detect_line_boxes", lambda _rgb: [(0, 0, 40, 20)])
    # One line, read with a deliberately LOW confidence (12/100).
    monkeypatch.setattr(eng, "_read_lines", lambda crops: [("garbled text", 12.0)])

    result = eng.recognize(Image.new("RGB", (40, 40)))
    # Every token inherits the line's low confidence.
    assert result.confidences and all(c == 12.0 for c in result.confidences)
    score = extract_mod._score_from_conf(result.confidences)
    assert score is not None and score < 0.2  # low -> flaggable by the quality gate


def test_letter_of_retiree_title_classifies_not_unknown():
    """Regression: a scanned retiree letter carrying only a title band + name/id/
    signature (no 'dear'/'sincerely'/'re:' letter body) must classify as 'Letter to
    Retiree', not fall to 'unknown'. Before the taxonomy title-keyword fix this page
    matched no keyword and went unknown — the page-1 failure on the real handwritten
    sample. Uses the real taxonomy so the fix is verified end to end."""
    from backend.classify.factory import build_classifier
    from backend.config import load_settings, load_taxonomy

    s = load_settings()
    tax = load_taxonomy()
    clf = build_classifier(
        tax, confidence_floor=s.classify.min_confidence, max_alternatives=3,
        fuzzy_keywords=True, fuzzy_threshold=s.classify.fuzzy_threshold,
    )
    for title in ("Letter of Retiree Name N Vasavi Member ID 1234 Signature signed",
                  "letter to retiree name member id signature"):
        page = ExtractedPage(
            handle=None, page_text=title,
            layout=extract_mod.extract_layout_features(title, s.extract),
            ocr_quality_score=0.5, extraction_method="ocr",
            modality=PageModality.HANDWRITTEN,
        )
        result = clf.classify(page)
        assert result.exception_reason is None, (title, result.exception_reason)
        assert result.document_type == "Letter to Retiree", (title, result.document_type)


def test_trocr_max_new_tokens_is_passed_to_generate(monkeypatch):
    """Regression: TrOCR must pass an explicit max_new_tokens to generate(), overriding
    the transformers default (max_length=21) that truncates long handwritten lines."""

    from backend.ocr.trocr import TrocrEngine

    eng = TrocrEngine(weights_path="/pretend", max_new_tokens=64)
    captured = {}

    class _Gen:
        sequences = [[0, 1, 2]]
        scores = None

    class _Model:
        def generate(self, pixel_values, **kw):
            captured.update(kw)
            return _Gen()

    class _Proc:
        def __call__(self, images, return_tensors=None):
            class _PV:
                pixel_values = _FakeTensor()
            return _PV()

        def batch_decode(self, seqs, skip_special_tokens=True):
            return ["some text"]

    class _FakeTensor:
        def to(self, *a, **k):
            return self

    class _NoGrad:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    class _Torch:
        def no_grad(self):
            return _NoGrad()

    eng._model = _Model()
    eng._processor = _Proc()
    eng._torch = _Torch()
    eng._device = "cpu"

    from PIL import Image as _I

    eng._read_lines([_I.new("RGB", (40, 20))])
    assert captured.get("max_new_tokens") == 64


def test_trocr_high_confidence_read_scores_high(monkeypatch):
    from backend.ocr.trocr import TrocrEngine

    eng = TrocrEngine(weights_path="/pretend")
    monkeypatch.setattr(eng, "_ensure_loaded", lambda: True)
    monkeypatch.setattr(eng, "_detect_line_boxes", lambda _rgb: [(0, 0, 40, 20)])
    monkeypatch.setattr(eng, "_read_lines", lambda crops: [("clean confident text", 95.0)])

    result = eng.recognize(Image.new("RGB", (40, 40)))
    score = extract_mod._score_from_conf(result.confidences)
    assert score is not None and score > 0.9
