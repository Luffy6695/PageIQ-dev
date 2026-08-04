"""F-8 — OCR image preprocessing (orientation, deskew, resolution floor).

Pillow-only, offline, fallback-safe preprocessing that feeds the existing OCR
candidate machinery. These tests cover the Phase-7 image scenarios: rotated pages,
skewed scans, low-resolution scans, OCR/Tesseract failures during preprocessing,
the config gate (default-off = byte-identical behaviour), and the never-regress
contract (a corrected variant is only ADDED to the candidate set, never replaces
the raw image).

No real Tesseract is required: orientation's OSD call is monkeypatched where a
positive result is asserted, and every other path is exercised with plain PIL
images so the suite is deterministic and offline.
"""
from __future__ import annotations

from PIL import Image, ImageDraw, ImageOps

from backend.config import load_settings
from backend.ocr import preprocess as pp
from backend.ocr.preprocess import (
    correct_orientation,
    deskew,
    ensure_min_resolution,
    prepare_for_ocr,
)


# --------------------------------------------------------------------------- #
# Fixtures — synthetic pages built with PIL (no external assets).
# --------------------------------------------------------------------------- #
def _lined_page(w: int = 600, h: int = 400) -> Image.Image:
    """A page with bold horizontal bars standing in for text lines."""
    img = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(img)
    for y in range(40, h - 40, 40):
        d.rectangle([40, y, w - 40, y + 12], fill="black")
    return img


def _bicubic():
    return getattr(Image, "Resampling", Image).BICUBIC


# --------------------------------------------------------------------------- #
# Resolution floor
# --------------------------------------------------------------------------- #
def test_resolution_floor_upscales_small_page():
    small = Image.new("RGB", (100, 60), "white")
    out = ensure_min_resolution(small, 300)
    assert min(out.size) >= 300
    # aspect ratio preserved
    assert abs((out.size[0] / out.size[1]) - (100 / 60)) < 0.05


def test_resolution_floor_never_downscales():
    big = Image.new("RGB", (800, 600), "white")
    out = ensure_min_resolution(big, 300)
    assert out.size == (800, 600)


def test_resolution_floor_zero_is_noop():
    img = Image.new("RGB", (100, 60), "white")
    assert ensure_min_resolution(img, 0) is img


# --------------------------------------------------------------------------- #
# Deskew
# --------------------------------------------------------------------------- #
def test_deskew_corrects_skewed_page():
    page = _lined_page()
    skewed = page.rotate(4.0, resample=_bicubic(), expand=True, fillcolor="white")
    fixed = deskew(skewed)
    # A deskewed page has sharper horizontal structure -> higher row variance.
    before = pp._skew_score(ImageOps.grayscale(skewed))
    after = pp._skew_score(ImageOps.grayscale(fixed))
    assert after > before


def test_deskew_leaves_straight_page_alone():
    page = _lined_page()
    out = deskew(page)
    # A already-straight page should not be rotated (< min deskew angle) -> unchanged.
    assert out is page or out.size == page.size


def test_deskew_never_raises_on_tiny_image():
    tiny = Image.new("RGB", (3, 3), "white")
    # Must not raise; returns a usable image.
    assert deskew(tiny) is not None


# --------------------------------------------------------------------------- #
# Orientation (OSD)
# --------------------------------------------------------------------------- #
def test_orientation_applies_osd_rotation(monkeypatch):
    import pytesseract

    monkeypatch.setattr(
        pytesseract,
        "image_to_osd",
        lambda *a, **k: {"rotate": 90, "orientation_conf": 5.0},
    )
    img = Image.new("RGB", (200, 100), "white")
    out = correct_orientation(img)
    # A 90° rotation with expand swaps the dimensions.
    assert out.size == (100, 200)


def test_orientation_skips_low_confidence(monkeypatch):
    import pytesseract

    monkeypatch.setattr(
        pytesseract,
        "image_to_osd",
        lambda *a, **k: {"rotate": 90, "orientation_conf": 0.0},
    )
    img = Image.new("RGB", (200, 100), "white")
    out = correct_orientation(img)
    assert out.size == (200, 100)  # unchanged — confidence below floor


def test_orientation_noop_when_zero_rotate(monkeypatch):
    import pytesseract

    monkeypatch.setattr(
        pytesseract,
        "image_to_osd",
        lambda *a, **k: {"rotate": 0, "orientation_conf": 9.0},
    )
    img = Image.new("RGB", (200, 100), "white")
    assert correct_orientation(img) is img


def test_orientation_survives_osd_failure(monkeypatch):
    import pytesseract

    def _boom(*a, **k):
        raise pytesseract.TesseractError(1, "no osd traineddata")

    monkeypatch.setattr(pytesseract, "image_to_osd", _boom)
    img = Image.new("RGB", (200, 100), "white")
    # Best-effort: OSD failure -> image returned unchanged, no exception.
    assert correct_orientation(img) is img


# --------------------------------------------------------------------------- #
# Config gate — default OFF is a strict no-op (byte-identical behaviour).
# --------------------------------------------------------------------------- #
def test_prepare_default_config_is_noop():
    cfg = load_settings().extract  # committed settings.yaml: all F-8 flags off
    assert cfg.ocr_min_resolution == 0
    assert cfg.ocr_correct_orientation is False
    assert cfg.ocr_deskew is False
    img = Image.new("RGB", (120, 80), "white")
    assert prepare_for_ocr(img, cfg) is img  # same object -> guaranteed no change


def test_prepare_applies_enabled_steps():
    cfg = load_settings().extract
    # Enable only the resolution floor (no Tesseract needed).
    cfg.ocr_min_resolution = 400
    small = Image.new("RGB", (100, 80), "white")
    out = prepare_for_ocr(small, cfg)
    assert min(out.size) >= 400


# --------------------------------------------------------------------------- #
# Never-regress contract — preprocessing only ADDS a candidate image.
# --------------------------------------------------------------------------- #
def test_candidate_builder_adds_prepared_variant_when_enabled(monkeypatch):
    """When a preprocessing step changes the image, extract adds it as an extra
    OCR candidate image (never replaces raw). Proven by counting rendered variants."""
    import backend.extract as extract_mod

    cfg = load_settings().extract
    cfg.ocr_min_resolution = 4000  # force upscale so `prepared is not raw`

    raw = Image.new("RGB", (100, 80), "white")
    monkeypatch.setattr(extract_mod, "_render_page", lambda *a, **k: raw)

    seen: list = []

    def _fake_ocr_image(handle, image, cfg_, engine, psm=None, **kw):
        seen.append(image)
        from backend.models import ExtractedPage, PageModality

        return ExtractedPage(
            handle=handle,
            page_text="",
            layout=extract_mod.extract_layout_features("", cfg_),
            ocr_quality_score=0.1,
            extraction_method="ocr",
            modality=PageModality.HANDWRITTEN,
            handwritten_word_fraction=0.9,
        )

    monkeypatch.setattr(extract_mod, "_ocr_image", _fake_ocr_image)

    class _Eng:
        name = "stub"
        available = True
        supports_psm = True

        def recognize(self, *a, **k):
            from backend.ocr.base import OcrResult

            return OcrResult(engine="stub")

    from backend.models import PageHandle

    handle = PageHandle("f", "x.pdf", 1, source_file_path="x.pdf")
    # Single scale so we can count cleanly; raw + prepared = 2 distinct images/PSM.
    cfg.ocr_boost_scales = (2.0,)
    cfg.ocr_boost_psm_modes = (3,)
    cfg.ocr_boost_preprocess = False  # isolate the F-8 variant

    from pathlib import Path

    extract_mod._ocr_candidates(handle, Path("x.pdf"), 0, cfg, _Eng(), None)
    # raw + upscaled prepared = 2 images went to OCR at the single PSM.
    assert len(seen) == 2
