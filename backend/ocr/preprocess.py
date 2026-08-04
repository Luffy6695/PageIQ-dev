"""Image preprocessing for OCR (F-8) — Pillow-only, offline, fallback-safe.

Handwritten phone-photo scans fail OCR for reasons the render/engine stages cannot
fix: the page is rotated 90/180°, the scan is skewed a few degrees, or the source
page is physically small so it rasterises to too few pixels for the recogniser. This
module supplies three cheap, dependency-light corrections that feed the EXISTING OCR
candidate machinery (:func:`backend.extract._ocr_candidates`), so the classifier-backed
selector still keeps whichever variant reads best — a correction that does not help a
given page is simply never selected, so it can only improve, never regress.

Design constraints (mirrors the rest of the OCR stack):

* **No new dependency.** Orientation uses Tesseract OSD (``pytesseract`` is already a
  dependency); deskew and resolution use Pillow only. No OpenCV / scikit-image — the
  offline on-prem install (G-2) and cross-platform packaging stay unchanged.
* **Offline / deterministic.** No network, no randomness; the same image yields the
  same output. OSD is a local Tesseract call.
* **Never raises into OCR.** Every function is best-effort: any failure (Tesseract
  missing, tiny image, PIL edge case) returns the input image unchanged and logs at
  debug. A batch never dies in preprocessing.
* **Config-gated.** Each step is toggled from :class:`~backend.config.ExtractConfig`
  so an operator can disable any of them per deployment without code changes; all
  default OFF except the resolution floor, so existing behaviour is unchanged until
  opted in.
"""
from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def _resample(name: str):
    """Resolve a Pillow resampling filter by name, robust across Pillow versions.

    Pillow moved the filter constants onto ``Image.Resampling`` (an IntEnum) whose
    integer values are NOT in filter-quality order (LANCZOS == 1), so passing a bare
    integer is a portability trap — ``rotate`` even rejects LANCZOS. Resolve by name
    from ``Image.Resampling`` (new) or the module-level constant (old), falling back
    to BILINEAR, so callers never pass a magic number.
    """
    from PIL import Image  # noqa: PLC0415

    resampling = getattr(Image, "Resampling", Image)
    return getattr(resampling, name, getattr(resampling, "BILINEAR"))

# Orientation is only corrected when Tesseract's OSD reports at least this much
# confidence in the detected rotation. Below it the signal is noise (blank/scarce
# pages give low-confidence OSD), so the image is left as-is rather than risk
# rotating a correctly-oriented page into garbage.
_MIN_OSD_CONFIDENCE = 1.0

# Deskew searches candidate angles in [-_MAX_DESKEW_DEG, +_MAX_DESKEW_DEG]. A real
# scan skew is small; a large "correction" means the projection score was misled
# (e.g. by a form's ruled lines), so we cap it and never rotate beyond this.
_MAX_DESKEW_DEG = 8.0
# Coarse then fine angle steps for the projection-profile search (degrees).
_DESKEW_COARSE_STEP = 1.0
_DESKEW_FINE_STEP = 0.2
# A deskew smaller than this is not worth the resample cost / rounding noise.
_MIN_DESKEW_DEG = 0.3


def correct_orientation(pil):
    """Rotate ``pil`` upright using Tesseract OSD (0/90/180/270°). Best-effort.

    Tesseract's Orientation-and-Script-Detection reports the rotation needed to make
    text upright and a confidence. We apply it only above :data:`_MIN_OSD_CONFIDENCE`
    (a low-confidence OSD on a sparse handwritten page is unreliable and could rotate
    a correct page). Returns the input unchanged if pytesseract/Tesseract are absent,
    OSD fails, or no rotation is needed. Never raises.
    """
    try:
        import pytesseract  # noqa: PLC0415 - optional at call time
    except Exception:  # noqa: BLE001 - pytesseract not importable
        return pil
    try:
        osd = pytesseract.image_to_osd(pil, output_type=pytesseract.Output.DICT)
    except Exception as exc:  # noqa: BLE001 - OSD unavailable (e.g. no osd traineddata)
        logger.debug("preprocess: OSD failed (%s); orientation left unchanged", exc)
        return pil
    try:
        rotate = int(osd.get("rotate", 0)) % 360
        conf = float(osd.get("orientation_conf", 0.0))
    except (TypeError, ValueError):
        return pil
    if rotate == 0 or conf < _MIN_OSD_CONFIDENCE:
        return pil
    try:
        # OSD 'rotate' is the clockwise degrees to apply to make text upright;
        # PIL rotate is counter-clockwise, so negate. expand=True keeps all pixels.
        out = pil.rotate(-rotate, expand=True, fillcolor="white")
        logger.debug("preprocess: rotated %d° (OSD conf %.1f)", rotate, conf)
        return out
    except Exception as exc:  # noqa: BLE001
        logger.debug("preprocess: rotate failed (%s)", exc)
        return pil


def _skew_score(gray) -> float:
    """Row-variance of the ink profile — peaks when text lines are horizontal.

    Sums dark-pixel counts per row and returns the variance of that profile. A
    correctly-deskewed page has text packed into distinct rows (high row-to-row
    variance); a skewed page smears ink across rows (low variance).

    Uses a numpy fast path when numpy is importable (audit F-7: the pure-Python double
    loop is ~17M interpreted pixel reads per page across the angle search). Falls back
    to a stdlib-only loop when numpy is absent, so the offline/torch-free container
    (G-2) still works — both paths compute the same statistic.
    """
    w, h = gray.size
    if w == 0 or h == 0:
        return 0.0
    try:
        import numpy as np  # noqa: PLC0415 - optional fast path

        arr = np.asarray(gray, dtype=np.uint8)
        if arr.ndim != 2:  # unexpected mode; let the fallback handle it
            raise ValueError("expected 2-D grayscale array")
        # Dark = ink; count ink pixels per row, then take the row-profile variance.
        row_counts = (arr < 128).sum(axis=1).astype(np.float64)
        return float(row_counts.var())
    except Exception:  # noqa: BLE001 - numpy missing / any edge case -> pure fallback
        pass

    # Downscale wide pages for speed; row structure survives horizontal shrink.
    px = gray.load()
    row_counts = [0] * h
    # Sample columns (stride) so the score is cheap on large renders.
    stride = max(1, w // 400)
    for y in range(h):
        c = 0
        for x in range(0, w, stride):
            if px[x, y] < 128:  # dark = ink
                c += 1
        row_counts[y] = c
    n = len(row_counts)
    mean = sum(row_counts) / n
    return sum((c - mean) ** 2 for c in row_counts) / n


def deskew(pil):
    """Correct small scan skew by maximising the horizontal ink projection. Best-effort.

    Converts to grayscale, searches candidate angles in ±:data:`_MAX_DESKEW_DEG`
    (coarse then fine) for the rotation whose row-variance profile is sharpest
    (text lines most horizontal), and applies it if it exceeds :data:`_MIN_DESKEW_DEG`.
    Pillow-only. Returns the input unchanged on any failure or a negligible angle.
    """
    try:
        from PIL import ImageOps  # noqa: PLC0415

        gray = ImageOps.grayscale(pil)
    except Exception as exc:  # noqa: BLE001
        logger.debug("preprocess: deskew grayscale failed (%s)", exc)
        return pil

    def best_angle(candidates, base):
        best_a, best_s = base, None
        for a in candidates:
            try:
                rotated = gray.rotate(a, resample=_resample("BILINEAR"), fillcolor=255)
            except Exception:  # noqa: BLE001
                continue
            s = _skew_score(rotated)
            if best_s is None or s > best_s:
                best_s, best_a = s, a
        return best_a

    try:
        coarse = [
            i * _DESKEW_COARSE_STEP
            for i in range(
                int(-_MAX_DESKEW_DEG / _DESKEW_COARSE_STEP),
                int(_MAX_DESKEW_DEG / _DESKEW_COARSE_STEP) + 1,
            )
        ]
        a0 = best_angle(coarse, 0.0)
        fine = [
            round(a0 + i * _DESKEW_FINE_STEP, 2)
            for i in range(
                int(-_DESKEW_COARSE_STEP / _DESKEW_FINE_STEP),
                int(_DESKEW_COARSE_STEP / _DESKEW_FINE_STEP) + 1,
            )
        ]
        angle = best_angle(fine, a0)
    except Exception as exc:  # noqa: BLE001
        logger.debug("preprocess: deskew search failed (%s)", exc)
        return pil

    if abs(angle) < _MIN_DESKEW_DEG:
        return pil
    try:
        out = pil.rotate(angle, resample=_resample("BICUBIC"), expand=True, fillcolor="white")
        logger.debug("preprocess: deskewed %.1f°", angle)
        return out
    except Exception as exc:  # noqa: BLE001
        logger.debug("preprocess: deskew rotate failed (%s)", exc)
        return pil


def ensure_min_resolution(pil, min_side: int):
    """Upscale so the SHORTER side is at least ``min_side`` px. Best-effort.

    A physically small source page rendered at a fixed scale can be too few pixels
    for reliable OCR; this floors the resolution by upscaling with LANCZOS (aspect
    preserved). Never DOWN-scales (would lose detail). Returns the input unchanged if
    ``min_side`` <= 0, the image already meets it, or resizing fails.
    """
    if min_side <= 0:
        return pil
    try:
        w, h = pil.size
        short = min(w, h)
        if short <= 0 or short >= min_side:
            return pil
        factor = min_side / short
        new_size = (max(1, round(w * factor)), max(1, round(h * factor)))
        out = pil.resize(new_size, resample=_resample("LANCZOS"))
        logger.debug("preprocess: upscaled %s -> %s (min_side %d)", (w, h), new_size, min_side)
        return out
    except Exception as exc:  # noqa: BLE001
        logger.debug("preprocess: resolution normalize failed (%s)", exc)
        return pil


def prepare_for_ocr(pil, cfg):
    """Apply the config-enabled preprocessing chain to a rendered page. Best-effort.

    Order matters: resolution floor first (so OSD/deskew work on enough pixels),
    then orientation (coarse 90° correction), then deskew (fine angle). Each step is
    individually gated by ``cfg`` and each is a no-op on failure, so the function
    always returns a usable image. Feeds the existing OCR candidate builder; the
    classifier-backed selector still decides whether the preprocessed read wins.
    """
    out = pil
    if getattr(cfg, "ocr_min_resolution", 0):
        out = ensure_min_resolution(out, cfg.ocr_min_resolution)
    if getattr(cfg, "ocr_correct_orientation", False):
        out = correct_orientation(out)
    if getattr(cfg, "ocr_deskew", False):
        out = deskew(out)
    return out
