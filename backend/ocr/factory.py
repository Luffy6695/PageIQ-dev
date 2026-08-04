"""OCR engine selection (F-7).

Two engines are chosen at startup from ``settings.extract`` (mirroring the classifier
factory): the **base** engine for all pages (default Tesseract) and an optional
**handwriting** engine used for detected handwritten/mixed pages when it is available.
Selection never raises — an unavailable specialised engine degrades to Tesseract so a
batch always keeps moving. ``HANDWRITING_ENGINE_ENV`` overrides the configured
handwriting engine for a run (e.g. force ``tesseract`` to disable HTR).
"""
from __future__ import annotations

import logging
import os

from backend.errors import HandwritingEngineUnavailableError
from backend.ocr.base import OcrEngine
from backend.ocr.tesseract import TesseractEngine
from backend.ocr.trocr import TrocrEngine

logger = logging.getLogger(__name__)

HANDWRITING_ENGINE_ENV = "HANDWRITING_OCR_ENGINE"
# F-10: when set truthy, a configured-but-unavailable 'trocr' engine is a hard error
# instead of a silent Tesseract fallback. Use in production runs where the fallback
# would be an INVISIBLE accuracy regression (handwritten pages read differently) that
# must not pass unnoticed. Default (unset) keeps the degrade-and-keep-moving behaviour.
STRICT_HTR_ENV = "STRICT_HTR"


def _strict_htr() -> bool:
    return os.environ.get(STRICT_HTR_ENV, "").strip().lower() in ("1", "true", "yes", "on")

# Names accepted for the handwriting engine. "tesseract" means "no specialised HTR"
# (use the base engine for handwriting too). "none" is a synonym for that.
_HANDWRITING_ENGINES = {"trocr", "tesseract", "none"}


def supported_engines() -> list[str]:
    """Handwriting-engine names accepted in config / the override env var."""
    return sorted(_HANDWRITING_ENGINES)


def build_ocr_engine(cfg) -> OcrEngine:
    """The base OCR engine used for every page (Tesseract today).

    ``cfg`` is an :class:`~backend.config.ExtractConfig`. Kept a function (not a
    constant) so a future base-engine choice is a one-line change here, matching the
    classifier factory's Open/Closed shape.
    """
    return TesseractEngine(tesseract_cmd=getattr(cfg, "tesseract_cmd", None))


def build_handwriting_engine(cfg) -> OcrEngine | None:
    """The engine used for handwritten/mixed pages, or ``None`` to use the base engine.

    Selection order: ``HANDWRITING_OCR_ENGINE`` env var -> ``cfg.handwriting_ocr_engine``
    -> ``"tesseract"``. When ``trocr`` is selected it is returned only if actually
    available (local weights + torch present); otherwise we log and return ``None`` so
    the caller falls back to the base engine. ``tesseract``/``none`` -> ``None`` (no
    specialised HTR; the base engine handles handwriting via the multi-PSM boost).
    """
    name = (
        os.environ.get(HANDWRITING_ENGINE_ENV)
        or getattr(cfg, "handwriting_ocr_engine", None)
        or "tesseract"
    ).strip().lower()

    if name in ("tesseract", "none"):
        return None
    if name != "trocr":
        logger.warning(
            "unknown handwriting OCR engine %r (supported: %s); using Tesseract",
            name, ", ".join(supported_engines()),
        )
        return None

    engine = TrocrEngine(
        getattr(cfg, "trocr_weights_path", None),
        device=getattr(cfg, "trocr_device", "auto"),
        detect_psm=getattr(cfg, "trocr_detect_psm", 11),
        max_lines=getattr(cfg, "trocr_max_lines", 40),
        max_new_tokens=getattr(cfg, "trocr_max_new_tokens", 64),
    )
    if not engine.available:
        # 'trocr' was EXPLICITLY selected but can't run — warn loudly. This is the
        # exact condition that made classification differ silently between a dev box
        # (weights present) and CI (weights absent): the pipeline degrades to
        # Tesseract, which reads handwritten pages differently, shifting predictions
        # with no visible signal. Surfacing it at WARNING makes that divergence
        # diagnosable instead of invisible. (Selection still degrades rather than
        # raising, so a batch always keeps moving — G-2/F-7 contract.)
        msg = (
            f"handwriting OCR engine 'trocr' was configured but is UNAVAILABLE "
            f"(no local weights at {getattr(cfg, 'trocr_weights_path', None)!r}, or "
            f"torch/transformers not installed). Handwritten pages will use Tesseract "
            f"instead — classification of handwritten/mixed pages may differ from a "
            f"host where TrOCR is present. Provision the weights or set "
            f"handwriting_ocr_engine=tesseract to make this deterministic."
        )
        if _strict_htr():
            # F-10: fail fast in strict mode so a prod run never silently degrades.
            raise HandwritingEngineUnavailableError(msg)
        logger.warning("%s", msg)
        return None
    # F-10: surface the resolved engine at INFO so an operator can confirm from the
    # logs that TrOCR actually loaded on this host (not silently fell back).
    logger.info(
        "handwriting OCR engine 'trocr' is ACTIVE (weights=%r, device=%s)",
        getattr(cfg, "trocr_weights_path", None),
        getattr(cfg, "trocr_device", "auto"),
    )
    return engine
