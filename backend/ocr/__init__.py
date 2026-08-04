"""C2 OCR engines (F-7) — pluggable handwritten/printed text recognition.

The extract stage (:mod:`backend.extract`) historically called Tesseract directly.
F-7 puts a small **engine interface** between extract and the concrete OCR so a
handwriting-specialised recogniser (TrOCR) can be dropped in for handwritten pages
without touching the modality-detection, quality-scoring, multi-PSM boosting, or
classification logic — exactly the swap-point pattern the classifier already uses
(``CLASSIFIER_IMPL``).

Design (mirrors ``backend.classify``):

* :class:`OcrEngine` — the interface. ``recognize(image, psm) -> OcrResult`` returns
  raw text + per-word confidences; the extract stage turns that into an
  ``ExtractedPage`` (so modality/quality/layout stay in one place).
* :class:`OcrResult` — engine-agnostic output (text tokens + confidences 0..100,
  Tesseract's scale, so the existing quality/modality code is unchanged).
* :class:`TesseractEngine` — wraps the current ``pytesseract.image_to_data`` path
  (default; printed behaviour byte-for-byte unchanged).
* :class:`TrocrEngine` — Microsoft TrOCR handwritten model, **weights-gated**: it
  loads a LOCAL model snapshot only (offline/G-2) and is unavailable (falls back to
  Tesseract) when torch/transformers or the weights are absent. Reads cursive far
  better than Tesseract — the only realistic way pages whose title Tesseract destroys
  can classify.
* :class:`MockHtrEngine` — deterministic, dependency-free stand-in used to test the
  HTR integration path without torch or weights (CI/offline).

:func:`build_ocr_engine` / :func:`build_handwriting_engine` select engines from
config, degrading to Tesseract (never raising) when a specialised engine is
unavailable, so a batch always keeps moving.
"""
from backend.ocr.base import OcrEngine, OcrResult
from backend.ocr.factory import (
    HANDWRITING_ENGINE_ENV,
    build_handwriting_engine,
    build_ocr_engine,
    supported_engines,
)
from backend.ocr.mock import MockHtrEngine
from backend.ocr.tesseract import TesseractEngine
from backend.ocr.trocr import TrocrEngine

__all__ = [
    "OcrEngine",
    "OcrResult",
    "TesseractEngine",
    "TrocrEngine",
    "MockHtrEngine",
    "build_ocr_engine",
    "build_handwriting_engine",
    "supported_engines",
    "HANDWRITING_ENGINE_ENV",
]
