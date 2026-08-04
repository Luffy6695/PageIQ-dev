"""OCR engine interface + result type (F-7 swap point).

Every OCR engine implements :meth:`OcrEngine.recognize`, returning an
:class:`OcrResult` (text tokens + per-word confidences). The extract stage converts
that into an :class:`~backend.models.ExtractedPage`, so modality detection, quality
scoring, and layout extraction live in exactly one place regardless of which engine
produced the text.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass(frozen=True)
class OcrResult:
    """Engine-agnostic OCR output for one image.

    * ``tokens`` — recognised word tokens, in reading order (whitespace-split is
      fine; the extract stage joins/normalises them).
    * ``confidences`` — per-token confidence on Tesseract's 0..100 scale (so the
      existing quality/modality code needs no change). An engine that has no true
      per-word confidence (e.g. TrOCR) supplies a single representative value per
      token; ``-1`` marks a non-text box (dropped by scoring), matching Tesseract.
    * ``engine`` — short engine id for logging/audit (e.g. ``"tesseract"``).
    """

    tokens: list[str] = field(default_factory=list)
    confidences: list[float] = field(default_factory=list)
    engine: str = ""

    @property
    def text(self) -> str:
        """Normalised single-line page text (collapsed whitespace)."""
        return " ".join(" ".join(t for t in self.tokens if t and t.strip()).split())


class OcrEngine(ABC):
    """A pluggable OCR engine (Tesseract, TrOCR, ...). The sole C2 OCR contact point."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Short engine identifier for logs / audit."""

    @property
    @abstractmethod
    def available(self) -> bool:
        """True if this engine can actually run (binary/weights/deps present).

        Checked before use so an unavailable engine is skipped (the caller falls
        back to Tesseract) rather than raising into a batch run.
        """

    @property
    def supports_psm(self) -> bool:
        """Whether ``recognize`` honours the ``psm`` hint (Tesseract does; HTR does not)."""
        return False

    @abstractmethod
    def recognize(self, image, *, psm: int | None = None) -> OcrResult:
        """Recognise text in a PIL ``image``. Must not raise for a valid image —
        an engine that cannot run returns an empty :class:`OcrResult`."""
