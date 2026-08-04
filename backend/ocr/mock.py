"""Deterministic mock HTR engine (F-7) — for testing the handwriting path offline.

Stands in for TrOCR where torch and model weights are unavailable (CI, the offline
container test, this dev environment). It exercises the exact engine-selection and
extract wiring a real HTR model would, without any heavy dependency, so the
integration is fully unit-tested even though real TrOCR accuracy can only be
validated where weights are provisioned.

The recognised text is supplied by a ``recognizer`` callable (image -> str); the
default returns empty (a "reads nothing" engine). Tests inject a callable that
returns clean text to simulate a handwriting model successfully reading a page whose
title Tesseract mangles.
"""
from __future__ import annotations

from collections.abc import Callable

from backend.ocr.base import OcrEngine, OcrResult

# Mirrors TrOCR's representative confidence (0..100) so a mock read is treated the
# same as a real HTR read by the downstream quality/modality logic.
MOCK_TOKEN_CONFIDENCE = 70.0


class MockHtrEngine(OcrEngine):
    """A deterministic, dependency-free HTR stand-in.

    ``recognizer`` maps a PIL image to recognised text; ``available`` is fixed at
    construction. With the default recognizer it reads nothing (so it never changes
    outcomes unless a test wires in real text), which keeps it safe to register as a
    default handwriting engine in environments without a real model.
    """

    def __init__(
        self,
        recognizer: Callable[[object], str] | None = None,
        *,
        available: bool = True,
        token_confidence: float = MOCK_TOKEN_CONFIDENCE,
    ) -> None:
        self._recognizer = recognizer or (lambda _image: "")
        self._available = available
        self._token_confidence = token_confidence

    @property
    def name(self) -> str:
        return "mock-htr"

    @property
    def available(self) -> bool:
        return self._available

    def recognize(self, image, *, psm: int | None = None) -> OcrResult:  # noqa: ARG002
        try:
            text = self._recognizer(image) or ""
        except Exception:  # noqa: BLE001 - a bad recognizer must not crash extract
            text = ""
        tokens = text.split()
        confidences = [self._token_confidence] * len(tokens)
        return OcrResult(tokens=tokens, confidences=confidences, engine=self.name)
