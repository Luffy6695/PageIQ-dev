"""Tesseract OCR engine (F-7) — the default; printed behaviour unchanged.

Wraps ``pytesseract.image_to_data`` exactly as the extract stage did before F-7, so
the printed-document path is byte-for-byte identical. Honours the ``psm`` hint (used
by the handwriting multi-PSM boost). Never raises: a missing Tesseract binary yields
an empty result (the caller degrades the page and keeps the batch moving).
"""
from __future__ import annotations

import logging

from backend.ocr.base import OcrEngine, OcrResult

logger = logging.getLogger(__name__)


class TesseractEngine(OcrEngine):
    """The classic Tesseract engine. Strong on printed text, weak on cursive."""

    def __init__(self, tesseract_cmd: str | None = None) -> None:
        # tesseract_cmd is resolved by backend.extract.ocr_available (which also sets
        # pytesseract's binary path); kept here only for the availability probe.
        self._tesseract_cmd = tesseract_cmd

    @property
    def name(self) -> str:
        return "tesseract"

    @property
    def supports_psm(self) -> bool:
        return True

    @property
    def available(self) -> bool:
        # Availability is owned by backend.extract.ocr_available (single source of
        # truth for binary resolution). Import locally to avoid a cycle.
        from backend.extract import ocr_available

        return ocr_available()

    def recognize(self, image, *, psm: int | None = None) -> OcrResult:
        import pytesseract

        config = f"--psm {psm}" if psm is not None else ""
        try:
            data = pytesseract.image_to_data(
                image, config=config, output_type=pytesseract.Output.DICT
            )
        except pytesseract.TesseractNotFoundError:
            logger.warning("tesseract: binary not found at recognize time")
            return OcrResult(engine=self.name)
        except Exception as exc:  # noqa: BLE001 - a bad image must not kill the batch
            logger.warning("tesseract: recognize failed (%s)", exc)
            return OcrResult(engine=self.name)

        texts = data.get("text", [])
        confs = data.get("conf", [])
        tokens: list[str] = []
        confidences: list[float] = []
        for t, c in zip(texts, confs):
            if not (t and t.strip()):
                continue
            tokens.append(t)
            try:
                confidences.append(float(c))
            except (TypeError, ValueError):
                confidences.append(-1.0)
        return OcrResult(tokens=tokens, confidences=confidences, engine=self.name)
