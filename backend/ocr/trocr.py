"""TrOCR handwriting OCR engine (F-7) — weights-gated, offline, optional.

Microsoft TrOCR is a transformer OCR model with handwriting-trained checkpoints
(``trocr-*-handwritten``). It reads cursive far better than Tesseract — the only
realistic way a page whose title Tesseract destroys (e.g. "Application For Disability
Retirement" → "wear fos V alo") can yield the keywords needed to classify.

Constraints honoured:

* **Offline / on-prem (G-2):** loads a LOCAL model snapshot only
  (``local_files_only=True``); never downloads at runtime. Unavailable (→ Tesseract
  fallback) when the weights path is missing.
* **Optional dependency:** torch + transformers are the ``handwriting`` extra, not a
  core dep. When they are not installed, this engine reports ``available = False`` and
  the pipeline uses Tesseract — so CI, the default install, and the offline container
  test are unaffected.
* **Lazy + safe:** the model loads on first use; any load/inference failure degrades
  to an empty result (the caller falls back), never raising into a batch.

TrOCR emits recognised **text** but not Tesseract-style per-word confidences. We derive
a REAL per-line confidence from the model's own decoder scores (``output_scores`` on
``generate``): the mean per-token probability of a line maps to a 0..100 confidence, so
a clean read scores high and a hallucinated / low-probability read scores low — which
lets the downstream OCR-quality gate flag a genuinely-bad HTR read as ``unreadable``
instead of trusting every HTR read blindly (F-6 audit fix). When scores are unavailable
(older transformers, a decode path that returns no scores) each token falls back to a
representative confidence (``TROCR_TOKEN_CONFIDENCE``) so behaviour degrades safely
rather than crashing. Either way the page is still routed to review by the normal (low)
classification confidence — never auto-approved purely on an unverifiable HTR read.
"""
from __future__ import annotations

import logging
import threading
from pathlib import Path

from backend.ocr.base import OcrEngine, OcrResult

logger = logging.getLogger(__name__)

# Representative per-token confidence for TrOCR output (0..100 scale). TrOCR gives no
# per-word confidence; this value keeps handwritten reads above the handwritten
# unreadable floor without implying printed-grade certainty. Tunable via config.
TROCR_TOKEN_CONFIDENCE = 70.0

# --------------------------------------------------------------------------- #
# Process-wide model cache.
#
# A FRESH TrocrEngine is built for every pipeline run (the orchestrator/worker/split
# construct engines per Pipeline() — see backend.ocr.factory). Loading the model in
# each one meant torch was imported and the ~1GB handwritten weights were read from
# disk via `from_pretrained` ONCE PER UPLOAD — minutes of CPU and a large memory
# spike. In the old synchronous request path that spike/latency got the worker killed
# (502 Bad Gateway) or timed out at the proxy (504). Caching the loaded
# (processor, model, torch, device) process-wide, keyed by (weights_path, device),
# means the heavy load happens AT MOST ONCE per process; every later run/instance is a
# dict hit. Warm it at server startup via `warmup()` so even the first upload is fast.
#
# The lock serialises the (slow) first load so two concurrent handwritten runs can't
# each load a full copy (which would double memory and risk OOM). A per-model
# inference lock (stored in the cache tuple) serialises generate() calls on the shared
# model — CPU inference is GIL-bound anyway, and a shared torch model is not
# guaranteed safe under concurrent forward passes.
# --------------------------------------------------------------------------- #
_MODEL_CACHE: dict[tuple[str, str], tuple] = {}
_MODEL_CACHE_LOCK = threading.Lock()


class TrocrEngine(OcrEngine):
    """Local TrOCR handwritten-text recogniser. Optional, weights-gated."""

    def __init__(
        self,
        weights_path: str | None,
        *,
        device: str = "auto",
        token_confidence: float = TROCR_TOKEN_CONFIDENCE,
        detect_psm: int = 11,
        max_lines: int = 40,
        max_new_tokens: int = 64,
    ) -> None:
        self._weights_path = weights_path
        self._device_pref = device
        self._token_confidence = token_confidence
        # Per-line generation cap. The transformers default (max_length=21) silently
        # truncates long handwritten title lines, dropping classifier keywords.
        self._max_new_tokens = max_new_tokens
        # TrOCR reads ONE line per pass and has no text detector. We use Tesseract to
        # find line bounding boxes (it locates text even where it can't read it), crop
        # each line, and TrOCR each crop. detect_psm is the Tesseract page-seg mode for
        # DETECTION (11 = sparse text, best at finding scattered handwritten lines).
        # max_lines caps per-page TrOCR passes so a noise-storm detection can't explode
        # runtime.
        self._detect_psm = detect_psm
        self._max_lines = max_lines
        self._model = None
        self._processor = None
        self._torch = None
        self._device = "cpu"
        self._infer_lock: threading.Lock | None = None  # shared per-model (from cache)
        self._loaded = False
        self._load_failed = False

    @property
    def name(self) -> str:
        return "trocr"

    @property
    def available(self) -> bool:
        """True only if a local weights dir exists AND torch/transformers import.

        Cheap probe (no model load): existence of the snapshot dir + importability of
        the optional deps. The heavy model load happens lazily on first ``recognize``.
        """
        if self._load_failed:
            return False
        if not self._weights_path or not Path(self._weights_path).exists():
            return False
        try:
            import torch  # noqa: F401, PLC0415
            import transformers  # noqa: F401, PLC0415
        except Exception:  # noqa: BLE001 - optional deps absent
            return False
        return True

    def _resolve_device(self, torch) -> str:
        pref = (self._device_pref or "auto").lower()
        cuda = bool(getattr(torch, "cuda", None)) and torch.cuda.is_available()
        if pref == "cpu":
            return "cpu"
        if pref == "cuda":
            return "cuda" if cuda else "cpu"
        return "cuda" if cuda else "cpu"

    def _cache_key(self) -> tuple[str, str]:
        return (str(self._weights_path), (self._device_pref or "auto").lower())

    def _adopt(self, cached: tuple) -> None:
        """Point this instance at an already-loaded, cached model bundle."""
        self._processor, self._model, self._torch, self._device, self._infer_lock = cached
        self._loaded = True

    def _ensure_loaded(self) -> bool:
        if self._loaded:
            return True
        if self._load_failed:
            return False
        key = self._cache_key()
        # Serialise the first load so concurrent runs share one model rather than each
        # loading a full copy (double memory / OOM risk). After that this is a fast hit.
        with _MODEL_CACHE_LOCK:
            cached = _MODEL_CACHE.get(key)
            if cached is not None:
                self._adopt(cached)
                return True
            try:
                import torch  # noqa: PLC0415
                from transformers import (  # noqa: PLC0415
                    TrOCRProcessor,
                    VisionEncoderDecoderModel,
                )

                device = self._resolve_device(torch)
                processor = TrOCRProcessor.from_pretrained(
                    self._weights_path, local_files_only=True
                )
                model = VisionEncoderDecoderModel.from_pretrained(
                    self._weights_path, local_files_only=True
                )
                model.eval()
                model.to(device)
                cached = (processor, model, torch, device, threading.Lock())
                _MODEL_CACHE[key] = cached
                self._adopt(cached)
                logger.info(
                    "trocr: loaded from %s on %s (cached process-wide)",
                    self._weights_path, device,
                )
                return True
            except Exception as exc:  # noqa: BLE001 - any failure -> degrade to fallback
                logger.warning(
                    "trocr: failed to load from %s (%s); handwriting will use Tesseract",
                    self._weights_path, exc,
                )
                self._load_failed = True
                return False

    def warmup(self) -> bool:
        """Eagerly load (and process-wide cache) the model — call at server startup.

        Pays the torch import + `from_pretrained` cost ONCE, at boot, instead of on the
        first handwritten page of the first upload. Returns True if the model is ready.
        Best-effort: a failure degrades exactly as a lazy load would (Tesseract
        fallback), so it never blocks startup with a hard error.
        """
        return self._ensure_loaded()

    def recognize(self, image, *, psm: int | None = None) -> OcrResult:  # noqa: ARG002
        """Recognise a page: detect text lines (Tesseract), TrOCR each line, join.

        TrOCR is a single-line recogniser with NO detection stage — fed a whole page
        it hallucinates. So we detect line boxes with Tesseract (which finds text even
        where it can't read it), crop each line, and TrOCR the crops. ``psm`` is
        ignored (detection uses ``detect_psm``). Any failure degrades to an empty
        result so the caller falls back to Tesseract.
        """
        if not self._ensure_loaded():
            return OcrResult(engine=self.name)
        try:
            rgb = image.convert("RGB")
        except Exception:  # noqa: BLE001
            return OcrResult(engine=self.name)

        line_boxes = self._detect_line_boxes(rgb)
        # No detectable lines -> read the whole image as a single line (best effort).
        crops = (
            [rgb.crop(b) for b in line_boxes]
            if line_boxes
            else [rgb]
        )
        crops = [
            c for c in crops[: self._max_lines] if c.width >= 8 and c.height >= 8
        ]

        tokens: list[str] = []
        confidences: list[float] = []
        # Each line yields (text, confidence); every word on the line inherits that
        # line's real (decoder-derived) confidence, so the page's mean OCR quality
        # reflects how confidently TrOCR actually read it (F-6 fix).
        for line_text, line_conf in self._read_lines(crops):
            words = [t for t in line_text.split() if t.strip()]
            tokens.extend(words)
            confidences.extend([line_conf] * len(words))
        return OcrResult(tokens=tokens, confidences=confidences, engine=self.name)

    def _read_lines(self, crops: list) -> list[tuple[str, float]]:
        """TrOCR every already-cropped line in ONE batched generate() pass.

        TrOCR reads one line per sequence, but a whole page's line-crops can be
        processed as a single batch — one ``generate()`` call instead of N — which is
        the dominant per-page cost on CPU. The processor pads the batch to the widest
        crop; decoding returns one string per crop, in order.

        Returns one ``(text, confidence)`` per crop. The confidence is derived from the
        model's own generation scores (mean per-token probability mapped to 0..100) so a
        low-probability / hallucinated read scores low and the downstream quality gate
        can flag it. When scores are unavailable it falls back to the representative
        constant. Any failure degrades to empty strings so a bad page never kills the
        batch (caller falls back). Returns ``[]`` for no crops.
        """
        if not crops:
            return []
        torch = self._torch
        try:
            pixel_values = self._processor(images=crops, return_tensors="pt").pixel_values
            pixel_values = pixel_values.to(self._device)
            # The model is shared process-wide (see _MODEL_CACHE); serialise forward
            # passes so two concurrent runs can't corrupt each other's generation.
            infer_lock = self._infer_lock or _MODEL_CACHE_LOCK
            with infer_lock, torch.no_grad():
                generated = self._model.generate(
                    pixel_values,
                    max_new_tokens=self._max_new_tokens,
                    output_scores=True,
                    return_dict_in_generate=True,
                )
            sequences = getattr(generated, "sequences", generated)
            texts = self._processor.batch_decode(sequences, skip_special_tokens=True)
            confs = self._sequence_confidences(generated, len(texts))
            return list(zip(texts, confs))
        except Exception as exc:  # noqa: BLE001 - a bad page must not kill the batch
            logger.debug("trocr: batched line recognize failed (%s)", exc)
            return [("", self._token_confidence)] * len(crops)

    def _sequence_confidences(self, generated, n: int) -> list[float]:
        """Per-sequence confidence (0..100) from the decoder scores in ``generated``.

        Uses ``compute_transition_scores`` when available (transformers >= 4.x) to get
        the per-token log-probabilities of the chosen tokens, then maps the mean
        per-token probability of each sequence to a 0..100 scale. Falls back to the
        representative constant for any sequence we cannot score (or if the whole
        computation is unavailable), so this never raises into the batch.
        """
        torch = self._torch
        fallback = [self._token_confidence] * n
        scores = getattr(generated, "scores", None)
        sequences = getattr(generated, "sequences", None)
        if not scores or sequences is None:
            return fallback
        try:
            transition = self._model.compute_transition_scores(
                sequences, scores, normalize_logits=True
            )
        except Exception as exc:  # noqa: BLE001 - degrade to representative confidence
            logger.debug("trocr: transition-score computation unavailable (%s)", exc)
            return fallback

        out: list[float] = []
        for row in transition:
            try:
                # row = per-token log-probs (padded steps are -inf); keep the finite
                # ones and average their exp() to a mean per-token probability.
                finite = row[torch.isfinite(row)]
                if finite.numel() == 0:
                    out.append(self._token_confidence)
                    continue
                mean_prob = float(finite.exp().mean().item())
                out.append(max(0.0, min(100.0, mean_prob * 100.0)))
            except Exception:  # noqa: BLE001 - per-row safety
                out.append(self._token_confidence)
        # Guard against a length mismatch (should not happen) by padding/truncating.
        if len(out) < n:
            out.extend([self._token_confidence] * (n - len(out)))
        return out[:n]

    def _detect_line_boxes(self, rgb) -> list[tuple[int, int, int, int]]:
        """Line bounding boxes via Tesseract detection (sparse-text PSM).

        Groups Tesseract word boxes by (block, paragraph, line) into one box per line,
        padded slightly, ordered top-to-bottom. Returns an empty list if Tesseract is
        unavailable or finds nothing (caller then reads the whole image). Never raises.
        """
        try:
            import pytesseract
            from PIL import ImageOps
        except Exception:  # noqa: BLE001
            return []
        try:
            # Light preprocessing helps Tesseract's detector find faint handwriting.
            det_img = ImageOps.autocontrast(ImageOps.grayscale(rgb), cutoff=2)
            data = pytesseract.image_to_data(
                det_img,
                config=f"--psm {self._detect_psm}",
                output_type=pytesseract.Output.DICT,
            )
        except Exception as exc:  # noqa: BLE001 - detection failure -> whole-image read
            logger.debug("trocr: line detection failed (%s)", exc)
            return []

        groups: dict[tuple, list[int]] = {}
        n = len(data.get("level", []))
        for i in range(n):
            if data["level"][i] != 5:  # 5 = word box
                continue
            w, h = data["width"][i], data["height"][i]
            if w <= 0 or h <= 0:
                continue
            key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
            x, y = data["left"][i], data["top"][i]
            b = groups.get(key)
            if b is None:
                groups[key] = [x, y, x + w, y + h]
            else:
                b[0] = min(b[0], x)
                b[1] = min(b[1], y)
                b[2] = max(b[2], x + w)
                b[3] = max(b[3], y + h)

        pad = 6
        boxes: list[tuple[int, int, int, int]] = []
        for b in groups.values():
            boxes.append(
                (
                    max(0, b[0] - pad),
                    max(0, b[1] - pad),
                    min(rgb.width, b[2] + pad),
                    min(rgb.height, b[3] + pad),
                )
            )
        boxes.sort(key=lambda bb: bb[1])  # top-to-bottom reading order
        return boxes
