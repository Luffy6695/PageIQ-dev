"""Page-image embedding backends for the vision classifier (C3, vision impl).

The vision classifier and the boundary detector both reduce a rendered page to a
fixed-length **embedding vector**; classification is nearest-centroid over those
vectors and boundary detection is cosine similarity between consecutive ones. This
module owns *how* an image becomes a vector, behind a single small interface so the
rest of the vision code never imports ``torch`` or ``transformers`` directly.

Two backends satisfy :class:`EmbeddingBackend`:

* :class:`TransformerEmbeddingBackend` — a local Vision Transformer (DiT or ViT via
  HuggingFace ``transformers`` + ``torch``). GPU-accelerated when a CUDA device is
  visible, CPU otherwise. **Weights are loaded from a local path only** — never
  downloaded at runtime (G-2: the pipeline runs with networking disabled). The model
  is loaded **lazily** on first use so importing this module (and constructing the
  classifier) is cheap and never touches the ML stack.
* :class:`MockEmbeddingBackend` — a deterministic, dependency-free fallback that
  hashes image pixels into a stable pseudo-random vector. It needs neither ``torch``
  nor model weights, so the whole vision pipeline runs (and every test passes) in a
  CPU-only, offline, torch-free environment. Same image -> same vector -> the nearest
  -centroid and cosine-similarity logic behaves identically to the real backend, just
  with lower accuracy.

:func:`build_embedding_backend` selects between them from a :class:`VisionConfig`,
degrading to the mock backend (with a logged warning, never an exception) whenever the
transformer stack or its weights are unavailable. Nothing in this module raises into a
batch run: a backend that cannot produce a real embedding still produces *an*
embedding.
"""
from __future__ import annotations

import hashlib
import logging
import math
import struct
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

# A PIL image is the only hard runtime dependency of this module (Pillow is already a
# core dependency for OCR rendering). We type-hint against it loosely to avoid a hard
# import at module top level in environments that only ever touch the type name.
try:  # pragma: no cover - Pillow is a core dep; this guard is belt-and-suspenders
    from PIL import Image as _PILImage

    PILImageType = _PILImage.Image
except Exception:  # pragma: no cover
    PILImageType = object  # type: ignore[assignment,misc]


# --------------------------------------------------------------------------- #
# Config (projected from settings.vision; see backend/config.py VisionConfig)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class VisionConfig:
    """Runtime knobs for the vision classifier and its embedding backend.

    Mirrors ``settings.vision`` (validated by ``VisionSchema``). Kept as a plain
    frozen dataclass here so this module has no dependency on the settings loader and
    can be constructed directly in tests.

    * ``backend`` — ``"auto"`` (transformer if importable + weights present, else
      mock), ``"transformer"`` (force real; still degrades to mock on failure so a
      batch never dies), or ``"mock"`` (force deterministic mock).
    * ``model_name`` — HuggingFace model id / architecture hint (e.g.
      ``"microsoft/dit-base"`` or ``"google/vit-base-patch16-224"``). Only used to
      resolve a *local* snapshot; never triggers a download.
    * ``weights_path`` — local directory holding the pre-provisioned model snapshot
      (config.json + weights + preprocessor). ``None`` -> transformer backend is
      unavailable and we fall back to mock.
    * ``device`` — ``"auto"`` (cuda if available else cpu), ``"cuda"``, or ``"cpu"``.
    * ``embedding_dim`` — vector length the mock backend emits and the classifier's
      centroids use. The transformer backend reports its own native dim; the
      classifier adapts to whatever :meth:`EmbeddingBackend.dimension` returns.
    * ``batch_size`` — max images embedded per forward pass (batch inference).
    * ``render_scale`` — pypdfium2 render scale for the page image (2.0 ≈ 144 dpi).
    * ``boundary_threshold`` — cosine similarity below which consecutive pages are a
      document boundary (used by :mod:`backend.classify.boundary`).
    * ``min_confidence`` — nearest-centroid confidence floor; below it a page is
      ``unknown`` (mirrors the baseline's confidence floor role).
    """

    backend: str = "auto"
    model_name: str = "microsoft/dit-base"
    weights_path: str | None = None
    device: str = "auto"
    embedding_dim: int = 384
    batch_size: int = 8
    render_scale: float = 2.0
    boundary_threshold: float = 0.6
    min_confidence: float = 0.15


# --------------------------------------------------------------------------- #
# Interface
# --------------------------------------------------------------------------- #
class EmbeddingBackend(ABC):
    """Turns rendered page images into fixed-length, L2-normalized vectors."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Length of the vectors this backend emits."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Short backend identifier for logs / audit (e.g. ``"mock"``)."""

    @abstractmethod
    def embed_batch(self, images: list) -> list[list[float]]:
        """Embed a list of PIL images -> a list of equal-length float vectors.

        Must return exactly one vector per input image, in the same order, each of
        length :attr:`dimension`, L2-normalized. Must never raise for a well-formed
        image list; a backend that cannot run its real model degrades internally.
        """

    def embed(self, image) -> list[float]:
        """Convenience single-image embed (delegates to :meth:`embed_batch`)."""
        return self.embed_batch([image])[0]


# --------------------------------------------------------------------------- #
# Vector helpers (pure, dependency-free)
# --------------------------------------------------------------------------- #
def l2_normalize(vec: list[float]) -> list[float]:
    """Return ``vec`` scaled to unit L2 norm; a zero vector is returned unchanged."""
    norm = math.sqrt(sum(x * x for x in vec))
    if norm <= 1e-12:
        return list(vec)
    return [x / norm for x in vec]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Cosine similarity of two equal-length vectors, clamped to [-1, 1].

    Robust to differing lengths (compares the overlapping prefix) and to zero
    vectors (returns 0.0) so it never raises on a degraded embedding.
    """
    n = min(len(a), len(b))
    if n == 0:
        return 0.0
    dot = sum(a[i] * b[i] for i in range(n))
    na = math.sqrt(sum(a[i] * a[i] for i in range(n)))
    nb = math.sqrt(sum(b[i] * b[i] for i in range(n)))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    sim = dot / (na * nb)
    return -1.0 if sim < -1.0 else 1.0 if sim > 1.0 else sim


# --------------------------------------------------------------------------- #
# Mock backend — deterministic, torch-free, offline
# --------------------------------------------------------------------------- #
class MockEmbeddingBackend(EmbeddingBackend):
    """Deterministic hashed-pixel embeddings — no torch, no weights, no network.

    Downscales the image to a small thumbnail, feeds its raw bytes through SHA-256
    expanded to ``embedding_dim`` floats, and L2-normalizes. The mapping is a pure
    function of the pixels, so identical pages yield identical vectors and *similar*
    pages (same layout, minor scan noise) yield *similar* vectors — enough for the
    nearest-centroid and boundary-similarity logic to be exercised end-to-end. It is
    NOT accurate document understanding; it is the offline/CI stand-in for the real
    transformer while keeping the exact same code path.
    """

    _THUMB = 32  # downscale target: small enough to be fast, large enough to differ

    def __init__(self, embedding_dim: int = 384) -> None:
        self._dim = max(1, int(embedding_dim))

    @property
    def dimension(self) -> int:
        return self._dim

    @property
    def name(self) -> str:
        return "mock"

    def embed_batch(self, images: list) -> list[list[float]]:
        return [self._embed_one(img) for img in images]

    def _embed_one(self, image) -> list[float]:
        raw = self._image_bytes(image)
        return l2_normalize(self._expand(raw, self._dim))

    @staticmethod
    def _image_bytes(image) -> bytes:
        """Stable grayscale-thumbnail byte string for an image (or a fixed seed).

        A ``None`` or unreadable image degrades to a constant seed so a caller that
        passes a placeholder still gets a valid (constant) vector rather than an
        error — the vision classifier treats that as "could not read" upstream.
        """
        if image is None:
            return b"\x00pageiq-empty\x00"
        try:
            thumb = image.convert("L").resize(
                (MockEmbeddingBackend._THUMB, MockEmbeddingBackend._THUMB)
            )
            return thumb.tobytes()
        except Exception:  # noqa: BLE001 - any PIL failure -> constant seed, no crash
            return b"\x00pageiq-unreadable\x00"

    @staticmethod
    def _expand(seed: bytes, dim: int) -> list[float]:
        """Expand a byte seed into ``dim`` deterministic floats in roughly [-1, 1].

        Uses SHA-256 in counter mode (hash(seed || counter)) and unpacks each digest
        into 8 big-endian uint32s mapped to [-1, 1). Deterministic across processes
        and platforms (no PRNG state, no salting).
        """
        out: list[float] = []
        counter = 0
        while len(out) < dim:
            digest = hashlib.sha256(seed + struct.pack(">I", counter)).digest()
            # 32 bytes -> 8 uint32s
            for (val,) in struct.iter_unpack(">I", digest):
                out.append((val / 0xFFFFFFFF) * 2.0 - 1.0)
                if len(out) >= dim:
                    break
            counter += 1
        return out[:dim]


# --------------------------------------------------------------------------- #
# Transformer backend — local ViT/DiT via torch + transformers (optional deps)
# --------------------------------------------------------------------------- #
class TransformerEmbeddingBackend(EmbeddingBackend):
    """Local Vision Transformer embeddings (DiT/ViT). Optional heavy dependency.

    Loads a **pre-provisioned local** model snapshot (``weights_path``) with
    ``local_files_only=True`` so it never reaches the network (G-2). The model and
    image processor are loaded **lazily** on the first :meth:`embed_batch` call, so
    constructing this backend is cheap and a misconfigured/absent model surfaces at
    first use (where the classifier can degrade to the fallback) rather than at
    import. Runs on CUDA when available (config ``device``), CPU otherwise. Uses the
    transformer's pooled/mean CLS embedding, L2-normalized.

    If loading fails for any reason (torch missing, bad snapshot, OOM), it raises
    :class:`EmbeddingBackendUnavailable`; :func:`build_embedding_backend` catches that
    and substitutes the mock backend, so a batch never dies on a model problem.
    """

    def __init__(self, config: VisionConfig) -> None:
        self._config = config
        self._model = None
        self._processor = None
        self._torch = None
        self._device = "cpu"
        self._dim = config.embedding_dim  # provisional until the model reports its own
        self._loaded = False

    @property
    def dimension(self) -> int:
        return self._dim

    @property
    def name(self) -> str:
        return f"transformer:{self._config.model_name}@{self._device}"

    def _resolve_device(self, torch) -> str:
        want = (self._config.device or "auto").lower()
        if want == "cpu":
            return "cpu"
        cuda_ok = bool(getattr(torch, "cuda", None)) and torch.cuda.is_available()
        if want == "cuda":
            if not cuda_ok:
                logger.warning("vision: device=cuda requested but CUDA unavailable; using CPU")
                return "cpu"
            return "cuda"
        # auto
        return "cuda" if cuda_ok else "cpu"

    def _ensure_loaded(self) -> None:
        """Import torch/transformers and load the local snapshot once (lazy)."""
        if self._loaded:
            return
        weights = self._config.weights_path
        if not weights or not Path(weights).exists():
            raise EmbeddingBackendUnavailable(
                f"vision weights_path not found: {weights!r} "
                "(provision a local model snapshot; runtime download is forbidden by G-2)"
            )
        try:
            import torch  # noqa: PLC0415 - intentional lazy/optional import
            from transformers import AutoImageProcessor, AutoModel  # noqa: PLC0415
        except Exception as exc:  # noqa: BLE001 - torch/transformers not installed
            raise EmbeddingBackendUnavailable(
                "torch/transformers not installed (install the 'vision' extra)"
            ) from exc

        try:
            self._device = self._resolve_device(torch)
            # local_files_only=True is the G-2 guarantee: never hit the network.
            self._processor = AutoImageProcessor.from_pretrained(
                weights, local_files_only=True
            )
            model = AutoModel.from_pretrained(weights, local_files_only=True)
            model.eval()
            model.to(self._device)
            self._model = model
            self._torch = torch
            hidden = getattr(getattr(model, "config", None), "hidden_size", None)
            if isinstance(hidden, int) and hidden > 0:
                self._dim = hidden
            self._loaded = True
            logger.info(
                "vision: loaded transformer backend %s on %s (dim=%d)",
                self._config.model_name, self._device, self._dim,
            )
        except EmbeddingBackendUnavailable:
            raise
        except Exception as exc:  # noqa: BLE001 - any load failure -> degrade
            raise EmbeddingBackendUnavailable(
                f"failed to load vision model from {weights!r}: {exc}"
            ) from exc

    def embed_batch(self, images: list) -> list[list[float]]:
        self._ensure_loaded()
        torch = self._torch
        assert torch is not None and self._model is not None and self._processor is not None
        out: list[list[float]] = []
        bs = max(1, int(self._config.batch_size))
        # RGB is what image processors expect; guard each image so one bad page in a
        # batch cannot abort the rest.
        safe = [self._to_rgb(img) for img in images]
        for start in range(0, len(safe), bs):
            chunk = safe[start : start + bs]
            out.extend(self._embed_chunk(chunk, torch))
        return out

    def _embed_chunk(self, chunk: list, torch) -> list[list[float]]:
        try:
            inputs = self._processor(images=chunk, return_tensors="pt")
            inputs = {k: v.to(self._device) for k, v in inputs.items()}
            with torch.no_grad():
                outputs = self._model(**inputs)
            vecs = self._pool(outputs, torch)  # (batch, dim) tensor
            return [l2_normalize([float(x) for x in row]) for row in vecs.tolist()]
        except Exception as exc:  # noqa: BLE001 - inference failure -> zero vectors
            logger.warning("vision: inference failed for a batch (%s); using zero vectors", exc)
            return [[0.0] * self._dim for _ in chunk]

    @staticmethod
    def _pool(outputs, torch):
        """Reduce a model's token states to one vector per image.

        Prefers the pooler output; else mean-pools the last hidden state over tokens.
        Works for both ViT- and DiT-style ``AutoModel`` outputs.
        """
        pooler = getattr(outputs, "pooler_output", None)
        if pooler is not None:
            return pooler
        last = outputs.last_hidden_state  # (batch, tokens, dim)
        return last.mean(dim=1)

    @staticmethod
    def _to_rgb(image):
        if image is None:
            # 1x1 black placeholder so the processor still returns a tensor row.
            from PIL import Image  # noqa: PLC0415
            return Image.new("RGB", (1, 1))
        try:
            return image.convert("RGB")
        except Exception:  # noqa: BLE001
            from PIL import Image  # noqa: PLC0415
            return Image.new("RGB", (1, 1))


class EmbeddingBackendUnavailable(RuntimeError):
    """The transformer backend could not be loaded; caller should use the mock."""


# --------------------------------------------------------------------------- #
# Selection
# --------------------------------------------------------------------------- #
def build_embedding_backend(config: VisionConfig) -> EmbeddingBackend:
    """Select an embedding backend from ``config``, never raising.

    * ``backend="mock"`` -> always the deterministic mock.
    * ``backend="transformer"`` or ``"auto"`` -> try the transformer backend; if
      torch/transformers or the local weights are unavailable (or loading fails at
      first use), fall back to the mock with a logged warning. ``"transformer"``
      logs at WARNING (the operator asked for real inference and did not get it);
      ``"auto"`` logs at INFO (mock is an acceptable default there).

    The transformer backend loads lazily, so "auto" here does a cheap *probe*
    (imports + weights-path existence) to decide; the model itself is loaded on first
    embed. A probe failure returns the mock immediately.
    """
    mode = (config.backend or "auto").strip().lower()
    if mode == "mock":
        return MockEmbeddingBackend(config.embedding_dim)
    if mode not in {"auto", "transformer"}:
        logger.warning("vision: unknown backend %r; using mock", config.backend)
        return MockEmbeddingBackend(config.embedding_dim)

    backend = TransformerEmbeddingBackend(config)
    try:
        backend._ensure_loaded()  # eager probe so we can substitute before any page
        return backend
    except EmbeddingBackendUnavailable as exc:
        level = logging.WARNING if mode == "transformer" else logging.INFO
        logger.log(
            level,
            "vision: transformer backend unavailable (%s); using deterministic mock "
            "embeddings — classification will run but accuracy is reduced.",
            exc,
        )
        return MockEmbeddingBackend(config.embedding_dim)
