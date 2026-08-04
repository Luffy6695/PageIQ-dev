"""Inference backends for the ML/LLM classifier (C3, ``CLASSIFIER_IMPL=ml``; R-1).

The ML classifier reduces a page to a **structured prediction** — one document
type, a confidence, and ranked runner-ups. This module owns *how* that prediction
is produced, behind a single small interface, so the rest of the ML path never
imports ``torch``, ``transformers``, or an HTTP client directly. It mirrors
:mod:`backend.classify.embeddings` (the vision engine's equivalent seam) and, like
that module, has **no dependency on the rest of the backend package** — so
:mod:`backend.config` can hold an :class:`MLConfig` without an import cycle.

Three backends satisfy :class:`MLBackend`:

* :class:`MockMLBackend` — deterministic, dependency-free, offline. Scores each
  candidate type by token overlap between the page text and the type's identity
  (name + keywords + form codes). It is a genuinely *different* function from the
  rules baseline (which is a weighted keyword/form-code/layout model), so a
  benchmark of mock-vs-baseline is a real comparison rather than a tautology — and
  it keeps the whole ML path runnable in CI, torch-free, with networking disabled.
* :class:`LocalMLBackend` — a locally provisioned sequence-classification model via
  ``transformers`` + ``torch``, loaded with ``local_files_only=True`` so it never
  reaches the network (G-2). Loaded **lazily** on first use.
* :class:`EndpointMLBackend` — a customer-approved private inference endpoint,
  called over stdlib ``urllib`` (no new dependency). The endpoint must be
  allowlisted; see :func:`validate_endpoint`.

**Nothing in this module raises into a batch run.** A backend that cannot produce a
real prediction raises :class:`MLBackendUnavailable` at *construction/probe* time
(so the factory can substitute) or :class:`MLInferenceError` at *call* time (so the
classifier can fall back to the baseline for that page). Both are caught upstream —
see :class:`backend.classify.ml.MLClassifier`.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import struct
import urllib.error
import urllib.parse
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass
from ipaddress import ip_address
from pathlib import Path

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Config (projected from settings.ml; see backend/config.py)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class MLConfig:
    """Runtime knobs for the ML/LLM classifier and its inference backend.

    Mirrors ``settings.ml`` (validated by ``MLSchema``). A plain frozen dataclass
    so this module has no dependency on the settings loader and can be constructed
    directly in tests. Field meanings are documented once, in ``MLSchema``.
    """

    backend: str = "mock"
    model_name: str = "local-doc-classifier"
    weights_path: str | None = None
    device: str = "auto"
    endpoint_url: str | None = None
    allowed_endpoints: tuple[str, ...] = ()
    api_key_env: str | None = None
    timeout_seconds: float = 30.0
    max_alternatives: int = 3
    min_confidence: float = 0.15
    allow_unbenchmarked: bool = False
    benchmark_artifact_path: str = "benchmarks/benchmark_report.json"


@dataclass(frozen=True)
class TypeCandidate:
    """One taxonomy type as the backends see it.

    The classifier projects the taxonomy into these so the backends never import
    :mod:`backend.config`. ``keywords`` and ``form_codes`` are already lower-cased.
    """

    document_type: str
    document_family: str
    keywords: tuple[str, ...] = ()
    form_codes: tuple[str, ...] = ()


@dataclass(frozen=True)
class MLPrediction:
    """A backend's structured output for one page.

    ``alternatives`` is ``[(document_type, confidence), …]`` already sorted
    strongest-first. The *classifier* — not the backend — is responsible for
    validating that ``document_type`` exists in the taxonomy and for applying the
    confidence floor; a backend only reports what it inferred.
    """

    document_type: str
    confidence: float
    alternatives: tuple[tuple[str, float], ...] = ()


class MLBackendUnavailable(RuntimeError):
    """The backend cannot be used at all (missing deps, bad config, absent weights).

    Raised during construction/probe so the caller can substitute or fail fast —
    never mid-run.
    """


class MLInferenceError(RuntimeError):
    """A single inference attempt failed (timeout, transport error, bad response).

    Per-page and recoverable: the classifier falls back to the baseline for that
    page and the run continues.
    """


# --------------------------------------------------------------------------- #
# Interface
# --------------------------------------------------------------------------- #
class MLBackend(ABC):
    """Turns page text + candidate types into a structured :class:`MLPrediction`."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Short backend identifier for logs / provenance (e.g. ``"mock"``)."""

    @abstractmethod
    def predict(self, page_text: str, candidates: list[TypeCandidate]) -> MLPrediction:
        """Predict one page's type. Raises :class:`MLInferenceError` on failure."""


# --------------------------------------------------------------------------- #
# Endpoint allowlisting (AC-R1-4) — the "content never leaves" guarantee
# --------------------------------------------------------------------------- #
def _origin_of(url: str) -> str:
    """Normalize a URL to ``scheme://host[:port]`` for allowlist comparison."""
    parsed = urllib.parse.urlsplit(url.strip())
    if not parsed.scheme or not parsed.hostname:
        raise ValueError(f"not an absolute http(s) URL: {url!r}")
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"unsupported scheme {parsed.scheme!r} (expected http/https)")
    netloc = parsed.hostname.lower()
    if parsed.port is not None:
        netloc = f"{netloc}:{parsed.port}"
    return f"{parsed.scheme}://{netloc}"


def is_private_host(host: str) -> bool:
    """True when ``host`` is loopback, link-local, or RFC1918 private.

    A bare hostname with no dots (``ml-server``) is treated as private: it can only
    resolve inside the deployment's own DNS. Anything else — a public IP or a
    fully-qualified public name — is *not* private and must be allowlisted with
    eyes open (it is logged as a warning on every startup).
    """
    host = (host or "").strip().lower().rstrip(".")
    if not host:
        return False
    if host in ("localhost", "localhost.localdomain"):
        return True
    try:
        addr = ip_address(host)
    except ValueError:
        # A name, not an address. No dots -> single-label internal name.
        # *.local / *.internal / *.lan are conventional private suffixes.
        return "." not in host or host.endswith((".local", ".internal", ".lan"))
    return bool(addr.is_loopback or addr.is_private or addr.is_link_local)


def validate_endpoint(url: str | None, allowed: tuple[str, ...] | list[str]) -> str:
    """Return ``url`` if it is permitted, else raise :class:`MLBackendUnavailable`.

    **This is the R-1 "no document content leaves the environment" gate**, and it
    fails closed at every step:

    1. No ``endpoint_url`` configured -> refused.
    2. Empty ``allowed_endpoints`` -> refused. An empty allowlist permits nothing;
       it never means "permit everything".
    3. The URL's origin (``scheme://host:port``) not in the allowlist -> refused.
    4. A permitted **public** host is allowed (it was listed explicitly) but logged
       at WARNING on every startup, because sending page text off the private
       network is a decision that should never be silent.

    Comparison is on the *origin*, so an allowlist entry may be written either as a
    bare origin (``https://ml.internal:8443``) or as a full URL with a path.
    """
    if not url or not url.strip():
        raise MLBackendUnavailable(
            "ml.backend='endpoint' requires ml.endpoint_url to be set"
        )
    try:
        origin = _origin_of(url)
    except ValueError as exc:
        raise MLBackendUnavailable(f"ml.endpoint_url is invalid: {exc}") from exc

    if not allowed:
        raise MLBackendUnavailable(
            f"ml.endpoint_url {origin} is not permitted: ml.allowed_endpoints is "
            "empty, which permits nothing. Add the approved inference origin to "
            "ml.allowed_endpoints to enable it."
        )

    permitted: set[str] = set()
    for entry in allowed:
        try:
            permitted.add(_origin_of(str(entry)))
        except ValueError:
            logger.warning("ml: ignoring malformed ml.allowed_endpoints entry %r", entry)
    if origin not in permitted:
        raise MLBackendUnavailable(
            f"ml.endpoint_url {origin} is not in ml.allowed_endpoints "
            f"({sorted(permitted)}). Document content is only ever sent to an "
            "explicitly approved origin (R-1)."
        )

    host = urllib.parse.urlsplit(url).hostname or ""
    if not is_private_host(host):
        logger.warning(
            "ml: endpoint %s is a PUBLIC host. It is allowlisted, so inference will "
            "proceed, but page text will leave the private network — confirm this is "
            "the customer-approved environment (R-1).",
            origin,
        )
    return url.strip()


# --------------------------------------------------------------------------- #
# Mock backend — deterministic, dependency-free, offline
# --------------------------------------------------------------------------- #
_TOKEN_RE = re.compile(r"[a-z0-9]+")

#: Function words carry no type identity — "Letter **to** Retiree" and "Change
#: **of** Address" are identified by their nouns, not their prepositions. Counting
#: them in the name-overlap signal would let any page containing "to" score
#: partial credit against half the taxonomy.
_STOPWORDS = frozenset(
    {"a", "an", "and", "at", "by", "for", "from", "in", "of", "on", "or", "the", "to"}
)


def _tokens(text: str) -> list[str]:
    """Lower-cased alphanumeric tokens. The one tokenizer the mock backend uses."""
    return _TOKEN_RE.findall((text or "").lower())


def _content_tokens(text: str) -> set[str]:
    """Distinct meaning-bearing tokens (stopwords removed)."""
    return {t for t in _tokens(text) if t not in _STOPWORDS}


def _phrase_present(phrase_tokens: list[str], page_tokens: list[str]) -> bool:
    """True when ``phrase_tokens`` occurs as a CONTIGUOUS run in ``page_tokens``.

    The token-level equivalent of substring matching, and the only correct test for
    a keyword *phrase*. Asking merely whether every word appears somewhere on the
    page is a false-positive generator: a letter containing "request", "for", and
    "information" in three unrelated sentences would match the phrase "request for
    information", which never occurs on it — and a type with few, easily-satisfied
    keywords would then out-score the type the page actually is.
    """
    n = len(phrase_tokens)
    if n == 0 or n > len(page_tokens):
        return False
    first = phrase_tokens[0]
    for i in range(len(page_tokens) - n + 1):
        if page_tokens[i] == first and page_tokens[i : i + n] == phrase_tokens:
            return True
    return False


class MockMLBackend(MLBackend):
    """Deterministic offline stand-in for a trained/LLM classifier.

    Scores each candidate type by how much of its *identity* the page text
    contains, blending three token-level signals:

    * **keyword recall** — fraction of the type's keyword phrases whose tokens all
      appear in the page;
    * **form-code hit** — an exact form-code token match (a strong, precise signal);
    * **name overlap** — Jaccard overlap between the type-name tokens and the page's
      distinct tokens, which rewards a page that *reads like* the type even when no
      configured keyword matched.

    **Calibration matters as much as ranking.** Confidence is
    ``absolute_score x margin_factor``, never a normalization of the winner to 1.0:
    an engine that reports 1.0 on the same evidence the baseline scores 0.30 does
    not merely look wrong, it *auto-files pages that should have gone to review* —
    the confidence is what C6 routes on. So the absolute weighted score sets the
    level, and the margin over the runner-up scales it down by up to 40% when two
    types are nearly tied. A deterministic per-(page, type) jitter derived from
    SHA-256 breaks ties stably and keeps the ranking from being a carbon copy of
    the baseline's. The mapping is a pure function of its inputs: same page + same
    taxonomy -> same prediction, on every platform and in every process.

    It is NOT document understanding. It is the offline/CI stand-in that exercises
    the exact same code path as a real model.
    """

    def __init__(self, model_name: str = "mock") -> None:
        self._model_name = model_name

    @property
    def name(self) -> str:
        return "mock"

    def predict(self, page_text: str, candidates: list[TypeCandidate]) -> MLPrediction:
        if not candidates:
            raise MLInferenceError("no candidate types (empty taxonomy)")
        page_tokens = _tokens(page_text)
        if not page_tokens:
            # No text at all: a real model would have nothing to read either.
            raise MLInferenceError("page has no extractable text")
        token_set = set(page_tokens)

        scored: list[tuple[float, int, TypeCandidate]] = []
        for order, cand in enumerate(candidates):
            score = self._score(cand, page_tokens, token_set)
            scored.append((score, order, cand))
        # Highest score first; ties broken by taxonomy declaration order (stable).
        scored.sort(key=lambda t: (-t[0], t[1]))

        best_score = scored[0][0]
        if best_score <= 0.0:
            # Nothing matched — report the leader at zero confidence and let the
            # classifier's floor turn it into `unknown`.
            return MLPrediction(
                document_type=scored[0][2].document_type,
                confidence=0.0,
                alternatives=(),
            )
        runner_up = scored[1][0] if len(scored) > 1 else 0.0

        ranked = [
            (
                cand.document_type,
                self._confidence(score, runner_up, page_tokens, cand),
            )
            for score, _order, cand in scored
            if score > 0.0
        ]
        return MLPrediction(
            document_type=ranked[0][0],
            confidence=ranked[0][1],
            alternatives=tuple(ranked[1:]),
        )

    @staticmethod
    def _score(
        cand: TypeCandidate, page_tokens: list[str], token_set: set[str]
    ) -> float:
        keyword_recall = 0.0
        if cand.keywords:
            hits = sum(
                1
                for phrase in cand.keywords
                if _phrase_present(_tokens(phrase), page_tokens)
            )
            keyword_recall = hits / len(cand.keywords)

        form_hit = 0.0
        for code in cand.form_codes:
            parts = _tokens(code)
            if parts and (
                _phrase_present(parts, page_tokens)
                or (len(parts) == 1 and parts[0] in token_set)
            ):
                form_hit = 1.0
                break

        # Name overlap over CONTENT tokens only, then squared. Squaring is the
        # important part: a page matching one of a type's two name words is much
        # weaker evidence than matching both, but a linear score calls it "half
        # right" — enough for a common word like "member" in "Dear Member" to
        # outrank a type whose actual keywords matched. Squaring makes a full name
        # match dominate and a partial one nearly free.
        name_tokens = _content_tokens(cand.document_type)
        name_overlap = (
            len(name_tokens & token_set) / len(name_tokens) if name_tokens else 0.0
        )
        name_signal = name_overlap * name_overlap

        # Deliberately different weighting from the rules baseline (0.6/0.3/0.1 over
        # keyword/form_code/layout): the whole point of a second engine is a second
        # opinion. Name overlap carries real weight here because a model reads the
        # page's language, not just a configured keyword list.
        return 0.45 * keyword_recall + 0.35 * form_hit + 0.20 * name_signal

    @staticmethod
    def _confidence(
        score: float, runner_up: float, page_tokens: list[str], cand: TypeCandidate
    ) -> float:
        """Map a raw score to a *calibrated* confidence in [0, 1].

        ``absolute x (0.6 + 0.4 x margin)``. The absolute weighted score sets the
        level — the same scale family the baseline reports on, so the two engines'
        confidences mean roughly the same thing and C6's auto-approve threshold
        behaves consistently whichever one is active. The margin term
        ``(score - runner_up) / score`` then damps a near-tie by up to 40%: two
        plausible types is exactly the situation a human should see, and reporting
        it at full confidence would auto-file a coin flip.
        """
        if score <= 0.0:
            return 0.0
        margin = max(0.0, (score - runner_up) / score)
        base = score * (0.6 + 0.4 * margin)
        seed = hashlib.sha256(
            ("|".join(page_tokens[:64]) + "\x00" + cand.document_type).encode("utf-8")
        ).digest()
        (raw,) = struct.unpack(">I", seed[:4])
        jitter = (raw / 0xFFFFFFFF) * 0.04 - 0.02  # +/- 2%, deterministic
        return round(min(1.0, max(0.0, base + jitter)), 4)


# --------------------------------------------------------------------------- #
# Local backend — a provisioned model snapshot (optional heavy dependency)
# --------------------------------------------------------------------------- #
class LocalMLBackend(MLBackend):
    """Local sequence-classification model via ``transformers`` + ``torch``.

    Loads a **pre-provisioned local** snapshot with ``local_files_only=True`` so it
    never reaches the network (G-2). Model and tokenizer load **lazily** on the
    first :meth:`predict`, so constructing this backend is cheap; a probe at build
    time (:func:`build_ml_backend`) surfaces a missing snapshot before any page is
    processed.

    The snapshot's ``id2label`` map supplies the type names, which are matched
    against the taxonomy by the classifier — a model whose labels have drifted from
    the configured taxonomy produces off-taxonomy predictions, which the classifier
    treats as fallback events rather than silently accepting.
    """

    def __init__(self, config: MLConfig) -> None:
        self._config = config
        self._model = None
        self._tokenizer = None
        self._torch = None
        self._device = "cpu"
        self._labels: dict[int, str] = {}
        self._loaded = False

    @property
    def name(self) -> str:
        return f"local:{self._config.model_name}@{self._device}"

    def _resolve_device(self, torch) -> str:
        want = (self._config.device or "auto").lower()
        if want == "cpu":
            return "cpu"
        cuda_ok = bool(getattr(torch, "cuda", None)) and torch.cuda.is_available()
        if want == "cuda" and not cuda_ok:
            logger.warning("ml: device=cuda requested but CUDA unavailable; using CPU")
            return "cpu"
        return "cuda" if cuda_ok else "cpu"

    def ensure_loaded(self) -> None:
        """Import the ML stack and load the local snapshot once (lazy)."""
        if self._loaded:
            return
        weights = self._config.weights_path
        if not weights or not Path(weights).exists():
            raise MLBackendUnavailable(
                f"ml.weights_path not found: {weights!r} (provision a local model "
                "snapshot; runtime download is forbidden by G-2)"
            )
        try:
            import torch  # noqa: PLC0415 - intentional lazy/optional import
            from transformers import (  # noqa: PLC0415
                AutoModelForSequenceClassification,
                AutoTokenizer,
            )
        except Exception as exc:  # noqa: BLE001 - torch/transformers not installed
            raise MLBackendUnavailable(
                "torch/transformers not installed (install the 'ml' extra)"
            ) from exc

        try:
            self._device = self._resolve_device(torch)
            self._tokenizer = AutoTokenizer.from_pretrained(weights, local_files_only=True)
            model = AutoModelForSequenceClassification.from_pretrained(
                weights, local_files_only=True
            )
            model.eval()
            model.to(self._device)
            self._model = model
            self._torch = torch
            id2label = getattr(getattr(model, "config", None), "id2label", None) or {}
            self._labels = {int(k): str(v) for k, v in id2label.items()}
            self._loaded = True
            logger.info(
                "ml: loaded local backend %s on %s (%d labels)",
                self._config.model_name, self._device, len(self._labels),
            )
        except MLBackendUnavailable:
            raise
        except Exception as exc:  # noqa: BLE001 - any load failure -> unavailable
            raise MLBackendUnavailable(
                f"failed to load ml model from {weights!r}: {exc}"
            ) from exc

    def predict(self, page_text: str, candidates: list[TypeCandidate]) -> MLPrediction:
        try:
            self.ensure_loaded()
        except MLBackendUnavailable as exc:
            raise MLInferenceError(str(exc)) from exc
        torch = self._torch
        assert torch is not None and self._model is not None and self._tokenizer is not None
        try:
            inputs = self._tokenizer(
                page_text or "", return_tensors="pt", truncation=True, max_length=512
            )
            inputs = {k: v.to(self._device) for k, v in inputs.items()}
            with torch.no_grad():
                logits = self._model(**inputs).logits[0]
            probs = torch.softmax(logits, dim=-1).tolist()
        except Exception as exc:  # noqa: BLE001 - inference failure is per-page
            raise MLInferenceError(f"local inference failed: {exc}") from exc

        ranked = sorted(
            (
                (self._labels.get(idx, str(idx)), float(p))
                for idx, p in enumerate(probs)
            ),
            key=lambda t: (-t[1], t[0]),
        )
        if not ranked:
            raise MLInferenceError("model produced no scores")
        return MLPrediction(
            document_type=ranked[0][0],
            confidence=round(ranked[0][1], 4),
            alternatives=tuple((t, round(c, 4)) for t, c in ranked[1:]),
        )


# --------------------------------------------------------------------------- #
# Endpoint backend — customer-approved private inference endpoint
# --------------------------------------------------------------------------- #
class EndpointMLBackend(MLBackend):
    """Structured-output inference against an allowlisted private endpoint.

    Uses stdlib ``urllib`` so no HTTP dependency is added. The request carries the
    page text and the candidate type names and asks for a structured response::

        {"document_type": "...", "confidence": 0.0-1.0,
         "alternatives": [{"document_type": "...", "confidence": 0.0-1.0}, ...]}

    The bearer token, when configured, is read from the environment variable named
    by ``api_key_env`` **at call time** and is never stored on the instance, logged,
    or echoed into an error message (S-4). Any transport error, timeout, non-200
    status, or unparseable body is an :class:`MLInferenceError` — a per-page
    fallback, never a failed run.
    """

    def __init__(self, config: MLConfig, *, opener=None) -> None:
        # Validated at construction: an unapproved endpoint must never be reachable,
        # not even for one page.
        self._url = validate_endpoint(config.endpoint_url, config.allowed_endpoints)
        self._config = config
        self._opener = opener or urllib.request.urlopen

    @property
    def name(self) -> str:
        return f"endpoint:{_origin_of(self._url)}"

    def _auth_header(self) -> dict[str, str]:
        """Read the token from the environment at call time; never persist it."""
        env_name = self._config.api_key_env
        if not env_name:
            return {}
        token = os.environ.get(env_name)
        if not token:
            # Named but unset is a configuration error worth surfacing — without
            # ever echoing a value.
            raise MLInferenceError(
                f"ml.api_key_env={env_name!r} is set but that environment variable "
                "is empty; the endpoint requires a token"
            )
        return {"Authorization": f"Bearer {token}"}

    def predict(self, page_text: str, candidates: list[TypeCandidate]) -> MLPrediction:
        payload = json.dumps(
            {
                "model": self._config.model_name,
                "page_text": page_text or "",
                "candidate_types": [c.document_type for c in candidates],
                "max_alternatives": self._config.max_alternatives,
            }
        ).encode("utf-8")
        headers = {"Content-Type": "application/json", **self._auth_header()}
        request = urllib.request.Request(
            self._url, data=payload, headers=headers, method="POST"
        )
        try:
            with self._opener(request, timeout=self._config.timeout_seconds) as resp:
                status = getattr(resp, "status", 200)
                body = resp.read()
        except urllib.error.HTTPError as exc:
            raise MLInferenceError(f"endpoint returned HTTP {exc.code}") from exc
        except Exception as exc:  # noqa: BLE001 - timeout / DNS / connection reset
            # Deliberately does not interpolate the exception's repr, which on some
            # transports embeds the full request including headers.
            raise MLInferenceError(
                f"endpoint request failed: {type(exc).__name__}"
            ) from exc

        if status != 200:
            raise MLInferenceError(f"endpoint returned HTTP {status}")
        return parse_structured_response(body)


def parse_structured_response(body: bytes | str) -> MLPrediction:
    """Parse and validate a backend's structured-output JSON into a prediction.

    Shared by the endpoint backend and directly unit-tested: a malformed body must
    be a clean :class:`MLInferenceError` (-> baseline fallback), never a crash and
    never a half-populated prediction that a caller might mistake for a real one.
    """
    try:
        data = json.loads(body)
    except (json.JSONDecodeError, TypeError, ValueError) as exc:
        raise MLInferenceError("endpoint returned a non-JSON body") from exc
    if not isinstance(data, dict):
        raise MLInferenceError("endpoint response is not a JSON object")

    doc_type = data.get("document_type")
    if not isinstance(doc_type, str) or not doc_type.strip():
        raise MLInferenceError("endpoint response has no usable 'document_type'")

    raw_conf = data.get("confidence", 0.0)
    if isinstance(raw_conf, bool) or not isinstance(raw_conf, (int, float)):
        raise MLInferenceError("endpoint response 'confidence' is not a number")
    confidence = min(1.0, max(0.0, float(raw_conf)))

    alternatives: list[tuple[str, float]] = []
    for alt in data.get("alternatives") or []:
        if not isinstance(alt, dict):
            continue
        alt_type = alt.get("document_type")
        alt_conf = alt.get("confidence", 0.0)
        if not isinstance(alt_type, str) or not alt_type.strip():
            continue
        if isinstance(alt_conf, bool) or not isinstance(alt_conf, (int, float)):
            continue
        alternatives.append((alt_type.strip(), min(1.0, max(0.0, float(alt_conf)))))
    alternatives.sort(key=lambda t: (-t[1], t[0]))

    return MLPrediction(
        document_type=doc_type.strip(),
        confidence=round(confidence, 4),
        alternatives=tuple(alternatives),
    )


# --------------------------------------------------------------------------- #
# Selection
# --------------------------------------------------------------------------- #
def build_ml_backend(config: MLConfig) -> MLBackend:
    """Select an inference backend from ``config``.

    ``mock`` always succeeds. ``local`` and ``endpoint`` are **probed eagerly** so a
    missing snapshot or an unapproved URL is a startup error the operator sees
    immediately, rather than a per-page fallback that quietly degrades a whole run
    to baseline accuracy while reporting success.

    Raises :class:`MLBackendUnavailable` when the requested backend cannot be used;
    :func:`backend.classify.ml.MLClassifier` decides what to do about that (it
    degrades to the baseline, loudly).
    """
    mode = (config.backend or "mock").strip().lower()
    if mode == "mock":
        return MockMLBackend(config.model_name)
    if mode == "local":
        backend = LocalMLBackend(config)
        backend.ensure_loaded()  # eager probe: fail now, not at page 1
        return backend
    if mode == "endpoint":
        return EndpointMLBackend(config)  # validates the allowlist in __init__
    raise MLBackendUnavailable(
        f"unknown ml.backend {config.backend!r}; expected one of: mock, local, endpoint"
    )
