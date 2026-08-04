"""Classifier selection factory (B-3 Task 2; extended by R-1).

The active C3 implementation is chosen at startup — not hardcoded at a call site.
This is the single place that knows the concrete classes; every other module
depends only on the :class:`DocumentClassifier` abstraction, so adding a new
implementation means registering it here and nothing else changes (Open/Closed).

**Selection precedence** (R-1 AC-R1-1), strongest first::

    explicit impl= argument  ->  CLASSIFIER_IMPL env var  ->  settings.classify.impl
                             ->  "baseline"

Each level exists for a different actor: the argument is for code and tests, the
environment variable is for an operator overriding one run, and the config is the
deployment's standing choice. An unknown value raises
:class:`ClassifierConfigError` listing the valid choices — a misconfiguration
fails fast rather than silently running the wrong engine.

Usage::

    from backend.classify.factory import build_classifier
    clf = build_classifier(taxonomy, confidence_floor=0.15)   # honors the precedence
"""
from __future__ import annotations

import logging
import os
from collections.abc import Callable

from backend.classify.base import DocumentClassifier
from backend.classify.baseline import BaselineClassifier
from backend.classify.ml import MLClassifier, assert_benchmarked
from backend.classify.vision import VisionClassifier
from backend.config import Taxonomy
from backend.errors import ClassifierConfigError

logger = logging.getLogger(__name__)

CLASSIFIER_IMPL_ENV = "CLASSIFIER_IMPL"
DEFAULT_IMPL = "baseline"


def _build_baseline(taxonomy: Taxonomy, floor: float, **kw) -> DocumentClassifier:
    return BaselineClassifier(
        taxonomy,
        confidence_floor=floor,
        weights=kw.get("weights"),
        max_alternatives=kw.get("max_alternatives"),
        fuzzy_keywords=kw.get("fuzzy_keywords"),
        fuzzy_threshold=kw.get("fuzzy_threshold"),
    )


def _build_vision(taxonomy: Taxonomy, floor: float, **kw) -> DocumentClassifier:
    """Build the vision classifier with a baseline fallback wired in.

    The factory is the one place allowed to know concrete classes (B-3 architecture
    guard), so it constructs the baseline here and injects it as the vision
    classifier's ``fallback`` — a page the vision path cannot render/embed is still
    classified by the text baseline (never worse than baseline). ``config`` (a
    :class:`~backend.classify.embeddings.VisionConfig`) carries the model/device/
    threshold knobs from ``settings.vision``; ``None`` uses the offline mock defaults.
    """
    fallback = _build_baseline(taxonomy, floor, **kw)
    return VisionClassifier(
        taxonomy,
        confidence_floor=floor,
        config=kw.get("vision_config"),
        fallback=fallback,
        max_alternatives=kw.get("max_alternatives") or 3,
    )


def _build_ml(taxonomy: Taxonomy, floor: float, **kw) -> DocumentClassifier:
    """Build the ML/LLM classifier: enablement gate first, baseline fallback wired in.

    Two things happen here that cannot happen inside the classifier itself:

    * **The R-1 enablement gate runs before construction.** The engine must not be
      instantiable — let alone reachable by a page — until a stored benchmark shows
      it beating the rules baseline. Putting the gate in the factory means every
      entry point (pipeline, batch worker, splitter, extract's OCR selector) is
      gated by construction, with no way to bypass it from a call site.
    * **The baseline is injected as the fallback**, exactly as for the vision
      engine, because only the factory may name concrete classes. That injection is
      what makes AC-R1-5 true: a model failure degrades one page to baseline
      instead of failing the run.

    An ``allow_unbenchmarked`` override is audited here rather than inside the gate,
    so the entry is written once per engine build rather than once per check.

    ``enforce_benchmark_gate=False`` is the one legitimate bypass: ``docsort bench``
    must run the candidate engine in order to *produce* the artifact the gate reads,
    which is otherwise a deadlock. It is a keyword on the builder rather than a
    config flag precisely so it cannot be set from ``settings.yaml`` — a deployment
    can never turn the gate off by editing config; only the benchmark command can.
    """
    from backend.classify.ml_backends import MLConfig

    config = kw.get("ml_config") or MLConfig()
    if kw.get("enforce_benchmark_gate", True):
        assert_benchmarked(config, taxonomy)
        if config.allow_unbenchmarked:
            _audit_unbenchmarked(config, taxonomy)

    fallback = _build_baseline(taxonomy, floor, **kw)
    return MLClassifier(
        taxonomy,
        confidence_floor=floor,
        config=config,
        fallback=fallback,
        max_alternatives=kw.get("max_alternatives"),
    )


def _audit_unbenchmarked(config, taxonomy: Taxonomy) -> None:
    """Record that the R-1 benchmark gate was bypassed (AC-R1-8).

    Bypassing an accuracy gate is an operator decision that changes what the product
    files, so it belongs in the permanent audit trail, not only in a log line that
    rotates away. Best-effort: an audit backend that is unavailable (a unit test, a
    read-only mount) must not stop the engine from starting — the gate has already
    logged its warning.
    """
    try:
        from datetime import datetime, timezone

        from backend.audit import get_audit_writer
        from backend.models import AuditAction, AuditEvent

        get_audit_writer().append(
            AuditEvent(
                timestamp=datetime.now(timezone.utc),
                # Engine-scoped, not page-scoped: page fields are None so the stored
                # page_id is NULL.
                source_file_id=None,
                source_page_number=None,
                action=AuditAction.CLASSIFIED,
                from_value="benchmark_gate",
                to_value=f"ml/{config.model_name}@{taxonomy.classifier_version}",
                actor="system",
                confidence=None,
                outcome="allow_unbenchmarked",
            )
        )
    except Exception as exc:  # noqa: BLE001 - auditing must not block startup
        logger.warning("ml: could not audit the allow_unbenchmarked override (%s)", exc)


# Registry: impl name -> builder. Add a new classifier by adding one line here;
# no caller changes. Builders take (taxonomy, confidence_floor, **kw) and return a
# DocumentClassifier. ``kw`` carries optional config knobs (G-4: baseline signal
# ``weights`` + ``max_alternatives`` from settings.classify; ``vision_config`` from
# settings.vision; ``ml_config`` from settings.ml); impls ignore knobs they don't use.
_REGISTRY: dict[str, Callable[..., DocumentClassifier]] = {
    "baseline": _build_baseline,
    "ml": _build_ml,
    "vision": _build_vision,
}


def supported_impls() -> list[str]:
    """Names accepted for ``CLASSIFIER_IMPL`` (for docs / error messages)."""
    return list(_REGISTRY)


def resolve_impl(impl: str | None = None, settings_impl: str | None = None) -> str:
    """Resolve the engine name from the R-1 precedence chain.

    Separated from :func:`build_classifier` so the precedence is testable on its own
    and so callers that only need to *know* the engine (a version report, a log
    line) do not have to build one.
    """
    for candidate in (impl, os.environ.get(CLASSIFIER_IMPL_ENV), settings_impl):
        if candidate and str(candidate).strip():
            return str(candidate).strip().lower()
    return DEFAULT_IMPL


def build_classifier(
    taxonomy: Taxonomy,
    *,
    confidence_floor: float = 0.0,
    impl: str | None = None,
    settings_impl: str | None = None,
    weights: tuple[float, float, float] | None = None,
    max_alternatives: int | None = None,
    vision_config=None,
    ml_config=None,
    enforce_benchmark_gate: bool = True,
    fuzzy_keywords: bool | None = None,
    fuzzy_threshold: float | None = None,
) -> DocumentClassifier:
    """Build the configured classifier, injecting the taxonomy (DI).

    Selection follows :func:`resolve_impl`: explicit ``impl`` -> ``CLASSIFIER_IMPL``
    env -> ``settings_impl`` (``settings.classify.impl``) -> ``baseline``. An
    unknown value raises :class:`ClassifierConfigError` (a ``ConfigError``) so a
    misconfiguration fails fast with the valid choices.

    ``weights`` (keyword, form_code, layout) and ``max_alternatives`` are the G-4
    config-driven baseline knobs (``settings.classify``); ``None`` keeps the B-1
    defaults. ``vision_config`` (a
    :class:`~backend.classify.embeddings.VisionConfig` from ``settings.vision``) is
    the vision classifier's model/device/threshold config. ``ml_config`` (an
    :class:`~backend.classify.ml_backends.MLConfig` from ``settings.ml``) is the ML
    engine's backend/endpoint/gate config; ``None`` uses the offline mock defaults.
    ``fuzzy_keywords`` / ``fuzzy_threshold`` (from ``settings.classify``) enable the
    baseline's noisy-OCR fuzzy keyword matching for handwritten/scanned pages.
    Impls that don't use a knob ignore it.

    ``enforce_benchmark_gate`` is honored only by the ``ml`` builder and is reserved
    for :mod:`backend.bench`, which must run the candidate engine to produce the
    very artifact the gate requires. Leave it ``True`` everywhere else.
    """
    name = resolve_impl(impl, settings_impl)
    builder = _REGISTRY.get(name)
    if builder is None:
        raise ClassifierConfigError(name, supported_impls())
    return builder(
        taxonomy,
        confidence_floor,
        weights=weights,
        max_alternatives=max_alternatives,
        vision_config=vision_config,
        ml_config=ml_config,
        enforce_benchmark_gate=enforce_benchmark_gate,
        fuzzy_keywords=fuzzy_keywords,
        fuzzy_threshold=fuzzy_threshold,
    )
