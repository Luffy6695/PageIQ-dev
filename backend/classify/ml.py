"""ML/LLM classifier — production classification engine (C3, ``CLASSIFIER_IMPL=ml``).

R-1. Classifies a page from its **extracted text** using a trained model or an
LLM with structured output, slotting behind the existing
:class:`~backend.classify.base.DocumentClassifier` interface — so the orchestrator,
router, and tagger are untouched (B-3 swap point). The inference itself lives in
:mod:`backend.classify.ml_backends` behind three interchangeable backends (``mock``
/ ``local`` / ``endpoint``); this module owns everything *around* inference:

1. **Taxonomy projection** — the configured taxonomy becomes the candidate set, so
   the model can only ever answer with a type the deployment actually files.
2. **Output validation** — a prediction naming a type outside the taxonomy is
   rejected, not coerced. A model whose labels have drifted degrades to the
   baseline rather than silently inventing a document type.
3. **Baseline fallback** — any inference error, timeout, or invalid response falls
   back to the injected baseline **for that page** (the factory wires it in, the
   same way it does for the vision engine). The ML engine is therefore never worse
   than baseline on availability: a page always gets a real answer.
4. **Per-page provenance** — the returned
   :class:`~backend.models.ClassificationResult` carries the ``classifier_version``
   that actually produced it, so a run that half fell back is auditable page by
   page rather than mislabelled as fully ML-classified.
5. **The enablement gate** — see :func:`assert_benchmarked`. The engine refuses to
   start until a stored side-by-side benchmark shows it beating the rules baseline
   on a held-out labelled set.

Nothing here raises into a batch run. The only exception that escapes is the
startup gate (a :class:`~backend.errors.ConfigError`), which by design happens
before any page is processed.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

from backend.classify.base import DocumentClassifier
from backend.classify.ml_backends import (
    MLBackend,
    MLBackendUnavailable,
    MLConfig,
    MLInferenceError,
    TypeCandidate,
    build_ml_backend,
)
from backend.config import Taxonomy
from backend.errors import ConfigError
from backend.models import (
    Alternative,
    ClassificationResult,
    ExceptionReason,
    ExtractedPage,
)

logger = logging.getLogger(__name__)

_UNKNOWN_TYPE = "unknown"
_UNKNOWN_FAMILY = "Exception Classes"


class MLEngineNotBenchmarkedError(ConfigError):
    """The ML engine was selected but no qualifying benchmark artifact exists (AC-R1-8).

    A :class:`~backend.errors.ConfigError`, so it fails the run at startup with the
    same handling as any other misconfiguration — the operator sees it before a
    single page is processed, not after a 250k-page run finished at the wrong
    accuracy.
    """


def benchmark_fingerprint(model_name: str, taxonomy_version: str) -> str:
    """The identity a benchmark artifact must match to license this engine.

    A benchmark proves *a particular model* beat baseline *on a particular
    taxonomy*. Change either and the proof no longer applies, so the fingerprint
    binds both — this is what stops a stale artifact from licensing a model it
    never measured.
    """
    return f"{model_name}@{taxonomy_version}"


def assert_benchmarked(config: MLConfig, taxonomy: Taxonomy) -> None:
    """Enforce the R-1 enablement gate. Raises unless the engine is licensed to run.

    The engine may start when EITHER:

    * a benchmark artifact exists at ``config.benchmark_artifact_path``, its
      ``fingerprint`` matches the active (model, taxonomy), and its recorded
      candidate overall accuracy is >= the baseline's; or
    * ``config.allow_unbenchmarked`` is True — the explicit operator override,
      which logs a loud warning (the factory also writes an audit entry).

    Every failure message names the exact command that produces the artifact,
    because "run the benchmark" is only actionable if you know how.
    """
    fingerprint = benchmark_fingerprint(config.model_name, taxonomy.classifier_version)
    how = (
        "  docsort bench --baseline baseline --candidate ml \\\n"
        "                --input <blobs-dir> --ground-truth <labels.csv> \\\n"
        f"                --output {Path(config.benchmark_artifact_path).parent}"
    )

    if config.allow_unbenchmarked:
        logger.warning(
            "ml: STARTING WITHOUT A BENCHMARK. ml.allow_unbenchmarked=true overrides "
            "the R-1 enablement gate for %s — accuracy against the rules baseline is "
            "unproven on this corpus. Produce the artifact with:\n%s",
            fingerprint, how,
        )
        return

    path = Path(config.benchmark_artifact_path)
    if not path.exists():
        raise MLEngineNotBenchmarkedError(
            f"the ML engine is not enabled: no benchmark artifact at {path}. "
            f"R-1 requires a stored side-by-side benchmark proving the engine beats "
            f"the rules baseline on a held-out labelled set before it can be turned "
            f"on. Produce it with:\n{how}\n"
            f"(or set ml.allow_unbenchmarked: true to override, which is audited)"
        )
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        raise MLEngineNotBenchmarkedError(
            f"benchmark artifact {path} could not be read: {exc}. Regenerate it:\n{how}"
        ) from exc

    recorded = report.get("fingerprint") if isinstance(report, dict) else None
    if recorded != fingerprint:
        raise MLEngineNotBenchmarkedError(
            f"benchmark artifact {path} was produced for {recorded!r} but this "
            f"deployment runs {fingerprint!r}. A benchmark only licenses the exact "
            f"(model, taxonomy) it measured. Re-run it:\n{how}"
        )

    verdict = report.get("verdict") or {}
    candidate = verdict.get("candidate_overall_accuracy")
    baseline = verdict.get("baseline_overall_accuracy")
    if isinstance(candidate, bool) or isinstance(baseline, bool):
        candidate = baseline = None
    if not isinstance(candidate, (int, float)) or not isinstance(baseline, (int, float)):
        raise MLEngineNotBenchmarkedError(
            f"benchmark artifact {path} has no usable accuracy verdict. Regenerate "
            f"it:\n{how}"
        )
    if candidate < baseline:
        raise MLEngineNotBenchmarkedError(
            f"the ML engine is not enabled: the stored benchmark for {fingerprint} "
            f"shows candidate accuracy {candidate:.4f} BELOW baseline {baseline:.4f}. "
            f"R-1 gates enablement on beating the baseline. Improve the model and "
            f"re-run:\n{how}"
        )
    logger.info(
        "ml: enablement gate passed for %s (candidate %.4f >= baseline %.4f, %s)",
        fingerprint, candidate, baseline, path,
    )


class MLClassifier(DocumentClassifier):
    """Production ML/LLM page classifier behind the C3 interface (R-1).

    Construction is cheap and *eager about failure*: the backend is probed now, so
    a missing model snapshot or an unapproved endpoint surfaces at startup. If the
    probe fails the classifier does not raise — it degrades to the injected
    ``fallback`` (the baseline, wired in by the factory) and says so loudly, so a
    misconfigured deployment still processes its archive at baseline accuracy
    instead of stopping.

    ``fallback`` is also the per-page safety net: a page the model cannot read, an
    inference timeout, or an off-taxonomy answer all resolve to the baseline's
    result for that page. When no fallback is wired in, such a page becomes a clean
    ``unknown`` — never an exception.
    """

    def __init__(
        self,
        taxonomy: Taxonomy,
        *,
        confidence_floor: float = 0.0,
        config: MLConfig | None = None,
        backend: MLBackend | None = None,
        fallback: DocumentClassifier | None = None,
        max_alternatives: int | None = None,
    ) -> None:
        self.taxonomy = taxonomy
        self.config = config or MLConfig()
        # Config's own floor and the factory-injected floor: take the stricter (max)
        # so either source can raise the bar, neither can silently lower it — the
        # same rule the vision classifier uses.
        self.confidence_floor = max(confidence_floor, self.config.min_confidence)
        self.max_alternatives = (
            max_alternatives if max_alternatives is not None else self.config.max_alternatives
        )
        self.fallback = fallback
        self._candidates = self._project_taxonomy(taxonomy)
        # {case-folded type name -> (canonical name, family)} for output validation.
        self._by_type = {
            c.document_type.casefold(): (c.document_type, c.document_family)
            for c in self._candidates
        }
        self.backend, self._degraded_reason = self._build_backend(backend)

    # ------------------------------------------------------------------ #
    # Construction helpers
    # ------------------------------------------------------------------ #
    def _build_backend(
        self, injected: MLBackend | None
    ) -> tuple[MLBackend | None, str | None]:
        """Probe the configured backend; on failure return ``(None, reason)``.

        A ``None`` backend means "always fall back" — the classifier stays usable
        and every page is handled by the baseline. That is the difference between a
        degraded run and a dead one.
        """
        if injected is not None:
            return injected, None
        try:
            return build_ml_backend(self.config), None
        except MLBackendUnavailable as exc:
            logger.error(
                "ml: backend %r unavailable (%s) — EVERY page will be classified by "
                "the baseline. Accuracy will be baseline-level; fix the ml: config "
                "to get the model back.",
                self.config.backend, exc,
            )
            return None, str(exc)

    @staticmethod
    def _project_taxonomy(taxonomy: Taxonomy) -> list[TypeCandidate]:
        """Flatten the taxonomy into the backends' dependency-free candidate shape."""
        return [
            TypeCandidate(
                document_type=doctype.name,
                document_family=family.name,
                keywords=tuple(k.lower() for k in doctype.keywords),
                form_codes=tuple(c.lower() for c in doctype.form_codes),
            )
            for family in taxonomy.families
            for doctype in family.types
        ]

    # ------------------------------------------------------------------ #
    # Provenance
    # ------------------------------------------------------------------ #
    @property
    def engine_version(self) -> str:
        """Provenance for a page this engine actually classified (AC-R1-6)."""
        return f"ml/{self.config.model_name}@{self.taxonomy.classifier_version}"

    @property
    def baseline_version(self) -> str:
        """Provenance for a page that fell back to the baseline (AC-R1-6)."""
        return f"baseline@{self.taxonomy.classifier_version}"

    @property
    def backend_name(self) -> str:
        """The active inference backend's name (for logs / provenance)."""
        return self.backend.name if self.backend is not None else "unavailable"

    @property
    def is_degraded(self) -> bool:
        """True when no backend could be built and every page falls back."""
        return self.backend is None

    # ------------------------------------------------------------------ #
    # Classification
    # ------------------------------------------------------------------ #
    def classify(self, page: ExtractedPage) -> ClassificationResult:
        """Classify one page; fall back to the baseline on any failure."""
        if self.backend is None:
            return self._degrade(page, self._degraded_reason or "backend unavailable")
        if not self._candidates:
            return self._degrade(page, "empty taxonomy")

        try:
            prediction = self.backend.predict(page.page_text or "", self._candidates)
        except MLInferenceError as exc:
            return self._degrade(page, f"inference failed: {exc}")
        except Exception as exc:  # noqa: BLE001 - a backend must never kill a batch
            return self._degrade(
                page, f"unexpected backend error: {type(exc).__name__}: {exc}"
            )

        resolved = self._by_type.get(prediction.document_type.casefold())
        if resolved is None:
            # Off-taxonomy answer: the model named a type this deployment does not
            # file. Coercing it would silently invent a document type, so it is a
            # fallback event instead.
            return self._degrade(
                page, f"model returned off-taxonomy type {prediction.document_type!r}"
            )
        return self._build_result(prediction, resolved)

    def _build_result(self, prediction, resolved: tuple[str, str]) -> ClassificationResult:
        """Turn a validated prediction into the C3 output contract."""
        doc_type, family = resolved
        confidence = min(1.0, max(0.0, float(prediction.confidence)))

        # Alternatives are filtered to the taxonomy too, then ranked and capped.
        alternatives: list[Alternative] = []
        for alt_type, alt_conf in prediction.alternatives:
            alt_resolved = self._by_type.get(alt_type.casefold())
            if alt_resolved is None or alt_resolved[0] == doc_type:
                continue
            alternatives.append(
                Alternative(
                    document_type=alt_resolved[0],
                    confidence=round(min(1.0, max(0.0, float(alt_conf))), 4),
                )
            )
            if len(alternatives) >= self.max_alternatives:
                break

        if confidence < self.confidence_floor:
            return ClassificationResult(
                document_type=_UNKNOWN_TYPE,
                document_family=_UNKNOWN_FAMILY,
                classification_confidence=round(confidence, 4),
                alternatives=alternatives,
                exception_reason=ExceptionReason.UNKNOWN,
                classifier_version=self.engine_version,
            )
        return ClassificationResult(
            document_type=doc_type,
            document_family=family,
            classification_confidence=round(confidence, 4),
            alternatives=alternatives,
            exception_reason=None,
            classifier_version=self.engine_version,
        )

    # ------------------------------------------------------------------ #
    # Fallback
    # ------------------------------------------------------------------ #
    def _degrade(self, page: ExtractedPage, reason: str) -> ClassificationResult:
        """Fall back to the injected baseline, or a clean ``unknown``.

        Records one ``classify`` error metric and one warning per fallback, so a run
        that quietly degraded shows up in monitoring rather than only in its
        accuracy numbers. The returned result carries the *baseline's* provenance —
        this page was not classified by the model and the record must not claim it
        was (AC-R1-6).
        """
        # Local import: keeps this module importable without touching the metrics
        # registry, matching the dependency-light posture of the classify package.
        from backend.observability.metrics import record_error

        record_error("classify")
        logger.warning(
            "ml: falling back to baseline for %s p%d (%s)",
            page.handle.source_file_name, page.handle.source_page_number, reason,
        )
        if self.fallback is not None:
            try:
                result = self.fallback.classify(page)
            except Exception as exc:  # noqa: BLE001 - the fallback must not crash either
                logger.warning("ml: fallback classifier failed (%s); returning unknown", exc)
            else:
                if result.classifier_version is None:
                    result.classifier_version = self.baseline_version
                return result
        return ClassificationResult(
            document_type=_UNKNOWN_TYPE,
            document_family=_UNKNOWN_FAMILY,
            classification_confidence=0.0,
            alternatives=[],
            exception_reason=ExceptionReason.UNKNOWN,
            classifier_version=self.baseline_version,
        )
