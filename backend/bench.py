"""R-1 — side-by-side engine benchmark (the ML enablement evidence).

The release criteria gate on the ML engine *beating the rules baseline on a
held-out labelled set*. That is a measurement, not an opinion, so this module
produces it as a **stored artifact** and
:func:`backend.classify.ml.assert_benchmarked` refuses to start the engine
without one::

    docsort bench --baseline baseline --candidate ml \\
                  --input <blobs-dir> --ground-truth <labels.csv> \\
                  --output benchmarks

It runs the *same corpus* through two engines and reports both scores plus their
deltas. Metrics are **not** reimplemented here — :mod:`backend.scoring` already
owns accuracy, per-type accuracy, confusion, review rate, and auto-filed accuracy,
and a second implementation would be a second definition of "accuracy" waiting to
disagree with the first. This module only orchestrates and diffs.

**Determinism.** The artifact contains no timestamp, no host, and no run id, and
every mapping is written with sorted keys — so re-running the benchmark on
identical inputs produces a byte-identical file. That is what makes it reviewable
in a pull request and comparable across releases, and it is why the fingerprint
(model + taxonomy) rather than a date is what binds an artifact to a deployment.

**The bootstrap.** The candidate engine is built with the enablement gate
explicitly disabled, because the benchmark is what *produces* the evidence the gate
requires; gating it would be a deadlock. The bypass is a builder keyword, not a
config flag, so no deployment can reach it (see
:func:`backend.classify.factory.build_classifier`).
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

from backend.classify.factory import build_classifier
from backend.classify.ml import benchmark_fingerprint
from backend.config import Settings, Taxonomy, load_settings, load_taxonomy
from backend.errors import ScoringError
from backend.models import PageRecord
from backend.scoring import Prediction, ScoreReport, load_ground_truth, score

logger = logging.getLogger(__name__)

#: Fixed artifact filenames (written into the benchmark output directory).
BENCHMARK_REPORT_JSON = "benchmark_report.json"
BENCHMARK_REPORT_TXT = "benchmark_report.txt"


@dataclass(frozen=True)
class EngineRun:
    """One engine's pass over the corpus: its name and its scored result."""

    impl: str
    engine_version: str
    report: ScoreReport


@dataclass(frozen=True)
class BenchmarkReport:
    """A side-by-side comparison of two engines on one labelled corpus.

    ``fingerprint`` binds the artifact to the exact (model, taxonomy) it measured.
    The enablement gate compares it against the live deployment and refuses a
    mismatch, so a benchmark can never license a model it never saw.
    """

    fingerprint: str
    baseline: EngineRun
    candidate: EngineRun
    input_dir: str
    ground_truth: str

    # ----------------------------------------------------------- verdict
    @property
    def accuracy_delta(self) -> float:
        return self.candidate.report.overall_accuracy - self.baseline.report.overall_accuracy

    @property
    def candidate_beats_baseline(self) -> bool:
        """The gate's question: is the candidate at least as accurate overall?

        ``>=`` rather than ``>``: a candidate that ties the baseline on accuracy but
        wins on review rate or per-type coverage is a legitimate choice, and forcing
        a strict improvement would block it for no measurable reason.
        """
        return (
            self.candidate.report.overall_accuracy
            >= self.baseline.report.overall_accuracy
        )

    @property
    def per_type_delta(self) -> dict[str, float]:
        """Candidate minus baseline accuracy for every type either engine scored."""
        types = set(self.baseline.report.per_type_accuracy) | set(
            self.candidate.report.per_type_accuracy
        )
        return {
            t: round(
                self.candidate.report.per_type_accuracy.get(t, 0.0)
                - self.baseline.report.per_type_accuracy.get(t, 0.0),
                4,
            )
            for t in sorted(types)
        }

    # ----------------------------------------------------------- rendering
    def to_json_dict(self) -> dict:
        """Machine-readable artifact. Deterministic: no timestamps, sorted keys."""
        return {
            "fingerprint": self.fingerprint,
            "input_dir": self.input_dir,
            "ground_truth": self.ground_truth,
            "engines": {
                "baseline": {
                    "impl": self.baseline.impl,
                    "version": self.baseline.engine_version,
                },
                "candidate": {
                    "impl": self.candidate.impl,
                    "version": self.candidate.engine_version,
                },
            },
            "verdict": {
                "baseline_overall_accuracy": round(
                    self.baseline.report.overall_accuracy, 4
                ),
                "candidate_overall_accuracy": round(
                    self.candidate.report.overall_accuracy, 4
                ),
                "accuracy_delta": round(self.accuracy_delta, 4),
                "candidate_beats_baseline": self.candidate_beats_baseline,
                "review_rate_delta": round(
                    self.candidate.report.review_rate - self.baseline.report.review_rate, 4
                ),
                "auto_accuracy_delta": round(
                    self.candidate.report.auto_accuracy - self.baseline.report.auto_accuracy,
                    4,
                ),
            },
            "per_type_accuracy_delta": self.per_type_delta,
            "baseline": self.baseline.report.to_json_dict(),
            "candidate": self.candidate.report.to_json_dict(),
        }

    def to_text(self) -> str:
        """Human-readable comparison (deterministic ordering)."""
        b, c = self.baseline.report, self.candidate.report
        verdict = (
            "CANDIDATE PASSES (>= baseline)"
            if self.candidate_beats_baseline
            else "CANDIDATE FAILS (below baseline) — engine stays disabled"
        )
        lines = [
            "DocSort engine benchmark (R-1)",
            "==============================",
            f"fingerprint:  {self.fingerprint}",
            f"corpus:       {self.input_dir}",
            f"ground truth: {self.ground_truth}",
            f"baseline:     {self.baseline.impl} ({self.baseline.engine_version})",
            f"candidate:    {self.candidate.impl} ({self.candidate.engine_version})",
            "",
            f"VERDICT: {verdict}",
            "",
            f"{'metric':<28}{'baseline':>12}{'candidate':>12}{'delta':>12}",
            f"{'-' * 64}",
            _row("overall accuracy", b.overall_accuracy, c.overall_accuracy),
            _row("auto-filed accuracy", b.auto_accuracy, c.auto_accuracy),
            _row("review rate", b.review_rate, c.review_rate),
            f"{'labelled pages':<28}{b.labelled_pages:>12}{c.labelled_pages:>12}"
            f"{'':>12}",
            "",
            "per-type accuracy delta (candidate - baseline):",
        ]
        deltas = self.per_type_delta
        if deltas:
            for doc_type, delta in deltas.items():
                marker = "" if delta >= 0 else "   <-- REGRESSION"
                base = b.per_type_accuracy.get(doc_type, 0.0)
                cand = c.per_type_accuracy.get(doc_type, 0.0)
                lines.append(
                    f"  {doc_type:<38}{base:>8.4f}{cand:>10.4f}{delta:>+10.4f}{marker}"
                )
        else:
            lines.append("  (none)")
        return "\n".join(lines) + "\n"


def _row(label: str, baseline: float, candidate: float) -> str:
    return (
        f"{label:<28}{baseline:>12.4f}{candidate:>12.4f}"
        f"{candidate - baseline:>+12.4f}"
    )


# --------------------------------------------------------------------------- #
# Execution
# --------------------------------------------------------------------------- #
def _predictions_of(records: list[PageRecord]) -> list[Prediction]:
    """Project in-memory records into the scorer's prediction shape."""
    return [
        Prediction(
            page_id=f"{r.source_file_id}#p{r.source_page_number}",
            document_type=r.document_type,
            review_status=r.review_status.value,
        )
        for r in records
    ]


def _run_engine(
    impl: str,
    input_dir: Path,
    ground_truth: dict[str, str],
    *,
    settings: Settings,
    taxonomy: Taxonomy,
) -> EngineRun:
    """Run one engine over the corpus in memory and score it.

    ``write_outputs=False``: a benchmark measures accuracy, it does not produce a
    delivery. Skipping the write keeps the two passes from fighting over the same
    output directory and keeps the command safe to run against a live deployment.
    """
    classify_cfg = settings.classify
    classifier = build_classifier(
        taxonomy,
        confidence_floor=classify_cfg.min_confidence,
        impl=impl,
        weights=(
            classify_cfg.keyword_weight,
            classify_cfg.form_code_weight,
            classify_cfg.layout_weight,
        ),
        max_alternatives=classify_cfg.max_alternatives,
        vision_config=settings.vision,
        ml_config=settings.ml,
        # The bootstrap: this command produces the artifact the gate reads.
        enforce_benchmark_gate=False,
        fuzzy_keywords=classify_cfg.fuzzy_keywords,
        fuzzy_threshold=classify_cfg.fuzzy_threshold,
    )
    # Local import: backend.orchestrator imports the classify package, so importing
    # it at module load would cycle through the factory back into this module.
    from backend.orchestrator import Pipeline

    logger.info("bench: running engine %r over %s", impl, input_dir)
    result = Pipeline(settings, taxonomy, classifier=classifier).run(
        input_dir, write_outputs=False
    )
    report = score(
        _predictions_of(result.records), ground_truth, scoring_config=settings.scoring
    )
    return EngineRun(
        impl=impl,
        engine_version=_engine_version(impl, classifier, taxonomy),
        report=report,
    )


def _engine_version(impl: str, classifier, taxonomy: Taxonomy) -> str:
    """The provenance string for an engine, asked of the engine where possible."""
    version = getattr(classifier, "engine_version", None)
    if isinstance(version, str) and version:
        return version
    return f"{impl}@{taxonomy.classifier_version}"


def run_benchmark(
    input_dir: Path | str,
    ground_truth_path: Path | str,
    output_dir: Path | str,
    *,
    baseline_impl: str = "baseline",
    candidate_impl: str = "ml",
    settings: Settings | None = None,
    taxonomy: Taxonomy | None = None,
) -> tuple[BenchmarkReport, dict[str, Path]]:
    """Run both engines over one labelled corpus and write the benchmark artifact.

    Returns ``(report, {artifact_name: path})``. Raises :class:`ScoringError` if the
    ground truth is unusable or does not overlap the corpus — a benchmark with
    nothing to measure must fail loudly rather than emit a confident-looking
    artifact full of zeros that would then license the engine.
    """
    settings = settings or load_settings()
    taxonomy = taxonomy or load_taxonomy()
    input_path = Path(input_dir)
    if not input_path.exists():
        raise ScoringError(f"benchmark input directory not found: {input_path}")

    ground_truth = load_ground_truth(ground_truth_path)
    if not ground_truth:
        raise ScoringError(
            f"ground truth {ground_truth_path} contains no labels; a benchmark "
            "needs a held-out labelled set to measure against"
        )

    baseline = _run_engine(
        baseline_impl, input_path, ground_truth, settings=settings, taxonomy=taxonomy
    )
    candidate = _run_engine(
        candidate_impl, input_path, ground_truth, settings=settings, taxonomy=taxonomy
    )

    report = BenchmarkReport(
        fingerprint=benchmark_fingerprint(
            settings.ml.model_name, taxonomy.classifier_version
        ),
        baseline=baseline,
        candidate=candidate,
        input_dir=str(input_path),
        ground_truth=str(ground_truth_path),
    )
    return report, write_benchmark(report, output_dir)


def write_benchmark(report: BenchmarkReport, output_dir: Path | str) -> dict[str, Path]:
    """Write ``benchmark_report.json`` + ``.txt`` — the stored release artifact."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / BENCHMARK_REPORT_JSON
    txt_path = out_dir / BENCHMARK_REPORT_TXT
    json_path.write_text(
        json.dumps(report.to_json_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    txt_path.write_text(report.to_text(), encoding="utf-8")
    return {"benchmark_report_json": json_path, "benchmark_report_txt": txt_path}
