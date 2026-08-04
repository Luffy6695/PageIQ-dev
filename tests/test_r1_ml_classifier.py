"""R-1 — ML/LLM classification engine: contract, safety, and the enablement gate.

Mapped to the story's acceptance criteria (docs/V11_STORIES_R1_O4_O5_O6.md):

* AC-R1-1  selection precedence (arg > env > settings > baseline)
* AC-R1-2  identical output contract; nothing outside classify/ names the class
* AC-R1-3  three backends; heavy backends fail fast with an actionable message
* AC-R1-4  no document content leaves: endpoint allowlist + no key in logs/audit
* AC-R1-5  baseline is always the fallback; a failure never kills a page or run
* AC-R1-6  per-page provenance distinguishes model-classified from fallen-back
* AC-R1-7  benchmark artifact shape + determinism
* AC-R1-8  the enablement gate, in every direction
* AC-R1-9  per-page timeout is a fallback event, not a hang
* AC-R1-10 zero regression on the default (baseline) configuration
"""
from __future__ import annotations

import ast
import json
import logging
from dataclasses import replace
from pathlib import Path

import pytest

from backend.classify.base import DocumentClassifier
from backend.classify.factory import (
    CLASSIFIER_IMPL_ENV,
    build_classifier,
    resolve_impl,
)
from backend.classify.ml import (
    MLClassifier,
    MLEngineNotBenchmarkedError,
    assert_benchmarked,
    benchmark_fingerprint,
)
from backend.classify.ml_backends import (
    EndpointMLBackend,
    MLBackend,
    MLBackendUnavailable,
    MLConfig,
    MLInferenceError,
    MLPrediction,
    MockMLBackend,
    TypeCandidate,
    build_ml_backend,
    is_private_host,
    parse_structured_response,
    validate_endpoint,
)
from backend.config import DocType, Family, Taxonomy
from backend.errors import ConfigError
from backend.models import ExceptionReason, ExtractedPage, LayoutFeatures, PageHandle

REPO_ROOT = Path(__file__).resolve().parent.parent
BACKEND = REPO_ROOT / "backend"


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
def _taxonomy() -> Taxonomy:
    return Taxonomy(
        classifier_version="tax-1",
        families=[
            Family(
                name="Retirement",
                types=[
                    DocType(
                        name="Service Retirement Application",
                        keywords=["service retirement application", "retirement application"],
                        form_codes=["SRA-1"],
                    ),
                    DocType(
                        name="Disability Application",
                        keywords=["disability retirement"],
                        form_codes=[],
                    ),
                ],
            ),
            Family(
                name="Correspondence",
                types=[DocType(name="Letter to Retiree", keywords=["dear"], form_codes=[])],
            ),
        ],
        exception_classes=["unknown"],
    )


def _page(text: str = "service retirement application", page_no: int = 1) -> ExtractedPage:
    return ExtractedPage(
        handle=PageHandle("hash", "blob.pdf", page_no, "blob.pdf"),
        page_text=text,
        layout=LayoutFeatures(),
        ocr_quality_score=1.0,
    )


class _StubBackend(MLBackend):
    """A backend whose behaviour each test dictates exactly."""

    def __init__(self, *, result=None, raises: Exception | None = None) -> None:
        self._result = result
        self._raises = raises
        self.calls = 0

    @property
    def name(self) -> str:
        return "stub"

    def predict(self, page_text, candidates):
        self.calls += 1
        if self._raises is not None:
            raise self._raises
        return self._result


def _passing_artifact(tmp_path: Path, fingerprint: str, *, candidate=0.9, baseline=0.8) -> Path:
    path = tmp_path / "benchmark_report.json"
    path.write_text(
        json.dumps(
            {
                "fingerprint": fingerprint,
                "verdict": {
                    "candidate_overall_accuracy": candidate,
                    "baseline_overall_accuracy": baseline,
                },
            }
        ),
        encoding="utf-8",
    )
    return path


# --------------------------------------------------------------------------- #
# AC-R1-1 — selection precedence
# --------------------------------------------------------------------------- #
def test_precedence_arg_beats_env_beats_settings(monkeypatch):
    monkeypatch.setenv(CLASSIFIER_IMPL_ENV, "vision")
    assert resolve_impl("ml", "baseline") == "ml"          # arg wins
    assert resolve_impl(None, "baseline") == "vision"      # env beats settings
    monkeypatch.delenv(CLASSIFIER_IMPL_ENV, raising=False)
    assert resolve_impl(None, "vision") == "vision"        # settings used
    assert resolve_impl(None, None) == "baseline"          # default


def test_blank_values_do_not_select(monkeypatch):
    """An empty env var must fall through, not resolve to '' and fail lookup."""
    monkeypatch.setenv(CLASSIFIER_IMPL_ENV, "   ")
    assert resolve_impl(None, None) == "baseline"


def test_unknown_impl_lists_valid_choices(monkeypatch):
    from backend.errors import ClassifierConfigError

    monkeypatch.setenv(CLASSIFIER_IMPL_ENV, "gpt5-turbo")
    with pytest.raises(ClassifierConfigError) as exc:
        build_classifier(_taxonomy())
    message = str(exc.value)
    assert "gpt5-turbo" in message
    for name in ("baseline", "ml", "vision"):
        assert name in message


# --------------------------------------------------------------------------- #
# AC-R1-2 — output contract
# --------------------------------------------------------------------------- #
def test_output_contract_is_wellformed_on_the_mock_backend():
    clf = MLClassifier(_taxonomy(), config=MLConfig(backend="mock"))
    result = clf.classify(_page())
    assert result.document_type == "Service Retirement Application"
    assert result.document_family == "Retirement"
    assert 0.0 <= result.classification_confidence <= 1.0
    assert result.exception_reason is None
    for alt in result.alternatives:
        assert 0.0 <= alt.confidence <= 1.0


def test_alternatives_are_capped_taxonomy_only_and_exclude_the_winner():
    clf = MLClassifier(
        _taxonomy(),
        config=MLConfig(backend="mock"),
        max_alternatives=1,
        backend=_StubBackend(
            result=MLPrediction(
                document_type="Service Retirement Application",
                confidence=0.9,
                alternatives=(
                    ("Service Retirement Application", 0.9),  # the winner — dropped
                    ("Disability Application", 0.5),
                    ("Letter to Retiree", 0.4),
                    ("Not In Taxonomy", 0.99),                # off-taxonomy — dropped
                ),
            )
        ),
    )
    result = clf.classify(_page())
    assert [a.document_type for a in result.alternatives] == ["Disability Application"]


def test_confidence_below_floor_becomes_unknown():
    clf = MLClassifier(
        _taxonomy(),
        config=MLConfig(backend="mock", min_confidence=0.5),
        backend=_StubBackend(
            result=MLPrediction(document_type="Disability Application", confidence=0.2)
        ),
    )
    result = clf.classify(_page())
    assert result.document_type == "unknown"
    assert result.exception_reason is ExceptionReason.UNKNOWN


def test_stricter_of_the_two_floors_applies():
    """Neither the factory nor the config may silently LOWER the bar."""
    clf = MLClassifier(_taxonomy(), confidence_floor=0.7, config=MLConfig(min_confidence=0.15))
    assert clf.confidence_floor == 0.7
    clf = MLClassifier(_taxonomy(), confidence_floor=0.1, config=MLConfig(min_confidence=0.6))
    assert clf.confidence_floor == 0.6


def test_no_module_outside_classify_imports_the_ml_backends():
    """AC-R1-2: the swap must not leak. Only classify/ may name ML internals."""
    guarded = {"MLClassifier", "MockMLBackend", "LocalMLBackend", "EndpointMLBackend"}
    allowed = {
        BACKEND / "classify" / "ml.py",
        BACKEND / "classify" / "ml_backends.py",
        BACKEND / "classify" / "factory.py",
        BACKEND / "classify" / "__init__.py",
    }
    offenders = []
    for py in BACKEND.rglob("*.py"):
        if py in allowed:
            continue
        tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                hit = {a.name for a in node.names} & guarded
                if hit:
                    offenders.append(f"{py.relative_to(REPO_ROOT)} imports {hit}")
    assert not offenders, "; ".join(offenders)


# --------------------------------------------------------------------------- #
# AC-R1-3 — three backends, actionable failures
# --------------------------------------------------------------------------- #
def test_mock_backend_is_the_default_and_needs_nothing():
    assert isinstance(build_ml_backend(MLConfig()), MockMLBackend)


def test_local_backend_without_weights_names_the_fix():
    with pytest.raises(MLBackendUnavailable) as exc:
        build_ml_backend(MLConfig(backend="local", weights_path=None))
    assert "weights_path" in str(exc.value)


def test_local_backend_with_missing_snapshot_dir_fails_fast(tmp_path):
    with pytest.raises(MLBackendUnavailable) as exc:
        build_ml_backend(MLConfig(backend="local", weights_path=str(tmp_path / "nope")))
    assert "not found" in str(exc.value)


def test_unknown_backend_is_rejected():
    with pytest.raises(MLBackendUnavailable) as exc:
        build_ml_backend(MLConfig(backend="telepathy"))
    assert "mock" in str(exc.value)


def test_mock_backend_is_deterministic_across_instances():
    tax = _taxonomy()
    cands = MLClassifier._project_taxonomy(tax)
    a = MockMLBackend().predict("service retirement application", cands)
    b = MockMLBackend().predict("service retirement application", cands)
    assert a == b


def test_mock_keyword_match_requires_a_contiguous_phrase():
    """A page where the words merely co-occur must NOT match the phrase.

    Regression guard: an unordered all-tokens-present test made
    'request for information' fire on a letter containing those three words in
    unrelated sentences, which let a thin type out-score the real one.
    """
    cand = TypeCandidate(
        document_type="Zeta",
        document_family="F",
        keywords=("request for information",),
    )
    scattered = "we received your request today. thanks for the enclosed information."
    contiguous = "this is a request for information about your account"
    assert MockMLBackend._score(cand, scattered.split(), set(scattered.split())) < (
        MockMLBackend._score(cand, contiguous.split(), set(contiguous.split()))
    )


# --------------------------------------------------------------------------- #
# AC-R1-4 — no document content leaves the environment
# --------------------------------------------------------------------------- #
def test_empty_allowlist_permits_nothing():
    with pytest.raises(MLBackendUnavailable) as exc:
        validate_endpoint("https://ml.internal:8443/v1/classify", ())
    assert "empty" in str(exc.value)


def test_endpoint_not_in_allowlist_is_refused():
    with pytest.raises(MLBackendUnavailable) as exc:
        validate_endpoint(
            "https://evil.example.com/v1", ("https://ml.internal:8443",)
        )
    assert "not in ml.allowed_endpoints" in str(exc.value)


def test_allowlisted_endpoint_is_permitted_and_matches_by_origin():
    url = "https://ml.internal:8443/v1/classify"
    assert validate_endpoint(url, ("https://ml.internal:8443/other/path",)) == url


def test_missing_endpoint_url_is_refused():
    with pytest.raises(MLBackendUnavailable):
        validate_endpoint(None, ("https://ml.internal:8443",))


def test_malformed_endpoint_url_is_refused():
    with pytest.raises(MLBackendUnavailable):
        validate_endpoint("not-a-url", ("https://ml.internal:8443",))


@pytest.mark.parametrize(
    "host,private",
    [
        ("localhost", True),
        ("127.0.0.1", True),
        ("10.1.2.3", True),
        ("192.168.0.9", True),
        ("ml-server", True),          # single-label internal name
        ("ml.internal", True),
        ("api.openai.com", False),
        ("8.8.8.8", False),
    ],
)
def test_private_host_classification(host, private):
    assert is_private_host(host) is private


def test_public_allowlisted_endpoint_warns_loudly(caplog):
    with caplog.at_level(logging.WARNING):
        validate_endpoint("https://api.example.com/v1", ("https://api.example.com",))
    assert any("PUBLIC host" in r.message for r in caplog.records)


def test_endpoint_backend_never_opens_a_socket_when_unapproved(monkeypatch):
    """The refusal must happen at construction — before any transport exists."""
    def _boom(*a, **k):  # pragma: no cover - must never run
        raise AssertionError("a socket was opened for an unapproved endpoint")

    monkeypatch.setattr("urllib.request.urlopen", _boom)
    with pytest.raises(MLBackendUnavailable):
        build_ml_backend(
            MLConfig(backend="endpoint", endpoint_url="https://evil.example.com/v1")
        )


def test_api_key_is_read_from_env_and_never_logged_or_stored(monkeypatch, caplog):
    """AC-R1-4: the token must not reach logs, the audit trail, or the instance."""
    secret = "sk-super-secret-value-42"
    monkeypatch.setenv("MY_ML_TOKEN", secret)
    captured = {}

    class _Resp:
        status = 200

        def read(self):
            return json.dumps(
                {"document_type": "Disability Application", "confidence": 0.7}
            ).encode()

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def _opener(request, timeout=None):
        captured["headers"] = dict(request.headers)
        return _Resp()

    cfg = MLConfig(
        backend="endpoint",
        endpoint_url="https://ml.internal:8443/v1",
        allowed_endpoints=("https://ml.internal:8443",),
        api_key_env="MY_ML_TOKEN",
    )
    backend = EndpointMLBackend(cfg, opener=_opener)
    with caplog.at_level(logging.DEBUG):
        result = backend.predict("hello", MLClassifier._project_taxonomy(_taxonomy()))

    assert result.document_type == "Disability Application"
    # The token is sent...
    assert any(secret in str(v) for v in captured["headers"].values())
    # ...but appears nowhere durable.
    assert secret not in caplog.text
    assert secret not in repr(backend.__dict__)
    assert secret not in str(cfg)


def test_named_but_unset_api_key_is_a_clean_error_without_echoing_a_value(monkeypatch):
    monkeypatch.delenv("MY_ML_TOKEN", raising=False)
    backend = EndpointMLBackend(
        MLConfig(
            backend="endpoint",
            endpoint_url="https://ml.internal:8443/v1",
            allowed_endpoints=("https://ml.internal:8443",),
            api_key_env="MY_ML_TOKEN",
        ),
        opener=lambda *a, **k: None,
    )
    with pytest.raises(MLInferenceError) as exc:
        backend.predict("x", [])
    assert "MY_ML_TOKEN" in str(exc.value)


# --------------------------------------------------------------------------- #
# Structured-output validation
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "body",
    [
        b"not json at all",
        b"[]",
        b'{"confidence": 0.9}',                       # no document_type
        b'{"document_type": "", "confidence": 0.9}',  # blank
        b'{"document_type": "X", "confidence": "high"}',  # non-numeric
        b'{"document_type": "X", "confidence": true}',    # bool is not a number
    ],
)
def test_malformed_structured_output_is_a_clean_inference_error(body):
    with pytest.raises(MLInferenceError):
        parse_structured_response(body)


def test_structured_output_clamps_and_sorts():
    pred = parse_structured_response(
        json.dumps(
            {
                "document_type": " Alpha ",
                "confidence": 5.0,
                "alternatives": [
                    {"document_type": "Low", "confidence": 0.1},
                    {"document_type": "High", "confidence": 0.9},
                    {"document_type": "", "confidence": 0.5},      # skipped
                    "garbage",                                      # skipped
                ],
            }
        )
    )
    assert pred.document_type == "Alpha"
    assert pred.confidence == 1.0
    assert [t for t, _ in pred.alternatives] == ["High", "Low"]


# --------------------------------------------------------------------------- #
# AC-R1-5 / AC-R1-6 — fallback and provenance
# --------------------------------------------------------------------------- #
class _RecordingBaseline(DocumentClassifier):
    def __init__(self):
        self.calls = 0

    def classify(self, page):
        from backend.models import ClassificationResult

        self.calls += 1
        return ClassificationResult(
            document_type="Letter to Retiree",
            document_family="Correspondence",
            classification_confidence=0.55,
        )


@pytest.mark.parametrize(
    "backend",
    [
        _StubBackend(raises=MLInferenceError("timeout")),
        _StubBackend(raises=RuntimeError("driver exploded")),
        _StubBackend(result=MLPrediction(document_type="Not A Real Type", confidence=0.99)),
    ],
    ids=["inference-error", "unexpected-error", "off-taxonomy"],
)
def test_every_failure_mode_falls_back_to_baseline(backend, caplog):
    fallback = _RecordingBaseline()
    clf = MLClassifier(_taxonomy(), backend=backend, fallback=fallback)
    with caplog.at_level(logging.WARNING):
        result = clf.classify(_page())

    assert fallback.calls == 1
    assert result.document_type == "Letter to Retiree"
    # AC-R1-6: the record must NOT claim the model classified this page.
    assert result.classifier_version == "baseline@tax-1"
    assert any("falling back to baseline" in r.message for r in caplog.records)


def test_fallback_increments_the_classify_error_metric():
    from backend.observability.metrics import render_metrics, reset_metrics

    reset_metrics()
    clf = MLClassifier(
        _taxonomy(),
        backend=_StubBackend(raises=MLInferenceError("boom")),
        fallback=_RecordingBaseline(),
    )
    clf.classify(_page())
    assert b'kind="classify"' in render_metrics()


def test_model_classified_page_carries_ml_provenance():
    clf = MLClassifier(
        _taxonomy(),
        config=MLConfig(model_name="my-model"),
        backend=_StubBackend(
            result=MLPrediction(document_type="Disability Application", confidence=0.8)
        ),
    )
    assert clf.classify(_page()).classifier_version == "ml/my-model@tax-1"


def test_unavailable_backend_degrades_instead_of_raising(caplog):
    """A misconfigured deployment still processes its archive, at baseline accuracy."""
    fallback = _RecordingBaseline()
    with caplog.at_level(logging.ERROR):
        clf = MLClassifier(
            _taxonomy(),
            config=MLConfig(backend="local", weights_path=None),
            fallback=fallback,
        )
    assert clf.is_degraded
    assert clf.classify(_page()).document_type == "Letter to Retiree"
    assert any("EVERY page will be classified by" in r.message for r in caplog.records)


def test_no_fallback_yields_clean_unknown_never_an_exception():
    clf = MLClassifier(_taxonomy(), backend=_StubBackend(raises=MLInferenceError("x")))
    result = clf.classify(_page())
    assert result.document_type == "unknown"
    assert result.exception_reason is ExceptionReason.UNKNOWN


def test_a_crashing_fallback_still_does_not_raise():
    class _BadFallback(DocumentClassifier):
        def classify(self, page):
            raise RuntimeError("fallback is broken too")

    clf = MLClassifier(
        _taxonomy(),
        backend=_StubBackend(raises=MLInferenceError("x")),
        fallback=_BadFallback(),
    )
    assert clf.classify(_page()).document_type == "unknown"


def test_build_record_prefers_per_page_provenance():
    """AC-R1-6 end of the chain: the PageRecord carries what actually ran."""
    from datetime import datetime, timezone

    from backend.config import load_settings
    from backend.models import ClassificationResult
    from backend.tag import build_record

    record = build_record(
        _page(),
        ClassificationResult(
            document_type="Letter to Retiree",
            document_family="Correspondence",
            classification_confidence=0.5,
            classifier_version="ml/my-model@tax-1",
        ),
        document_instance_id="i",
        page_of_document="1 of 1",
        classifier_version="run-level-version",
        settings=load_settings(),
        classified_at=datetime.now(timezone.utc),
    )
    assert record.classifier_version == "ml/my-model@tax-1"


def test_build_record_keeps_run_level_version_when_engine_supplies_none():
    """Pre-R-1 classifiers leave it None — behaviour must be unchanged (AC-R1-10)."""
    from datetime import datetime, timezone

    from backend.config import load_settings
    from backend.models import ClassificationResult
    from backend.tag import build_record

    record = build_record(
        _page(),
        ClassificationResult(
            document_type="Letter to Retiree",
            document_family="Correspondence",
            classification_confidence=0.5,
        ),
        document_instance_id="i",
        page_of_document="1 of 1",
        classifier_version="run-level-version",
        settings=load_settings(),
        classified_at=datetime.now(timezone.utc),
    )
    assert record.classifier_version == "run-level-version"


# --------------------------------------------------------------------------- #
# AC-R1-9 — timeout is a fallback event
# --------------------------------------------------------------------------- #
def test_endpoint_timeout_becomes_a_fallback_not_a_hang():
    def _slow(request, timeout=None):
        raise TimeoutError("read timed out")

    backend = EndpointMLBackend(
        MLConfig(
            backend="endpoint",
            endpoint_url="https://ml.internal:8443/v1",
            allowed_endpoints=("https://ml.internal:8443",),
            timeout_seconds=0.01,
        ),
        opener=_slow,
    )
    fallback = _RecordingBaseline()
    clf = MLClassifier(_taxonomy(), backend=backend, fallback=fallback)
    assert clf.classify(_page()).document_type == "Letter to Retiree"
    assert fallback.calls == 1


def test_endpoint_passes_the_configured_timeout_through():
    seen = {}

    class _Resp:
        status = 200

        def read(self):
            return b'{"document_type": "Disability Application", "confidence": 0.5}'

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def _opener(request, timeout=None):
        seen["timeout"] = timeout
        return _Resp()

    EndpointMLBackend(
        MLConfig(
            backend="endpoint",
            endpoint_url="https://ml.internal:8443/v1",
            allowed_endpoints=("https://ml.internal:8443",),
            timeout_seconds=12.5,
        ),
        opener=_opener,
    ).predict("x", MLClassifier._project_taxonomy(_taxonomy()))
    assert seen["timeout"] == 12.5


# --------------------------------------------------------------------------- #
# AC-R1-8 — the enablement gate, in every direction
# --------------------------------------------------------------------------- #
def test_gate_refuses_when_no_artifact_exists_and_names_the_command(tmp_path):
    cfg = MLConfig(benchmark_artifact_path=str(tmp_path / "absent.json"))
    with pytest.raises(MLEngineNotBenchmarkedError) as exc:
        assert_benchmarked(cfg, _taxonomy())
    message = str(exc.value)
    assert "docsort bench" in message
    assert "--candidate ml" in message
    assert isinstance(exc.value, ConfigError)


def test_gate_refuses_when_candidate_is_below_baseline(tmp_path):
    tax = _taxonomy()
    fp = benchmark_fingerprint("local-doc-classifier", tax.classifier_version)
    path = _passing_artifact(tmp_path, fp, candidate=0.70, baseline=0.85)
    cfg = MLConfig(benchmark_artifact_path=str(path))
    with pytest.raises(MLEngineNotBenchmarkedError) as exc:
        assert_benchmarked(cfg, tax)
    assert "BELOW baseline" in str(exc.value)


def test_gate_refuses_a_fingerprint_mismatch(tmp_path):
    """A benchmark only licenses the exact (model, taxonomy) it measured."""
    tax = _taxonomy()
    path = _passing_artifact(tmp_path, "some-other-model@tax-9")
    cfg = MLConfig(benchmark_artifact_path=str(path))
    with pytest.raises(MLEngineNotBenchmarkedError) as exc:
        assert_benchmarked(cfg, tax)
    assert "only licenses the exact" in str(exc.value)


def test_gate_refuses_a_corrupt_artifact(tmp_path):
    path = tmp_path / "benchmark_report.json"
    path.write_text("{ not json", encoding="utf-8")
    with pytest.raises(MLEngineNotBenchmarkedError):
        assert_benchmarked(MLConfig(benchmark_artifact_path=str(path)), _taxonomy())


def test_gate_refuses_an_artifact_with_no_verdict(tmp_path):
    tax = _taxonomy()
    path = tmp_path / "benchmark_report.json"
    path.write_text(
        json.dumps(
            {
                "fingerprint": benchmark_fingerprint("local-doc-classifier", "tax-1"),
                "verdict": {},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(MLEngineNotBenchmarkedError) as exc:
        assert_benchmarked(MLConfig(benchmark_artifact_path=str(path)), tax)
    assert "no usable accuracy verdict" in str(exc.value)


def test_gate_passes_on_a_qualifying_artifact(tmp_path):
    tax = _taxonomy()
    fp = benchmark_fingerprint("local-doc-classifier", tax.classifier_version)
    path = _passing_artifact(tmp_path, fp, candidate=0.91, baseline=0.88)
    assert_benchmarked(MLConfig(benchmark_artifact_path=str(path)), tax)  # no raise


def test_gate_passes_on_an_exact_tie(tmp_path):
    """>= not >: a tie on accuracy that wins elsewhere is a legitimate choice."""
    tax = _taxonomy()
    fp = benchmark_fingerprint("local-doc-classifier", tax.classifier_version)
    path = _passing_artifact(tmp_path, fp, candidate=0.8857, baseline=0.8857)
    assert_benchmarked(MLConfig(benchmark_artifact_path=str(path)), tax)


def test_allow_unbenchmarked_overrides_the_gate_but_warns(tmp_path, caplog):
    cfg = MLConfig(
        benchmark_artifact_path=str(tmp_path / "absent.json"), allow_unbenchmarked=True
    )
    with caplog.at_level(logging.WARNING):
        assert_benchmarked(cfg, _taxonomy())
    assert any("STARTING WITHOUT A BENCHMARK" in r.message for r in caplog.records)


def test_factory_enforces_the_gate_so_no_call_site_can_bypass_it(tmp_path):
    cfg = MLConfig(benchmark_artifact_path=str(tmp_path / "absent.json"))
    with pytest.raises(MLEngineNotBenchmarkedError):
        build_classifier(_taxonomy(), impl="ml", ml_config=cfg)


def test_bench_bootstrap_bypass_is_not_reachable_from_config(tmp_path):
    """The bypass is a builder keyword, so settings.yaml can never turn the gate off."""
    from backend.settings_schema import MLSchema

    assert "enforce_benchmark_gate" not in MLSchema.model_fields
    cfg = MLConfig(benchmark_artifact_path=str(tmp_path / "absent.json"))
    clf = build_classifier(
        _taxonomy(), impl="ml", ml_config=cfg, enforce_benchmark_gate=False
    )
    assert isinstance(clf, MLClassifier)


def test_factory_injects_the_baseline_as_the_ml_fallback(tmp_path):
    from backend.classify.baseline import BaselineClassifier

    cfg = MLConfig(benchmark_artifact_path=str(tmp_path / "absent.json"))
    clf = build_classifier(
        _taxonomy(), impl="ml", ml_config=cfg, enforce_benchmark_gate=False
    )
    assert isinstance(clf.fallback, BaselineClassifier)


# --------------------------------------------------------------------------- #
# AC-R1-7 — the benchmark artifact
# --------------------------------------------------------------------------- #
def test_benchmark_artifact_shape_and_gate_compatibility(tmp_path):
    """The artifact bench writes must be exactly what the gate accepts.

    These two live in different modules; a drift between them would disable the
    engine with a confusing error, so the contract is pinned here.
    """
    from backend.bench import BenchmarkReport, EngineRun, write_benchmark
    from backend.scoring import ScoreReport

    tax = _taxonomy()
    fp = benchmark_fingerprint("local-doc-classifier", tax.classifier_version)
    report = BenchmarkReport(
        fingerprint=fp,
        baseline=EngineRun("baseline", "baseline@tax-1", ScoreReport(overall_accuracy=0.80)),
        candidate=EngineRun("ml", "ml/local-doc-classifier@tax-1", ScoreReport(overall_accuracy=0.90)),
        input_dir="corpus",
        ground_truth="labels.csv",
    )
    paths = write_benchmark(report, tmp_path)
    written = paths["benchmark_report_json"]

    payload = json.loads(written.read_text(encoding="utf-8"))
    assert payload["fingerprint"] == fp
    assert payload["verdict"]["candidate_beats_baseline"] is True
    assert payload["verdict"]["accuracy_delta"] == pytest.approx(0.10)
    # The gate accepts what bench produced — the whole point.
    assert_benchmarked(MLConfig(benchmark_artifact_path=str(written)), tax)


def test_benchmark_artifact_is_byte_identical_on_rerun(tmp_path):
    """AC-R1-7 determinism: no timestamps, sorted keys — reviewable in a diff."""
    from backend.bench import BenchmarkReport, EngineRun, write_benchmark
    from backend.scoring import ScoreReport

    def _make(out):
        report = BenchmarkReport(
            fingerprint="m@t",
            baseline=EngineRun("baseline", "b", ScoreReport(overall_accuracy=0.8)),
            candidate=EngineRun("ml", "m", ScoreReport(overall_accuracy=0.9)),
            input_dir="corpus",
            ground_truth="labels.csv",
        )
        return write_benchmark(report, out)["benchmark_report_json"].read_bytes()

    assert _make(tmp_path / "a") == _make(tmp_path / "b")


def test_benchmark_refuses_an_empty_ground_truth(tmp_path):
    """A benchmark with nothing to measure must fail, not emit confident zeros."""
    from backend.bench import run_benchmark
    from backend.errors import ScoringError

    corpus = tmp_path / "corpus"
    corpus.mkdir()
    labels = tmp_path / "labels.csv"
    labels.write_text("page_id,true_type,true_family\n", encoding="utf-8")
    with pytest.raises(ScoringError) as exc:
        run_benchmark(corpus, labels, tmp_path / "out")
    assert "no labels" in str(exc.value)


def test_benchmark_verdict_is_a_tie_aware_comparison():
    from backend.bench import BenchmarkReport, EngineRun
    from backend.scoring import ScoreReport

    def _report(baseline_acc, candidate_acc):
        return BenchmarkReport(
            fingerprint="m@t",
            baseline=EngineRun("baseline", "b", ScoreReport(overall_accuracy=baseline_acc)),
            candidate=EngineRun("ml", "m", ScoreReport(overall_accuracy=candidate_acc)),
            input_dir="c",
            ground_truth="g",
        )

    assert _report(0.80, 0.90).candidate_beats_baseline is True
    assert _report(0.80, 0.80).candidate_beats_baseline is True
    assert _report(0.80, 0.79).candidate_beats_baseline is False


# --------------------------------------------------------------------------- #
# AC-R1-10 — zero regression on the default configuration
# --------------------------------------------------------------------------- #
def test_default_settings_still_select_the_baseline(monkeypatch):
    from backend.classify.baseline import BaselineClassifier
    from backend.config import load_settings

    monkeypatch.delenv(CLASSIFIER_IMPL_ENV, raising=False)
    settings = load_settings()
    assert settings.classify.impl is None
    assert settings.ml.backend == "mock"
    assert settings.ml.allow_unbenchmarked is False
    assert settings.ml.allowed_endpoints == ()   # fails closed by default
    clf = build_classifier(
        _taxonomy(), settings_impl=settings.classify.impl, ml_config=settings.ml
    )
    assert isinstance(clf, BaselineClassifier)


def test_ml_config_projects_every_field_from_yaml():
    """G-4: a field added to the schema but not the projection is silently dead."""
    from backend.config import load_settings
    from backend.settings_schema import MLSchema

    projected = load_settings().ml
    for name in MLSchema.model_fields:
        assert hasattr(projected, name), f"settings.ml.{name} is not projected"


def test_ml_runs_offline_with_no_socket(monkeypatch):
    """G-2: CLASSIFIER_IMPL=ml on the default mock backend touches no network."""
    import socket

    def _no_sockets(*a, **k):  # pragma: no cover - must never run
        raise AssertionError("the mock ML backend opened a socket")

    monkeypatch.setattr(socket, "socket", _no_sockets)
    monkeypatch.setattr("urllib.request.urlopen", _no_sockets)
    clf = MLClassifier(_taxonomy(), config=MLConfig(backend="mock"))
    assert clf.classify(_page()).document_type == "Service Retirement Application"


def test_empty_taxonomy_degrades_rather_than_crashing():
    empty = Taxonomy(classifier_version="v", families=[], exception_classes=["unknown"])
    clf = MLClassifier(empty, fallback=_RecordingBaseline())
    assert clf.classify(_page()).document_type == "Letter to Retiree"


def test_page_with_no_text_falls_back():
    clf = MLClassifier(_taxonomy(), fallback=_RecordingBaseline())
    assert clf.classify(_page(text="")).document_type == "Letter to Retiree"


def test_replace_on_ml_config_is_supported_for_callers():
    """MLConfig is frozen; callers derive variants with dataclasses.replace."""
    cfg = replace(MLConfig(), backend="mock", model_name="x")
    assert cfg.model_name == "x" and cfg.backend == "mock"
