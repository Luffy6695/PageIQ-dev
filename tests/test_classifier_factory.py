"""Tests for the B-3 swappable classifier interface + factory.

Covers B-3 Task 4:
  * factory returns BaselineClassifier (default and explicit),
  * factory returns the MLClassifier,
  * an invalid CLASSIFIER_IMPL raises the config error,
  * every implementation satisfies the DocumentClassifier interface,
  * the existing classification flow still works through the abstraction,
  * no module outside the factory imports a concrete classifier class.

R-1 note: selecting ``ml`` now passes through the benchmark enablement gate. These
tests are about *selection*, not the gate, so they neutralize it explicitly via the
``open_ml_gate`` fixture — the gate's own behaviour is covered in
``tests/test_r1_ml_classifier.py``. Neutralizing it here also keeps the suite
independent of whether a real ``benchmarks/benchmark_report.json`` happens to exist
in the working tree, so these tests behave identically locally and in CI.
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

from backend.classify import (
    BaselineClassifier,
    DocumentClassifier,
    MLClassifier,
    build_classifier,
    supported_impls,
)
from backend.classify.factory import CLASSIFIER_IMPL_ENV, DEFAULT_IMPL
from backend.config import DocType, Family, Taxonomy
from backend.errors import ClassifierConfigError, ConfigError
from backend.models import ExtractedPage, LayoutFeatures, PageHandle

REPO_ROOT = Path(__file__).resolve().parent.parent
BACKEND = REPO_ROOT / "backend"


@pytest.fixture
def open_ml_gate(monkeypatch):
    """Neutralize the R-1 benchmark gate for selection-focused tests."""
    monkeypatch.setattr(
        "backend.classify.factory.assert_benchmarked", lambda config, taxonomy: None
    )


def _taxonomy() -> Taxonomy:
    return Taxonomy(
        classifier_version="test",
        families=[
            Family(name="Fam", types=[DocType(name="Alpha", keywords=["alpha"], form_codes=[])])
        ],
        exception_classes=["unknown"],
    )


# --------------------------------------------------------------------------- #
# Factory selection
# --------------------------------------------------------------------------- #
def test_factory_defaults_to_baseline(monkeypatch):
    monkeypatch.delenv(CLASSIFIER_IMPL_ENV, raising=False)
    clf = build_classifier(_taxonomy())
    assert isinstance(clf, BaselineClassifier)
    assert DEFAULT_IMPL == "baseline"


def test_factory_returns_baseline_when_configured(monkeypatch):
    monkeypatch.setenv(CLASSIFIER_IMPL_ENV, "baseline")
    assert isinstance(build_classifier(_taxonomy()), BaselineClassifier)


def test_factory_returns_ml_when_configured(monkeypatch, open_ml_gate):
    monkeypatch.setenv(CLASSIFIER_IMPL_ENV, "ml")
    assert isinstance(build_classifier(_taxonomy()), MLClassifier)


def test_factory_is_case_insensitive_and_trims(monkeypatch, open_ml_gate):
    monkeypatch.setenv(CLASSIFIER_IMPL_ENV, "  ML  ")
    assert isinstance(build_classifier(_taxonomy()), MLClassifier)


def test_explicit_impl_arg_overrides_env(monkeypatch):
    monkeypatch.setenv(CLASSIFIER_IMPL_ENV, "ml")
    assert isinstance(build_classifier(_taxonomy(), impl="baseline"), BaselineClassifier)


def test_invalid_impl_raises_config_error(monkeypatch):
    monkeypatch.setenv(CLASSIFIER_IMPL_ENV, "gpt5-turbo")
    with pytest.raises(ClassifierConfigError) as exc:
        build_classifier(_taxonomy())
    assert isinstance(exc.value, ConfigError)  # unified config-error hierarchy
    assert "gpt5-turbo" in str(exc.value)
    assert "baseline" in str(exc.value)  # lists valid choices


def test_factory_injects_confidence_floor():
    clf = build_classifier(_taxonomy(), confidence_floor=0.42)
    assert isinstance(clf, BaselineClassifier)
    assert clf.confidence_floor == 0.42


# --------------------------------------------------------------------------- #
# Interface conformance
# --------------------------------------------------------------------------- #
def test_all_registered_impls_satisfy_interface(open_ml_gate):
    for name in supported_impls():
        clf = build_classifier(_taxonomy(), impl=name)
        assert isinstance(clf, DocumentClassifier)
        assert callable(clf.classify)


def test_ml_classifier_satisfies_interface_and_classifies():
    """R-1: the ML engine is a working classifier, not a stub that raises.

    The stub's ``NotImplementedError`` contract is deliberately gone — this is the
    regression guard for it never coming back.
    """
    ml = MLClassifier(_taxonomy())
    assert isinstance(ml, DocumentClassifier)
    page = ExtractedPage(
        handle=PageHandle("b", "b.pdf", 1),
        page_text="alpha",
        layout=LayoutFeatures(),
        ocr_quality_score=1.0,
    )
    result = ml.classify(page)
    assert result.document_type == "Alpha"
    assert result.document_family == "Fam"
    assert 0.0 <= result.classification_confidence <= 1.0


# --------------------------------------------------------------------------- #
# Existing flow works through the abstraction (swap doesn't change caller code)
# --------------------------------------------------------------------------- #
def test_classification_flow_works_through_abstraction(monkeypatch):
    monkeypatch.setenv(CLASSIFIER_IMPL_ENV, "baseline")
    clf: DocumentClassifier = build_classifier(_taxonomy())
    page = ExtractedPage(
        handle=PageHandle("b", "b.pdf", 1),
        page_text="this mentions alpha",
        layout=LayoutFeatures(),
        ocr_quality_score=1.0,
    )
    res = clf.classify(page)  # caller only touches the interface
    assert res.document_type == "Alpha"
    assert res.document_family == "Fam"


def test_pipeline_uses_configured_adapter(monkeypatch, open_ml_gate):
    monkeypatch.setenv(CLASSIFIER_IMPL_ENV, "ml")
    from backend.orchestrator import Pipeline

    pipe = Pipeline()
    assert isinstance(pipe.classifier, MLClassifier)


# --------------------------------------------------------------------------- #
# Architecture guard: only the factory (and package __init__) may import a
# concrete classifier class. Callers depend on the abstraction only.
# --------------------------------------------------------------------------- #
def test_no_module_outside_factory_imports_concrete_classifiers():
    concrete = {"BaselineClassifier", "MLClassifier", "VisionClassifier"}
    # Files allowed to name a concrete class: the classes' own modules, the
    # factory (the one place that knows them), and the package __init__ re-export.
    allowed = {
        BACKEND / "classify" / "baseline.py",
        BACKEND / "classify" / "ml.py",
        BACKEND / "classify" / "vision.py",
        BACKEND / "classify" / "factory.py",
        BACKEND / "classify" / "__init__.py",
    }
    offenders: list[str] = []
    for py in BACKEND.rglob("*.py"):
        if py in allowed:
            continue
        tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                imported = {alias.name for alias in node.names}
                if imported & concrete:
                    offenders.append(f"{py.relative_to(REPO_ROOT)} imports {imported & concrete}")
    assert not offenders, "concrete classifier imported outside the factory: " + "; ".join(offenders)
