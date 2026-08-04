"""Tests for the VisionClassifier (C3, CLASSIFIER_IMPL=vision).

Mock-inference tests: the whole vision path (render -> embed -> nearest-centroid)
runs on the deterministic offline mock backend, no torch required. Also covers
graceful degradation to the injected fallback, the factory wiring, and interface
conformance.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from backend.classify import (
    DocumentClassifier,
    VisionClassifier,
    build_classifier,
    supported_impls,
)
from backend.classify.baseline import BaselineClassifier
from backend.classify.embeddings import MockEmbeddingBackend, VisionConfig
from backend.classify.factory import CLASSIFIER_IMPL_ENV
from backend.config import DocType, Family, Taxonomy
from backend.models import (
    ClassificationResult,
    ExceptionReason,
    ExtractedPage,
    LayoutFeatures,
    PageHandle,
)
from tests.test_extract_documents import _valid_text_pdf


def _taxonomy() -> Taxonomy:
    return Taxonomy(
        classifier_version="vision-test",
        families=[
            Family(
                name="Pension",
                types=[
                    DocType(name="W-4P", keywords=["withholding"], form_codes=["W-4P"]),
                    DocType(name="POA", keywords=["attorney"], form_codes=["FPF185"]),
                    DocType(name="EFT", keywords=["direct deposit"], form_codes=["EFT10"]),
                ],
            )
        ],
        exception_classes=["unknown"],
    )


def _page(tmp_path: Path, text: str, name: str = "blob.pdf", page_no: int = 1) -> ExtractedPage:
    pdf = _valid_text_pdf(tmp_path / name, text)
    handle = PageHandle("fid", name, page_no, source_file_path=str(pdf))
    return ExtractedPage(handle=handle, page_text=text, layout=LayoutFeatures())


def _mock_config() -> VisionConfig:
    return VisionConfig(backend="mock", embedding_dim=256)


# --------------------------------------------------------------------------- #
# Interface + construction
# --------------------------------------------------------------------------- #
def test_vision_classifier_is_a_document_classifier(tmp_path):
    clf = VisionClassifier(_taxonomy(), config=_mock_config())
    assert isinstance(clf, DocumentClassifier)
    assert clf.uses_mock_backend is True
    assert clf.backend_name == "mock"


def test_construction_seeds_one_prototype_per_type():
    clf = VisionClassifier(_taxonomy(), config=_mock_config())
    assert len(clf._prototypes) == 3
    assert {p.doc_type for p in clf._prototypes} == {"W-4P", "POA", "EFT"}


# --------------------------------------------------------------------------- #
# Mock-inference classification
# --------------------------------------------------------------------------- #
def test_classify_returns_valid_result(tmp_path):
    clf = VisionClassifier(_taxonomy(), config=_mock_config())
    res = clf.classify(_page(tmp_path, "W-4P withholding certificate"))
    assert isinstance(res, ClassificationResult)
    assert res.document_type in {"W-4P", "POA", "EFT"}
    assert res.document_family == "Pension"
    assert 0.0 <= res.classification_confidence <= 1.0


def test_classify_is_deterministic(tmp_path):
    clf = VisionClassifier(_taxonomy(), config=_mock_config())
    page = _page(tmp_path, "attorney power")
    a = clf.classify(page)
    b = clf.classify(page)
    assert (a.document_type, a.classification_confidence) == (
        b.document_type,
        b.classification_confidence,
    )


def test_classify_surfaces_alternatives(tmp_path):
    clf = VisionClassifier(_taxonomy(), config=_mock_config(), max_alternatives=2)
    res = clf.classify(_page(tmp_path, "some page text"))
    assert len(res.alternatives) <= 2
    for alt in res.alternatives:
        assert 0.0 <= alt.confidence <= 1.0
        assert alt.document_type != res.document_type


def test_high_confidence_floor_forces_unknown(tmp_path):
    # A floor above any achievable nearest-centroid confidence -> unknown.
    clf = VisionClassifier(
        _taxonomy(), config=VisionConfig(backend="mock", min_confidence=0.999)
    )
    res = clf.classify(_page(tmp_path, "whatever"))
    assert res.document_type == "unknown"
    assert res.document_family == "Exception Classes"
    assert res.exception_reason is ExceptionReason.UNKNOWN


def test_empty_taxonomy_degrades_without_crashing(tmp_path):
    empty = Taxonomy(classifier_version="v", families=[], exception_classes=["unknown"])
    clf = VisionClassifier(empty, config=_mock_config())
    res = clf.classify(_page(tmp_path, "text"))
    assert res.document_type == "unknown"


def test_fit_refines_centroids_toward_exemplars(tmp_path):
    clf = VisionClassifier(_taxonomy(), config=_mock_config())
    # An exemplar page for W-4P should pull that centroid so the same page classifies
    # as W-4P with at least as much confidence as before fitting.
    page = _page(tmp_path, "withholding W-4P", name="ex.pdf")
    before = clf.classify(page)
    clf.fit([(page, "W-4P")])
    after = clf.classify(page)
    assert after.document_type == "W-4P"
    if before.document_type == "W-4P":
        assert after.classification_confidence >= before.classification_confidence


def test_fit_ignores_unknown_label(tmp_path):
    clf = VisionClassifier(_taxonomy(), config=_mock_config())
    page = _page(tmp_path, "text", name="ex.pdf")
    clf.fit([(page, "NotATaxonomyType")])  # must not raise
    assert len(clf._prototypes) == 3


# --------------------------------------------------------------------------- #
# Graceful degradation
# --------------------------------------------------------------------------- #
def test_unrenderable_page_falls_back_to_baseline(tmp_path):
    taxonomy = _taxonomy()
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"%PDF not a real pdf")
    handle = PageHandle("fid", "bad.pdf", 1, source_file_path=str(bad))
    # Text still names W-4P, so the baseline fallback should classify it.
    page = ExtractedPage(
        handle=handle, page_text="W-4P withholding", layout=LayoutFeatures()
    )
    clf = VisionClassifier(
        taxonomy, config=_mock_config(), fallback=BaselineClassifier(taxonomy)
    )
    res = clf.classify(page)
    assert res.document_type == "W-4P"


def test_unrenderable_page_without_fallback_is_unreadable(tmp_path):
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"%PDF not a real pdf")
    handle = PageHandle("fid", "bad.pdf", 1, source_file_path=str(bad))
    page = ExtractedPage(handle=handle, page_text="anything", layout=LayoutFeatures())
    clf = VisionClassifier(_taxonomy(), config=_mock_config(), fallback=None)
    res = clf.classify(page)
    assert res.document_type == "unknown"
    assert res.exception_reason is ExceptionReason.UNREADABLE


def test_embedding_failure_degrades(tmp_path, monkeypatch):
    taxonomy = _taxonomy()
    clf = VisionClassifier(
        taxonomy, config=_mock_config(), fallback=BaselineClassifier(taxonomy)
    )

    # Make the backend raise at classify time (but not during seeding, which already
    # happened in __init__) to exercise the try/except around embedding.
    def boom(_images):
        raise RuntimeError("gpu exploded")

    monkeypatch.setattr(clf.backend, "embed", lambda img: boom([img]))
    res = clf.classify(_page(tmp_path, "attorney"))
    assert isinstance(res, ClassificationResult)  # degraded, not crashed


def test_fallback_failure_still_returns_unknown(tmp_path, monkeypatch):
    class ExplodingFallback(DocumentClassifier):
        def classify(self, page):  # noqa: ARG002
            raise RuntimeError("fallback broke too")

    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"%PDF broken")
    handle = PageHandle("fid", "bad.pdf", 1, source_file_path=str(bad))
    page = ExtractedPage(handle=handle, page_text="x", layout=LayoutFeatures())
    clf = VisionClassifier(_taxonomy(), config=_mock_config(), fallback=ExplodingFallback())
    res = clf.classify(page)
    assert res.document_type == "unknown"  # never propagates the exception


# --------------------------------------------------------------------------- #
# Factory wiring
# --------------------------------------------------------------------------- #
def test_vision_is_a_supported_impl():
    assert "vision" in supported_impls()


def test_factory_builds_vision_with_baseline_fallback(monkeypatch):
    monkeypatch.setenv(CLASSIFIER_IMPL_ENV, "vision")
    clf = build_classifier(_taxonomy(), vision_config=_mock_config())
    assert isinstance(clf, VisionClassifier)
    assert isinstance(clf.fallback, BaselineClassifier)


def test_factory_vision_injects_confidence_floor(monkeypatch):
    monkeypatch.setenv(CLASSIFIER_IMPL_ENV, "vision")
    clf = build_classifier(_taxonomy(), confidence_floor=0.3, vision_config=_mock_config())
    assert isinstance(clf, VisionClassifier)
    # config floor (0.15) vs injected (0.3) -> stricter wins.
    assert clf.confidence_floor == pytest.approx(0.3)


def test_factory_vision_defaults_to_mock_config_when_none(monkeypatch):
    monkeypatch.setenv(CLASSIFIER_IMPL_ENV, "vision")
    clf = build_classifier(_taxonomy())  # no vision_config
    assert isinstance(clf, VisionClassifier)
    # No local weights -> mock backend, offline.
    assert clf.uses_mock_backend is True


def test_injected_backend_is_used():
    be = MockEmbeddingBackend(64)
    clf = VisionClassifier(_taxonomy(), backend=be)
    assert clf.backend is be
