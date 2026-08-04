"""Tests for the B-1 baseline classifier — weighted keyword+form-code+layout engine.

Covers the B-1 acceptance matrix: exact/multiple keyword matches, form-code-only,
layout-only, mixed weighted scoring, confidence normalization, Unknown fallback,
Top-2 alternatives, tie handling, and missing/empty metadata. Integration tests
run against the real shipped taxonomy; regression asserts the pipeline still wires
the classifier end to end.

Scoring model under test:  score = 0.6*keyword + 0.3*form_code + 0.1*layout
"""
from __future__ import annotations

import pytest

from backend.classify.baseline import BaselineClassifier
from backend.config import DocType, Family, Taxonomy, load_settings, load_taxonomy
from backend.models import ExceptionReason, ExtractedPage, LayoutFeatures, PageHandle


# --------------------------------------------------------------------------- #
# Helpers — synthetic taxonomy for precise, deterministic scoring assertions
# --------------------------------------------------------------------------- #
def _taxonomy() -> Taxonomy:
    return Taxonomy(
        classifier_version="test",
        families=[
            Family(
                name="Fam A",
                types=[
                    DocType(
                        name="Alpha",
                        keywords=["alpha one", "alpha two"],
                        form_codes=["FPF 100"],
                    ),
                    DocType(
                        name="Beta",
                        keywords=["beta"],
                        form_codes=["FPF 200"],
                    ),
                ],
            ),
            Family(
                name="Fam B",
                types=[
                    DocType(name="Gamma", keywords=["gamma"], form_codes=[]),
                ],
            ),
        ],
        exception_classes=["unknown"],
    )


def _page(text: str, form_codes: list[str] | None = None, header: str | None = None) -> ExtractedPage:
    return ExtractedPage(
        handle=PageHandle("blob_001", "blob_001.pdf", 1),
        page_text=text,
        layout=LayoutFeatures(form_code_candidates=form_codes or [], header_text=header),
        ocr_quality_score=1.0,
    )


def _clf(floor: float = 0.0) -> BaselineClassifier:
    return BaselineClassifier(_taxonomy(), confidence_floor=floor)


# --------------------------------------------------------------------------- #
# Unit — keyword matching
# --------------------------------------------------------------------------- #
def test_exact_single_keyword_match():
    # 1 of Alpha's 2 keywords -> keyword signal 0.5 -> 0.6*0.5 = 0.30
    res = _clf().classify(_page("this mentions alpha one only"))
    assert res.document_type == "Alpha"
    assert res.classification_confidence == pytest.approx(0.30, abs=1e-4)


def test_multiple_keyword_matches_score_higher():
    # both Alpha keywords -> keyword signal 1.0 -> 0.6*1.0 = 0.60
    res = _clf().classify(_page("alpha one and alpha two together"))
    assert res.document_type == "Alpha"
    assert res.classification_confidence == pytest.approx(0.60, abs=1e-4)


# --------------------------------------------------------------------------- #
# Unit — form-code and layout signals
# --------------------------------------------------------------------------- #
def test_form_code_only_match():
    # form code in text, no keyword -> 0.3*1.0 = 0.30 (no layout candidate)
    res = _clf().classify(_page("document number FPF 100 appears here"))
    assert res.document_type == "Alpha"
    assert res.classification_confidence == pytest.approx(0.30, abs=1e-4)


def test_layout_only_signal_contributes():
    # form code ONLY as an extracted layout candidate (not free text):
    # form_code signal (candidate counts) 0.3 + layout corroboration 0.1 = 0.40
    res = _clf().classify(_page("no keywords in this body", form_codes=["FPF 100"]))
    assert res.document_type == "Alpha"
    assert res.classification_confidence == pytest.approx(0.40, abs=1e-4)


def test_layout_signal_fires_independently_from_header():
    # keyword appears ONLY in the header band, not the body text. The keyword
    # signal scans the full haystack (header is folded in) -> 1 of 2 kw = 0.6*0.5
    # = 0.30; the layout signal fires on the header title match -> +0.1 = 0.40.
    # This proves layout is a distinct positional signal, not a form-code echo.
    res = _clf().classify(_page("unrelated body text", header="Alpha One Form"))
    assert res.document_type == "Alpha"
    assert res.classification_confidence == pytest.approx(0.40, abs=1e-4)


def test_mixed_weighted_scoring_full_signal():
    # both keywords + form code as candidate: 0.6 + 0.3 + 0.1 = 1.0
    res = _clf().classify(_page("alpha one alpha two", form_codes=["FPF 100"]))
    assert res.document_type == "Alpha"
    assert res.classification_confidence == pytest.approx(1.0, abs=1e-4)


# --------------------------------------------------------------------------- #
# Unit — normalization stays within [0, 1]
# --------------------------------------------------------------------------- #
def test_confidence_normalized_never_exceeds_one():
    res = _clf().classify(_page("alpha one alpha two alpha one", form_codes=["FPF 100"]))
    assert 0.0 <= res.classification_confidence <= 1.0
    assert res.classification_confidence == pytest.approx(1.0, abs=1e-4)


# --------------------------------------------------------------------------- #
# Unit — Unknown fallback
# --------------------------------------------------------------------------- #
def test_no_match_returns_unknown():
    res = _clf().classify(_page("nothing relevant whatsoever"))
    assert res.document_type == "unknown"
    assert res.exception_reason is ExceptionReason.UNKNOWN
    assert res.classification_confidence == 0.0


def test_below_floor_returns_unknown():
    # single keyword -> 0.30, but floor is 0.5 -> Unknown, best score still surfaced
    res = _clf(floor=0.5).classify(_page("alpha one only"))
    assert res.document_type == "unknown"
    assert res.exception_reason is ExceptionReason.UNKNOWN
    # the near-miss is surfaced as an alternative for the reviewer
    assert any(a.document_type == "Alpha" for a in res.alternatives)


def test_at_or_above_floor_is_classified():
    res = _clf(floor=0.30).classify(_page("alpha one only"))  # exactly 0.30
    assert res.document_type == "Alpha"
    assert res.exception_reason is None


# --------------------------------------------------------------------------- #
# Unit — Top-N alternatives (04 §4.1: "at least the top 2") & tie handling
# --------------------------------------------------------------------------- #
def test_returns_at_least_top_two_alternatives():
    # match Alpha (1/2 kw = 0.30), Beta (1/1 = 0.60), Gamma (1/1 = 0.60).
    # Beta wins the 0.60 tie by taxonomy order -> alternatives = [Gamma, Alpha].
    res = _clf().classify(_page("alpha one beta gamma"))
    assert res.document_type == "Beta"
    assert len(res.alternatives) >= 2
    alt_types = [a.document_type for a in res.alternatives]
    assert alt_types == ["Gamma", "Alpha"]


def test_alternatives_capped_at_three_and_ranked():
    # 5 matching types -> winner + exactly 3 alternatives (top-3 cap), each with
    # a score <= the winner's and in non-increasing order.
    tax = Taxonomy(
        classifier_version="t",
        families=[
            Family(
                name="F",
                types=[
                    DocType(name=f"T{i}", keywords=[f"kw{i}"], form_codes=[])
                    for i in range(5)
                ],
            )
        ],
        exception_classes=["unknown"],
    )
    res = BaselineClassifier(tax).classify(_page("kw0 kw1 kw2 kw3 kw4"))
    assert len(res.alternatives) == 3
    confs = [a.confidence for a in res.alternatives]
    assert confs == sorted(confs, reverse=True)
    assert res.classification_confidence >= confs[0]


def test_tie_resolved_by_taxonomy_order():
    # Beta (0.6*1.0=0.60) vs Gamma (0.6*1.0=0.60) tie; Alpha wins outright.
    # Among the tie, declaration order (Beta before Gamma) is preserved.
    res = _clf().classify(_page("beta gamma"))
    assert res.document_type == "Beta"  # Beta declared before Gamma
    assert res.alternatives[0].document_type == "Gamma"


def test_alternatives_carry_valid_scores():
    # B-1: "alternatives lists ... runner-up types WITH THEIR SCORES." Every
    # alternative must carry a confidence that is a real number in [0, 1].
    res = _clf().classify(_page("alpha one beta gamma"))
    assert res.alternatives  # at least one runner-up
    for alt in res.alternatives:
        assert isinstance(alt.confidence, float)
        assert 0.0 <= alt.confidence <= 1.0
        assert alt.document_type  # non-empty type name


# --------------------------------------------------------------------------- #
# Unit — output schema matches the 04 data model (B-1 Task 1 / acceptance)
# --------------------------------------------------------------------------- #
def test_result_shape_matches_data_model():
    # Every successful classification carries the four required fields with the
    # right types (04 §4.1: document_type, document_family, classification_
    # confidence 0-1, alternatives[]).
    res = _clf().classify(_page("alpha one alpha two"))
    assert isinstance(res.document_type, str) and res.document_type
    assert isinstance(res.document_family, str) and res.document_family
    assert isinstance(res.classification_confidence, float)
    assert 0.0 <= res.classification_confidence <= 1.0
    assert isinstance(res.alternatives, list)
    assert res.exception_reason is None  # a confident match has no exception


# --------------------------------------------------------------------------- #
# Unit / Edge — missing & malformed metadata
# --------------------------------------------------------------------------- #
def test_empty_page_text_is_unknown():
    res = _clf().classify(_page(""))
    assert res.document_type == "unknown"


def test_none_page_text_does_not_crash():
    page = _page("")
    page.page_text = None  # type: ignore[assignment]  # simulate missing extraction
    res = _clf().classify(page)
    assert res.document_type == "unknown"


def test_case_insensitive_matching():
    res = _clf().classify(_page("ALPHA ONE and Alpha TWO"))
    assert res.document_type == "Alpha"
    assert res.classification_confidence == pytest.approx(0.60, abs=1e-4)


def test_unicode_text_does_not_crash():
    res = _clf().classify(_page("naïve café — alpha one señor"))
    assert res.document_type == "Alpha"


def test_type_with_no_keywords_or_codes_scores_zero():
    tax = Taxonomy(
        classifier_version="t",
        families=[Family(name="F", types=[DocType(name="Empty", keywords=[], form_codes=[])])],
        exception_classes=["unknown"],
    )
    res = BaselineClassifier(tax).classify(_page("anything at all"))
    assert res.document_type == "unknown"


# --------------------------------------------------------------------------- #
# Integration — against the real shipped taxonomy + settings
# --------------------------------------------------------------------------- #
def _real_page(text: str, form_codes: list[str] | None = None) -> ExtractedPage:
    return ExtractedPage(
        handle=PageHandle("blob_001", "blob_001.pdf", 1),
        page_text=text,
        layout=LayoutFeatures(form_code_candidates=form_codes or []),
        ocr_quality_score=1.0,
    )


def test_real_taxonomy_classifies_wtc():
    clf = BaselineClassifier(load_taxonomy())
    res = clf.classify(_real_page("World Trade Center Notice of Participation", ["FPF 185"]))
    assert res.document_family == "WTC Program"
    assert res.exception_reason is None
    assert 0.0 <= res.classification_confidence <= 1.0


def test_real_taxonomy_classifies_beneficiary_by_keyword():
    clf = BaselineClassifier(load_taxonomy())
    res = clf.classify(_real_page("Designation of beneficiary for life insurance"))
    assert res.document_family == "Beneficiary & Death Benefit"


def test_real_taxonomy_unknown_for_gibberish():
    clf = BaselineClassifier(load_taxonomy())
    res = clf.classify(_real_page("xxxxx yyyyy zzzzz qqqqq"))
    assert res.document_type == "unknown"
    assert res.exception_reason is ExceptionReason.UNKNOWN


def test_orchestrator_injects_classify_floor_not_routing_threshold():
    # The Unknown floor must be the LOW C3 classify.min_confidence, NOT the high
    # C6 routing.confidence_threshold — otherwise nearly every keyword-only page
    # (max score 0.6) is forced to "unknown" in the pipeline.
    from backend.orchestrator import Pipeline

    settings = load_settings()
    pipe = Pipeline()
    assert isinstance(pipe.classifier, BaselineClassifier)
    assert pipe.classifier.confidence_floor == settings.classify.min_confidence
    assert pipe.classifier.confidence_floor < settings.routing.confidence_threshold


def test_well_matched_page_auto_classifies_under_production_floor():
    """Regression guard for the floor-divergence bug: a page that clearly matches
    a keyword-only type must classify to that type (not 'unknown') under the REAL
    pipeline floor. Previously the 0.85 routing threshold forced it to unknown."""
    floor = load_settings().classify.min_confidence
    clf = BaselineClassifier(load_taxonomy(), confidence_floor=floor)
    res = clf.classify(_real_page("power of attorney attorney-in-fact"))
    assert res.document_type != "unknown"
    assert res.document_family == "Legal / Compliance / Notary"
    assert res.exception_reason is None


def test_every_page_receives_a_label_never_none():
    """B-1 integration acceptance: a batch produces no pages without a label."""
    clf = BaselineClassifier(load_taxonomy(), confidence_floor=load_settings().classify.min_confidence)
    pages = [
        _real_page("service retirement application"),
        _real_page("garbage nonsense text"),
        _real_page(""),
        _real_page("power of attorney"),
    ]
    for p in pages:
        res = clf.classify(p)
        assert res.document_type  # always non-empty (a type or "unknown")
        assert res.document_family
        assert 0.0 <= res.classification_confidence <= 1.0
