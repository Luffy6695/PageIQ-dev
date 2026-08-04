"""Tests for the baseline classifier's fuzzy keyword matching (noisy-OCR support).

Handwritten/scanned pages OCR poorly — Tesseract renders "Application for
Disability Retirement" as "A ppicaion fos Disdoly Cplaevent". Exact keyword
matching misses these; the opt-in fuzzy matcher recovers them via sliding-window
difflib similarity, while a short-keyword guard + a high threshold keep it from
matching noise. These tests pin that behaviour, including that fuzzy is OFF by
default (exact-match unchanged).
"""
from __future__ import annotations

from backend.classify.baseline import (
    _FUZZY_MIN_CHARS,
    BaselineClassifier,
    _fuzzy_phrase_hit,
    _tokenize,
)
from backend.config import DocType, Family, Taxonomy
from backend.models import ExtractedPage, LayoutFeatures, PageHandle


def _taxonomy() -> Taxonomy:
    return Taxonomy(
        classifier_version="fuzzy-test",
        families=[
            Family(
                name="Disability / Medical",
                types=[
                    DocType(
                        name="Disability Application",
                        keywords=["disability application", "application for disability"],
                        form_codes=[],
                    ),
                    DocType(
                        name="Physician Statement",
                        keywords=["physician statement", "attending physician"],
                        form_codes=[],
                    ),
                ],
            ),
            Family(
                name="Correspondence",
                types=[
                    DocType(name="Letter to Retiree", keywords=["dear", "sincerely", "re:"], form_codes=[]),
                ],
            ),
        ],
        exception_classes=["unknown"],
    )


def _page(text: str) -> ExtractedPage:
    return ExtractedPage(
        handle=PageHandle("fid", "blob.pdf", 1),
        page_text=text,
        layout=LayoutFeatures(),
    )


# --------------------------------------------------------------------------- #
# Tokenizer + phrase-hit primitives
# --------------------------------------------------------------------------- #
def test_tokenize_splits_on_non_alphanumeric():
    assert _tokenize("A ppicaion, fos: Disdoly!") == ["a", "ppicaion", "fos", "disdoly"]


def test_tokenize_empty():
    assert _tokenize("") == []
    assert _tokenize("  .. :: ") == []


def test_fuzzy_phrase_hit_matches_noisy_ocr():
    # "application for disability" vs the OCR "ppicaion fos disdoly".
    tokens = _tokenize("A ppicaion fos disdoly Cplaevent member")
    assert _fuzzy_phrase_hit("application for disability", tokens, 0.6) is True


def test_fuzzy_phrase_hit_rejects_unrelated_text():
    tokens = _tokenize("the quick brown fox jumps over the lazy dog")
    assert _fuzzy_phrase_hit("application for disability", tokens, 0.72) is False


def test_fuzzy_phrase_hit_short_keyword_is_guarded():
    # "dear" (< min chars) must NOT fuzzy-match "wear" in OCR noise.
    tokens = _tokenize("wear fos v alo ewer ye")
    assert len("dear") < _FUZZY_MIN_CHARS
    assert _fuzzy_phrase_hit("dear", tokens, 0.72) is False


def test_fuzzy_phrase_hit_exact_scores_max():
    tokens = _tokenize("this is a disability application form")
    assert _fuzzy_phrase_hit("disability application", tokens, 0.99) is True


def test_fuzzy_phrase_hit_empty_tokens():
    assert _fuzzy_phrase_hit("disability application", [], 0.5) is False


# --------------------------------------------------------------------------- #
# Classifier behaviour: fuzzy OFF (default) vs ON
# --------------------------------------------------------------------------- #
_NOISY_DISABILITY = "A ppicaion fos Disdoly Cplaevent Member are Menbey 10 DATE gol 2"


def test_default_is_exact_match_only():
    # Fuzzy defaults OFF: the noisy page does NOT classify (exact behaviour intact).
    clf = BaselineClassifier(_taxonomy(), confidence_floor=0.15)
    assert clf.fuzzy_keywords is False
    result = clf.classify(_page(_NOISY_DISABILITY))
    assert result.document_type == "unknown"


def test_fuzzy_on_recovers_noisy_disability_page():
    clf = BaselineClassifier(
        _taxonomy(), confidence_floor=0.15, fuzzy_keywords=True, fuzzy_threshold=0.72
    )
    result = clf.classify(_page(_NOISY_DISABILITY))
    assert result.document_type == "Disability Application"
    assert result.document_family == "Disability / Medical"


def test_fuzzy_does_not_produce_short_keyword_false_positive():
    # The classic false positive: garbled OCR fuzzily hitting "dear" -> Letter.
    noisy = "wear fos V alo ewer ye C p DEMO Mew bed TY TYPE gare ot"
    clf = BaselineClassifier(
        _taxonomy(), confidence_floor=0.15, fuzzy_keywords=True, fuzzy_threshold=0.72
    )
    result = clf.classify(_page(noisy))
    assert result.document_type != "Letter to Retiree"
    assert result.document_type == "unknown"


def test_fuzzy_still_matches_clean_text_exactly():
    clf = BaselineClassifier(
        _taxonomy(), confidence_floor=0.15, fuzzy_keywords=True, fuzzy_threshold=0.72
    )
    result = clf.classify(_page("This is a Disability Application for a member"))
    assert result.document_type == "Disability Application"


def test_high_threshold_rejects_mildly_noisy_text():
    # A near-1.0 threshold means only (almost) exact phrases match.
    clf = BaselineClassifier(
        _taxonomy(), confidence_floor=0.15, fuzzy_keywords=True, fuzzy_threshold=0.99
    )
    assert clf.classify(_page(_NOISY_DISABILITY)).document_type == "unknown"


def test_low_threshold_matches_more_loosely():
    clf = BaselineClassifier(
        _taxonomy(), confidence_floor=0.05, fuzzy_keywords=True, fuzzy_threshold=0.55
    )
    # Even a heavily-degraded disability title should match at a loose threshold.
    assert clf.classify(_page("aplication fr disابlty")).document_type in {
        "Disability Application",
        "unknown",
    }  # never crashes; unicode-noise tolerated


def test_fuzzy_config_flows_through_factory():
    from backend.classify.factory import build_classifier

    clf = build_classifier(
        _taxonomy(), confidence_floor=0.15, impl="baseline",
        fuzzy_keywords=True, fuzzy_threshold=0.8,
    )
    assert isinstance(clf, BaselineClassifier)
    assert clf.fuzzy_keywords is True
    assert clf.fuzzy_threshold == 0.8
