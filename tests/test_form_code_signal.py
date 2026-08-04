"""Bug 1 — form-code signal must never double-count a keyword echo.

`form_code_patterns` is the STRONG, independent signal (0.3 weight); keywords are
the WEAK signal (0.6). If a type's form code merely echoes one of its keywords,
the same textual evidence is counted twice, inflating that type's confidence. The
fix makes `form_code_patterns` optional and keeps only genuine codes (`FPF 142`,
`FPF 185`); the taxonomy schema's `form_code_echoes()` guards against regressions.

These are the automated tests from the bug write-up (§4, cases 1–5): config
integrity, the two real codes preserved, no double count, real code still
independent, and no keyword-fallback leak. Case 6 (fixture regression: zero
predicted-type flips, confidence-only shifts) is exercised by the evaluation
harness, not here.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from backend.classify.baseline import BaselineClassifier, _compile_rules
from backend.config import DocType, Family, Taxonomy
from backend.models import ExtractedPage, LayoutFeatures, PageHandle
from backend.taxonomy_schema import Taxonomy as TaxonomySchema

REPO_ROOT = Path(__file__).resolve().parent.parent
TAXONOMY_YAML = REPO_ROOT / "config" / "taxonomy.yaml"

# The only two types with a confirmed, genuine form code today (03 §3.2). Real
# codes for the rest come from Ken's Phase-2 redacted samples — never guessed.
_REAL_CODE_TYPES = {"Life Insurance Beneficiary Form": "FPF 142", "WTC Notice of Participation": "FPF 185"}


def _page(text: str, form_codes: list[str] | None = None) -> ExtractedPage:
    return ExtractedPage(
        handle=PageHandle("blob_001", "blob_001.pdf", 1),
        page_text=text,
        layout=LayoutFeatures(form_code_candidates=form_codes or []),
        ocr_quality_score=1.0,
    )


# --------------------------------------------------------------------------- #
# Case 1 — config integrity: every type's form_code_patterns is empty OR a real
#          code (never a keyword echo), across all 56 types.
# --------------------------------------------------------------------------- #
def test_config_integrity_no_form_code_echoes_anywhere():
    schema = TaxonomySchema.from_yaml_file(TAXONOMY_YAML)
    all_types = [t.name for f in schema.families for t in f.types]
    assert len(all_types) == 56  # the full shipped taxonomy (feat2 baseline-0.2)
    # No form code duplicates its keyword text (case/whitespace-insensitive).
    assert schema.form_code_echoes() == []


# --------------------------------------------------------------------------- #
# Case 2 — the two genuine codes (FPF 142 / FPF 185) are preserved unchanged.
# --------------------------------------------------------------------------- #
def test_fpf_142_and_185_codes_preserved():
    schema = TaxonomySchema.from_yaml_file(TAXONOMY_YAML)
    codes_by_type: dict[str, list[str]] = {}
    for fam in schema.families:
        for t in fam.types:
            codes = [p.pattern for kw in t.keywords for p in kw.form_code_patterns]
            if codes:
                codes_by_type[t.name] = codes
    # Exactly the two types carry a form code, and they are the real ones.
    assert codes_by_type == {
        "Life Insurance Beneficiary Form": ["FPF 142"],
        "WTC Notice of Participation": ["FPF 185"],
    }


# --------------------------------------------------------------------------- #
# Case 3 — no double count: a page with only a keyword scores 0.3 LOWER than it
#          would if that keyword were (wrongly) also a form code.
# --------------------------------------------------------------------------- #
def _one_type_taxonomy(form_codes: list[str]) -> Taxonomy:
    return Taxonomy(
        classifier_version="t",
        families=[
            Family(
                name="Member Identity & Profile",
                types=[DocType(name="Change of Address",
                               keywords=["change of address"], form_codes=form_codes)],
            )
        ],
        exception_classes=["unknown"],
    )


def test_no_double_count_when_form_code_echoes_removed():
    page = _page("this is a change of address request")  # keyword only, no code text
    buggy = BaselineClassifier(_one_type_taxonomy(["change of address"]))  # echo as fake code
    fixed = BaselineClassifier(_one_type_taxonomy([]))  # genuine: no code

    buggy_conf = buggy.classify(page).classification_confidence
    fixed_conf = fixed.classify(page).classification_confidence

    # Both still classify to the same type; only the confidence is honest now.
    assert buggy.classify(page).document_type == "Change of Address"
    assert fixed.classify(page).document_type == "Change of Address"
    # keyword-only signal = 0.6; the fake form-code echo added a spurious 0.3.
    assert fixed_conf == pytest.approx(0.60, abs=1e-4)
    assert buggy_conf == pytest.approx(0.90, abs=1e-4)
    assert buggy_conf - fixed_conf == pytest.approx(0.30, abs=1e-4)


# --------------------------------------------------------------------------- #
# Case 4 — a GENUINE form code stays an independent signal (unchanged behavior).
# --------------------------------------------------------------------------- #
def test_genuine_form_code_still_contributes_independently():
    tax = Taxonomy(
        classifier_version="t",
        families=[
            Family(
                name="Beneficiary & Death Benefit",
                types=[DocType(name="Life Insurance Beneficiary Form",
                               keywords=["life insurance"], form_codes=["fpf 142"])],
            )
        ],
        exception_classes=["unknown"],
    )
    clf = BaselineClassifier(tax)

    keyword_only = clf.classify(_page("life insurance designation")).classification_confidence
    keyword_plus_code = clf.classify(
        _page("life insurance designation form fpf 142")
    ).classification_confidence

    # Keyword alone = 0.6; the real FPF 142 code adds its own independent 0.3.
    assert keyword_only == pytest.approx(0.60, abs=1e-4)
    assert keyword_plus_code == pytest.approx(0.90, abs=1e-4)
    assert keyword_plus_code - keyword_only == pytest.approx(0.30, abs=1e-4)


# --------------------------------------------------------------------------- #
# Case 5 — no keyword-fallback leak: with form_codes empty, the form-code signal
#          contributes EXACTLY 0 even though the keyword is in the page text.
# --------------------------------------------------------------------------- #
def test_form_code_signal_is_zero_without_a_real_code():
    tax = _one_type_taxonomy([])  # Change of Address, no form code
    (rule,) = _compile_rules(tax)
    haystack = "change of address request form"  # the keyword IS present here
    # The keyword signal sees it (0.5..1.0), but the form-code signal must be 0 —
    # it must NOT silently re-match the keyword under the form-code code path.
    # _keyword_signal is an instance method (it consults the fuzzy config); call it
    # on a classifier. tokens=[] is unused on the exact-match (default) path.
    clf = BaselineClassifier(tax)
    assert clf._keyword_signal(rule, haystack, [], False) == pytest.approx(1.0)
    assert BaselineClassifier._form_code_signal(rule, haystack, set()) == 0.0
