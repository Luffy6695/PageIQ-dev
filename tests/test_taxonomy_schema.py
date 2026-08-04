"""Acceptance tests for backend/taxonomy_schema.py (the Pydantic taxonomy model).

Each test maps to an acceptance criterion from the task spec:
  * models compile + validate a well-formed taxonomy
  * invalid hierarchies (missing nested levels) are rejected
  * validation error messages are clear
  * dict AND yaml inputs both work
  * models export to dict / JSON
  * the real config/taxonomy.yaml is valid under the schema
"""
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from backend.taxonomy_schema import (
    Family,
    FormCodePattern,
    Keyword,
    PatternType,
    Taxonomy,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
TAXONOMY_YAML = REPO_ROOT / "config" / "taxonomy.yaml"


def _well_formed() -> dict:
    return {
        "classifier_version": "baseline-0.1",
        "families": [
            {
                "name": "WTC Program",
                "types": [
                    {
                        "name": "WTC Notice of Participation",
                        "keywords": [
                            {
                                "text": "world trade center",
                                "weight": 1.0,
                                "form_code_patterns": [
                                    {"pattern": "FPF 185", "pattern_type": "exact"}
                                ],
                            }
                        ],
                    }
                ],
            }
        ],
        "exception_classes": ["unknown"],
    }


# --------------------------------------------------------------------------- #
# Happy path: dict + yaml input, export
# --------------------------------------------------------------------------- #
def test_validates_well_formed_dict():
    tax = Taxonomy.from_dict(_well_formed())
    assert tax.classifier_version == "baseline-0.1"
    assert tax.families[0].types[0].keywords[0].form_code_patterns[0].pattern == "FPF 185"


def test_validates_well_formed_yaml_string():
    tax = Taxonomy.from_yaml(yaml.safe_dump(_well_formed()))
    assert tax.families[0].name == "WTC Program"


def test_export_to_dict_and_json():
    tax = Taxonomy.from_dict(_well_formed())
    as_dict = tax.to_dict()
    assert as_dict["families"][0]["types"][0]["keywords"][0]["text"] == "world trade center"
    # round-trips through json
    json_str = tax.model_dump_json()
    assert "WTC Program" in json_str


def test_yaml_round_trip_is_stable():
    tax = Taxonomy.from_dict(_well_formed())
    again = Taxonomy.from_yaml(tax.to_yaml())
    assert again.to_dict() == tax.to_dict()


def test_use_enum_values_dumps_plain_strings():
    tax = Taxonomy.from_dict(_well_formed())
    pat = tax.families[0].types[0].keywords[0].form_code_patterns[0]
    # use_enum_values=True -> the stored/dumped value is the plain string.
    assert pat.pattern_type == "exact"
    assert tax.to_dict()["families"][0]["types"][0]["keywords"][0][
        "form_code_patterns"
    ][0]["pattern_type"] == "exact"


# --------------------------------------------------------------------------- #
# Rejecting invalid hierarchies — missing required nested levels
# --------------------------------------------------------------------------- #
def test_rejects_no_families():
    bad = _well_formed()
    bad["families"] = []
    with pytest.raises(ValidationError) as exc:
        Taxonomy.from_dict(bad)
    assert "at least one family" in str(exc.value)


def test_rejects_family_with_no_types():
    bad = _well_formed()
    bad["families"][0]["types"] = []
    with pytest.raises(ValidationError) as exc:
        Taxonomy.from_dict(bad)
    assert "at least one type" in str(exc.value)


def test_rejects_type_with_no_keywords():
    bad = _well_formed()
    bad["families"][0]["types"][0]["keywords"] = []
    with pytest.raises(ValidationError) as exc:
        Taxonomy.from_dict(bad)
    assert "at least one keyword" in str(exc.value)


def test_allows_keyword_with_no_patterns():
    # form_code_patterns is OPTIONAL: most types have no genuine form code, so
    # their keywords carry an empty list (never a keyword echo used as filler).
    ok = _well_formed()
    ok["families"][0]["types"][0]["keywords"][0]["form_code_patterns"] = []
    tax = Taxonomy.from_dict(ok)
    assert tax.families[0].types[0].keywords[0].form_code_patterns == []


def test_form_code_patterns_default_to_empty_when_absent():
    # Omitting the field entirely is valid and yields an empty list.
    data = _well_formed()
    del data["families"][0]["types"][0]["keywords"][0]["form_code_patterns"]
    tax = Taxonomy.from_dict(data)
    assert tax.families[0].types[0].keywords[0].form_code_patterns == []


# --------------------------------------------------------------------------- #
# Field-level validation
# --------------------------------------------------------------------------- #
def test_rejects_blank_required_string():
    bad = _well_formed()
    bad["families"][0]["name"] = "   "
    with pytest.raises(ValidationError) as exc:
        Taxonomy.from_dict(bad)
    assert "family name must be a non-empty string" in str(exc.value)


def test_rejects_unknown_key():
    bad = _well_formed()
    bad["families"][0]["typo_field"] = 123
    with pytest.raises(ValidationError) as exc:
        Taxonomy.from_dict(bad)
    assert "extra" in str(exc.value).lower() or "forbidden" in str(exc.value).lower()


def test_rejects_duplicate_family_names():
    bad = _well_formed()
    bad["families"].append(bad["families"][0])
    with pytest.raises(ValidationError) as exc:
        Taxonomy.from_dict(bad)
    assert "duplicate family names" in str(exc.value)


def test_rejects_non_positive_weight():
    with pytest.raises(ValidationError):
        Keyword(
            text="x",
            weight=0,
            form_code_patterns=[FormCodePattern(pattern="A")],
        )


# --------------------------------------------------------------------------- #
# Pattern-type / regex validation
# --------------------------------------------------------------------------- #
def test_valid_regex_pattern_accepted():
    p = FormCodePattern(pattern=r"W-?4P", pattern_type=PatternType.REGEX)
    assert p.pattern_type == "regex"


def test_invalid_regex_pattern_rejected():
    with pytest.raises(ValidationError) as exc:
        FormCodePattern(pattern="W-4P(", pattern_type="regex")
    assert "invalid regex" in str(exc.value)


def test_exact_pattern_does_not_require_valid_regex():
    # '(' is a broken regex but a fine literal/exact pattern.
    p = FormCodePattern(pattern="W-4P(", pattern_type="exact")
    assert p.pattern == "W-4P("


# --------------------------------------------------------------------------- #
# validate_assignment: mutation re-validates
# --------------------------------------------------------------------------- #
def test_validate_assignment_reruns_validation():
    fam = Family(**_well_formed()["families"][0])
    with pytest.raises(ValidationError):
        fam.name = "   "  # blank -> should be rejected on assignment


# --------------------------------------------------------------------------- #
# Anti-echo guard: form codes must never duplicate a keyword text
# --------------------------------------------------------------------------- #
def test_form_code_echoes_detects_a_keyword_duplicate():
    bad = _well_formed()
    # Make the form code an exact echo of the keyword text -> a fake "signal".
    bad["families"][0]["types"][0]["keywords"][0]["form_code_patterns"] = [
        {"pattern": "world trade center", "pattern_type": "exact"}
    ]
    echoes = Taxonomy.from_dict(bad).form_code_echoes()
    assert echoes == [("WTC Program", "WTC Notice of Participation", "world trade center")]


def test_form_code_echoes_is_case_and_whitespace_insensitive():
    bad = _well_formed()
    bad["families"][0]["types"][0]["keywords"][0]["form_code_patterns"] = [
        {"pattern": "  World   TRADE  Center ", "pattern_type": "exact"}
    ]
    # Near-identical (case + collapsed whitespace) still counts as an echo.
    assert len(Taxonomy.from_dict(bad).form_code_echoes()) == 1


def test_form_code_echoes_empty_for_a_genuine_code():
    # "FPF 185" is not any keyword's text -> a real, independent signal.
    assert Taxonomy.from_dict(_well_formed()).form_code_echoes() == []


# --------------------------------------------------------------------------- #
# The real config file must validate under the schema (end-to-end)
# --------------------------------------------------------------------------- #
def test_real_taxonomy_yaml_is_valid():
    tax = Taxonomy.from_yaml_file(TAXONOMY_YAML)
    assert len(tax.families) >= 1
    names = {f.name for f in tax.families}
    assert "WTC Program" in names
    assert "Beneficiary & Death Benefit" in names
    # FPF 185 survives as a real form-code pattern somewhere.
    patterns = {
        p.pattern
        for f in tax.families
        for t in f.types
        for k in t.keywords
        for p in k.form_code_patterns
    }
    assert "FPF 185" in patterns
    assert "unknown" in tax.exception_classes
