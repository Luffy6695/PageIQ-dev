"""Config loads from config/ and reflects the spec defaults (03/04/07)."""
import re

import pytest

from backend.config import load_settings, load_taxonomy
from backend.errors import ConfigError, SettingsConfigError


def test_taxonomy_loads_families_and_types():
    tax = load_taxonomy()
    assert tax.classifier_version
    assert tax.families, "taxonomy must define at least one family"
    names = {f.name for f in tax.families}
    # Families from docs/context/03_TAXONOMY.md.
    assert "Beneficiary & Death Benefit" in names
    assert "WTC Program" in names
    # Exception classes are first-class (03 §3.4).
    assert "unknown" in tax.exception_classes


def test_wtc_form_code_is_configured():
    tax = load_taxonomy()
    codes = {
        code
        for fam in tax.families
        for t in fam.types
        for code in t.form_codes
    }
    assert "FPF 185" in codes  # WTC Notice of Participation (03 §3.2)


def test_settings_defaults_match_spec():
    s = load_settings()
    # PII OFF by default until client confirms in writing (04 §PII note, 07).
    assert s.pii.extract_member_identifier is False
    assert s.pii.extract_member_name is False
    # Sensitive families always reviewed (07 §defaults).
    assert "Legal / Compliance / Notary" in s.routing.always_review_families
    assert 0.0 < s.routing.confidence_threshold <= 1.0
    assert "csv" in s.output.formats and "jsonl" in s.output.formats
    # D-3 ALWAYS_REVIEW_TYPES loads (empty by default; families cover the set).
    assert isinstance(s.routing.always_review_types, list)


def test_always_review_types_loads_from_config(tmp_path):
    p = tmp_path / "settings.yaml"
    p.write_text(
        "routing:\n"
        "  confidence_threshold: 0.7\n"
        "  always_review_types:\n"
        "    - QDRO\n"
        "    - Death Certificate\n",
        encoding="utf-8",
    )
    s = load_settings(p)
    assert s.routing.always_review_types == ["QDRO", "Death Certificate"]


# --------------------------------------------------------------------------- #
# D-4 — per-type threshold overrides + validation (fail-fast)
# --------------------------------------------------------------------------- #
def test_per_type_thresholds_default_empty():
    # Backward compatibility: absent per_type_thresholds -> empty dict, global used.
    s = load_settings()
    assert s.routing.per_type_thresholds == {}


def test_per_type_thresholds_load_from_config(tmp_path):
    p = tmp_path / "settings.yaml"
    p.write_text(
        "routing:\n"
        "  confidence_threshold: 0.7\n"
        "  per_type_thresholds:\n"
        '    "Death Benefit Claim": 0.95\n'
        '    "Notarized Affidavit": 0.9\n',
        encoding="utf-8",
    )
    s = load_settings(p)
    assert s.routing.per_type_thresholds == {
        "Death Benefit Claim": 0.95,
        "Notarized Affidavit": 0.9,
    }


def test_threshold_for_uses_override_then_global(tmp_path):
    p = tmp_path / "settings.yaml"
    p.write_text(
        "routing:\n"
        "  confidence_threshold: 0.7\n"
        "  per_type_thresholds:\n"
        '    "Death Benefit Claim": 0.95\n',
        encoding="utf-8",
    )
    routing = load_settings(p).routing
    assert routing.threshold_for("Death Benefit Claim") == 0.95  # override
    assert routing.threshold_for("EFT / Direct Deposit Authorization") == 0.7  # global
    # Case-insensitive override match.
    assert routing.threshold_for("death benefit claim") == 0.95


def test_invalid_global_threshold_above_one_raises(tmp_path):
    p = tmp_path / "settings.yaml"
    p.write_text("routing:\n  confidence_threshold: 1.5\n", encoding="utf-8")
    with pytest.raises(SettingsConfigError, match="confidence_threshold"):
        load_settings(p)


def test_invalid_per_type_threshold_above_one_raises(tmp_path):
    p = tmp_path / "settings.yaml"
    p.write_text(
        "routing:\n"
        "  confidence_threshold: 0.7\n"
        "  per_type_thresholds:\n"
        '    "Death Benefit Claim": 1.2\n',
        encoding="utf-8",
    )
    with pytest.raises(SettingsConfigError, match="per_type_thresholds"):
        load_settings(p)


def test_invalid_per_type_threshold_below_zero_raises(tmp_path):
    p = tmp_path / "settings.yaml"
    p.write_text(
        "routing:\n"
        "  confidence_threshold: 0.7\n"
        "  per_type_thresholds:\n"
        '    "QDRO": -0.1\n',
        encoding="utf-8",
    )
    with pytest.raises(SettingsConfigError, match="QDRO"):
        load_settings(p)


def test_non_numeric_threshold_raises(tmp_path):
    p = tmp_path / "settings.yaml"
    p.write_text(
        'routing:\n  per_type_thresholds:\n    "QDRO": "high"\n', encoding="utf-8"
    )
    with pytest.raises(SettingsConfigError):
        load_settings(p)


def test_boolean_threshold_rejected(tmp_path):
    # bool is an int subclass; must not slip through as 1.0/0.0.
    p = tmp_path / "settings.yaml"
    p.write_text("routing:\n  confidence_threshold: true\n", encoding="utf-8")
    with pytest.raises(SettingsConfigError):
        load_settings(p)


def test_per_type_thresholds_wrong_shape_raises(tmp_path):
    p = tmp_path / "settings.yaml"
    p.write_text(
        "routing:\n  per_type_thresholds:\n    - QDRO\n    - Death Certificate\n",
        encoding="utf-8",
    )
    with pytest.raises(SettingsConfigError, match="must be a mapping"):
        load_settings(p)


def test_settings_config_error_is_a_config_error(tmp_path):
    # Callers (CLI, API startup) can catch the ConfigError base uniformly.
    p = tmp_path / "settings.yaml"
    p.write_text("routing:\n  confidence_threshold: 2\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_settings(p)


def test_boundary_thresholds_zero_and_one_are_valid(tmp_path):
    # [0.0, 1.0] inclusive — regression guard on the boundary comparison.
    p = tmp_path / "settings.yaml"
    p.write_text(
        "routing:\n"
        "  confidence_threshold: 1.0\n"
        "  per_type_thresholds:\n"
        '    "QDRO": 0.0\n',
        encoding="utf-8",
    )
    routing = load_settings(p).routing
    assert routing.confidence_threshold == 1.0
    assert routing.threshold_for("QDRO") == 0.0


# --------------------------------------------------------------------------- #
# Extract config (C2) — OCR threshold + compiled, config-driven patterns
# --------------------------------------------------------------------------- #
def test_extract_config_loads_and_compiles():
    ex = load_settings().extract
    assert 0.0 < ex.ocr_min_quality <= 1.0
    assert ex.native_min_chars >= 1
    # Patterns are pre-compiled, case-insensitive regex — not raw strings.
    assert ex.form_code and all(isinstance(p, re.Pattern) for p in ex.form_code)
    assert any(p.search("FPF 185") for p in ex.form_code)
    assert any(p.search("Rev 5/21") for p in ex.revision)  # A-3 revision codes
    assert any(p.search("NOTARY PUBLIC") for p in ex.notary)  # case-insensitive
    assert any(p.search("page 2 of 3") for p in ex.page_x_of_y)


def test_extract_config_defaults_when_section_missing(tmp_path):
    p = tmp_path / "settings.yaml"
    p.write_text("routing:\n  confidence_threshold: 0.9\n", encoding="utf-8")
    ex = load_settings(p).extract
    assert ex.ocr_min_quality == 0.55  # default applied
    assert ex.form_code  # default patterns compiled


def test_extract_config_bad_regex_raises(tmp_path):
    p = tmp_path / "settings.yaml"
    p.write_text('extract:\n  patterns:\n    form_code: ["(unclosed"]\n', encoding="utf-8")
    with pytest.raises(ValueError, match="invalid regex"):
        load_settings(p)
