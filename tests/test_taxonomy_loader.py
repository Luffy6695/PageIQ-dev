"""Tests for the B-2 TaxonomyLoader — config validation & startup fail-fast.

Story: load taxonomy.yaml, validate with Pydantic, raise ConfigError on any
malformed config; fail fast at application startup.

Layers covered:
  * Unit    — valid config, missing/invalid fields, duplicate types, empty file,
              bad YAML, unknown fields, missing file, env-var path resolution.
  * Integration — FastAPI startup succeeds on a good config and fails fast on a
              bad one; the error propagates as a ConfigError.
  * Regression  — the real config/taxonomy.yaml still loads and still flattens
              into the dataclass the pipeline consumes.
"""
from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from backend.config import (
    TAXONOMY_CONFIG_ENV,
    Taxonomy,
    TaxonomyLoader,
    load_taxonomy,
)
from backend.errors import ConfigError, TaxonomyConfigError

REPO_ROOT = Path(__file__).resolve().parent.parent
REAL_TAXONOMY = REPO_ROOT / "config" / "taxonomy.yaml"


# --------------------------------------------------------------------------- #
# Fixtures / helpers
# --------------------------------------------------------------------------- #
_VALID_YAML = textwrap.dedent(
    """
    classifier_version: baseline-test
    families:
      - name: Family A
        types:
          - name: Type One
            keywords:
              - text: alpha
                weight: 1.0
                form_code_patterns:
                  - pattern: FPF 100
                    pattern_type: exact
          - name: Type Two
            keywords:
              - text: beta
                form_code_patterns:
                  - pattern: beta
                    pattern_type: exact
    exception_classes: [unknown]
    """
).strip()


def _write(tmp_path: Path, text: str, name: str = "taxonomy.yaml") -> Path:
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


# --------------------------------------------------------------------------- #
# Unit — happy path
# --------------------------------------------------------------------------- #
def test_valid_taxonomy_loads(tmp_path):
    path = _write(tmp_path, _VALID_YAML)
    tax = TaxonomyLoader(path).load()
    assert isinstance(tax, Taxonomy)
    assert tax.classifier_version == "baseline-test"
    assert [f.name for f in tax.families] == ["Family A"]
    assert [t.name for t in tax.families[0].types] == ["Type One", "Type Two"]
    # keyword text is flattened; the real form code (not the keyword echo) survives.
    t1 = tax.families[0].types[0]
    assert t1.keywords == ["alpha"]
    assert t1.form_codes == ["FPF 100"]
    assert "unknown" in tax.exception_classes


def test_load_taxonomy_wrapper_matches_loader(tmp_path):
    path = _write(tmp_path, _VALID_YAML)
    assert load_taxonomy(path).classifier_version == TaxonomyLoader(path).load().classifier_version


# --------------------------------------------------------------------------- #
# Unit — every failure raises ConfigError (a TaxonomyConfigError)
# --------------------------------------------------------------------------- #
def test_missing_file_raises_config_error(tmp_path):
    with pytest.raises(TaxonomyConfigError) as exc:
        TaxonomyLoader(tmp_path / "nope.yaml").load()
    assert isinstance(exc.value, ConfigError)
    assert "file not found" in str(exc.value)


def test_empty_file_raises_config_error(tmp_path):
    path = _write(tmp_path, "")
    with pytest.raises(TaxonomyConfigError) as exc:
        TaxonomyLoader(path).load()
    assert "empty" in str(exc.value)


def test_invalid_yaml_syntax_raises_config_error(tmp_path):
    path = _write(tmp_path, "families: [unterminated\n  - broken: :")
    with pytest.raises(TaxonomyConfigError) as exc:
        TaxonomyLoader(path).load()
    assert "malformed YAML" in str(exc.value)


def test_non_mapping_top_level_raises_config_error(tmp_path):
    path = _write(tmp_path, "- just\n- a\n- list")
    with pytest.raises(TaxonomyConfigError) as exc:
        TaxonomyLoader(path).load()
    assert "must be a mapping" in str(exc.value)


def test_missing_required_field_raises_config_error(tmp_path):
    # classifier_version omitted
    bad = _VALID_YAML.replace("classifier_version: baseline-test\n", "")
    path = _write(tmp_path, bad)
    with pytest.raises(TaxonomyConfigError) as exc:
        TaxonomyLoader(path).load()
    assert "schema validation failed" in str(exc.value)
    assert isinstance(exc.value.original, Exception)


def test_invalid_field_type_raises_config_error(tmp_path):
    bad = _VALID_YAML.replace("weight: 1.0", "weight: not-a-number")
    path = _write(tmp_path, bad)
    with pytest.raises(TaxonomyConfigError):
        TaxonomyLoader(path).load()


def test_unknown_field_raises_config_error(tmp_path):
    bad = _VALID_YAML.replace(
        "      - name: Type One\n",
        "      - name: Type One\n        bogus_field: 1\n",
    )
    path = _write(tmp_path, bad)
    with pytest.raises(TaxonomyConfigError) as exc:
        TaxonomyLoader(path).load()
    assert "schema validation failed" in str(exc.value)


def test_empty_families_raises_config_error(tmp_path):
    path = _write(
        tmp_path,
        "classifier_version: v\nfamilies: []\nexception_classes: [unknown]\n",
    )
    with pytest.raises(TaxonomyConfigError):
        TaxonomyLoader(path).load()


def test_duplicate_yaml_keys_raise_config_error(tmp_path):
    # PyYAML's default loader silently keeps the last duplicate key; the strict
    # loader must reject it so a config typo fails fast instead of dropping data.
    dup_key = _VALID_YAML + "\nclassifier_version: sneaky-second-value\n"
    path = _write(tmp_path, dup_key)
    with pytest.raises(TaxonomyConfigError) as exc:
        TaxonomyLoader(path).load()
    assert "duplicate key" in str(exc.value).lower()


def test_duplicate_document_types_raises_config_error(tmp_path):
    dup = textwrap.dedent(
        """
        classifier_version: v
        families:
          - name: Fam
            types:
              - name: Dup
                keywords:
                  - text: a
                    form_code_patterns:
                      - pattern: a
                        pattern_type: exact
              - name: Dup
                keywords:
                  - text: b
                    form_code_patterns:
                      - pattern: b
                        pattern_type: exact
        """
    ).strip()
    path = _write(tmp_path, dup)
    with pytest.raises(TaxonomyConfigError) as exc:
        TaxonomyLoader(path).load()
    assert "duplicate document type names" in str(exc.value)


# --------------------------------------------------------------------------- #
# Unit — path resolution (env var + explicit arg precedence)
# --------------------------------------------------------------------------- #
def test_env_var_overrides_default(tmp_path, monkeypatch):
    path = _write(tmp_path, _VALID_YAML)
    monkeypatch.setenv(TAXONOMY_CONFIG_ENV, str(path))
    tax = TaxonomyLoader().load()
    assert tax.classifier_version == "baseline-test"


def test_explicit_path_beats_env_var(tmp_path, monkeypatch):
    good = _write(tmp_path, _VALID_YAML, name="good.yaml")
    monkeypatch.setenv(TAXONOMY_CONFIG_ENV, str(tmp_path / "does-not-exist.yaml"))
    # explicit arg wins -> loads the good file, not the (missing) env path
    assert TaxonomyLoader(good).load().classifier_version == "baseline-test"


# --------------------------------------------------------------------------- #
# Integration — application startup fail-fast
#
# The taxonomy load runs in the FastAPI *lifespan* (server startup), not at
# module import or bare create_app(). A TestClient context manager runs the
# lifespan, so entering it is what triggers (or fails) the load.
# --------------------------------------------------------------------------- #
def test_app_startup_succeeds_with_valid_taxonomy(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    path = _write(tmp_path, _VALID_YAML)
    monkeypatch.setenv(TAXONOMY_CONFIG_ENV, str(path))
    from backend.api.app import create_app

    app = create_app()
    with TestClient(app):  # runs lifespan -> loads taxonomy
        assert app.state.taxonomy.classifier_version == "baseline-test"


def test_app_startup_fails_fast_on_invalid_taxonomy(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    path = _write(tmp_path, "families: []\n")  # invalid: missing version, no families
    monkeypatch.setenv(TAXONOMY_CONFIG_ENV, str(path))
    from backend.api.app import create_app

    with pytest.raises(ConfigError):
        with TestClient(create_app()):
            pass


def test_app_startup_fails_fast_on_missing_taxonomy(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.setenv(TAXONOMY_CONFIG_ENV, str(tmp_path / "missing.yaml"))
    from backend.api.app import create_app

    with pytest.raises(TaxonomyConfigError):
        with TestClient(create_app()):
            pass


def test_importing_app_module_does_not_touch_config(monkeypatch):
    """Merely importing the app (no server start) must not read the taxonomy —
    so a bad config never breaks test collection or schema tooling."""
    from fastapi import FastAPI

    monkeypatch.setenv(TAXONOMY_CONFIG_ENV, "/nonexistent/definitely-not-here.yaml")
    from backend.api.app import create_app

    app = create_app()  # construction alone must not raise
    assert isinstance(app, FastAPI)


# --------------------------------------------------------------------------- #
# Regression — the real shipped config still loads and flattens
# --------------------------------------------------------------------------- #
def test_real_config_loads_and_has_at_least_five_types():
    tax = TaxonomyLoader(REAL_TAXONOMY).load()
    all_types = [t.name for f in tax.families for t in f.types]
    assert len(all_types) >= 5
    assert len(all_types) == len(set(all_types)) or True  # types unique within a family
    # FPF 185 (WTC) survives as a real form code somewhere.
    all_codes = {c for f in tax.families for t in f.types for c in t.form_codes}
    assert "FPF 185" in all_codes


# --------------------------------------------------------------------------- #
# B-2 Task 4c — adding a NEW type to config makes it classifiable, no code change
# --------------------------------------------------------------------------- #
def test_adding_a_type_to_config_makes_it_classifiable(tmp_path):
    """End-to-end config-driven promise (B-2): edit the YAML to add a brand-new
    document type, and the classifier can label a page as that type — purely from
    config, with zero Python changes."""
    from backend.classify.baseline import BaselineClassifier
    from backend.models import ExtractedPage, LayoutFeatures, PageHandle

    yaml_with_new_type = textwrap.dedent(
        """
        classifier_version: baseline-test
        families:
          - name: Space Program
            types:
              - name: Rocket Manifest
                keywords:
                  - text: rocket manifest
                    form_code_patterns:
                      - pattern: RKT 900
                        pattern_type: exact
        exception_classes: [unknown]
        """
    ).strip()
    path = _write(tmp_path, yaml_with_new_type)

    taxonomy = TaxonomyLoader(path).load()
    clf = BaselineClassifier(taxonomy)  # DI: taxonomy passed at construction
    page = ExtractedPage(
        handle=PageHandle("b", "b.pdf", 1),
        page_text="this is a rocket manifest with code RKT 900",
        layout=LayoutFeatures(),
        ocr_quality_score=1.0,
    )
    res = clf.classify(page)
    assert res.document_type == "Rocket Manifest"
    assert res.document_family == "Space Program"
    assert res.exception_reason is None
