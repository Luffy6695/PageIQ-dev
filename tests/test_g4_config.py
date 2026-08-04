"""G-4 — All Key Behavior Driven by Configuration.

Covers the story's acceptance criteria and test cases:
  * TC-G4-01 — taxonomy change via config (no code change);
  * TC-G4-02 — routing threshold change via config re-routes pages;
  * TC-G4-03 — an invalid config reports EVERY bad field, not just the first;
  * TC-G4-04 — output.formats drives which files are produced;
  * TC-G4-05 — the config reference documents every field (type, default, desc).

Plus the audit moves this story made (classifier weights, segmentation continuity
weights) are shown to be config-driven, and settings are validated at startup.
"""
from __future__ import annotations

import importlib.util
import textwrap
from datetime import datetime
from pathlib import Path

import pytest
from pydantic import BaseModel

from backend.classify.baseline import BaselineClassifier
from backend.classify.factory import build_classifier
from backend.config import (
    SETTINGS_CONFIG_ENV,
    TAXONOMY_CONFIG_ENV,
    DocType,
    Family,
    Taxonomy,
    load_settings,
    load_taxonomy,
)
from backend.errors import SettingsConfigError
from backend.models import (
    ExtractedPage,
    LayoutFeatures,
    PageHandle,
    PageRecord,
    ReviewStatus,
    RoutingReason,
)
from backend.orchestrator import PAGE_RECORDS_CSV, PAGE_RECORDS_JSONL, write_record_outputs
from backend.route import route
from backend.settings_schema import SettingsSchema

REPO_ROOT = Path(__file__).resolve().parent.parent


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _write(tmp_path: Path, body: str, name: str = "settings.yaml") -> Path:
    p = tmp_path / name
    p.write_text(textwrap.dedent(body), encoding="utf-8")
    return p


def _record(**overrides) -> PageRecord:
    base = dict(
        source_file_id="blob_1",
        source_file_name="scan.pdf",
        source_page_number=1,
        document_instance_id="blob_1__doc_01",
        page_of_document="1/1",
        document_family="Member Identity & Profile",
        document_type="Change of Address",
        classification_confidence=0.9,
        review_status=ReviewStatus.AUTO_APPROVED,
        classified_at=datetime(2026, 7, 15, 10, 32),
        classifier_version="baseline-0.1",
    )
    return PageRecord(**{**base, **overrides})


def _load_gen_module():
    """Import scripts/gen_config_reference.py (not an installed package)."""
    path = REPO_ROOT / "scripts" / "gen_config_reference.py"
    spec = importlib.util.spec_from_file_location("gen_config_reference", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _leaf_fields(model: type[BaseModel], prefix: str = ""):
    for name, field in model.model_fields.items():
        ann = field.annotation
        if isinstance(ann, type) and issubclass(ann, BaseModel):
            yield from _leaf_fields(ann, f"{prefix}{name}.")
        else:
            yield f"{prefix}{name}", field


# --------------------------------------------------------------------------- #
# TC-G4-01 — taxonomy change via config, no code change
# --------------------------------------------------------------------------- #
def test_taxonomy_new_type_via_config(tmp_path, monkeypatch):
    tax_yaml = """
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
    path = _write(tmp_path, tax_yaml, name="taxonomy.yaml")
    monkeypatch.setenv(TAXONOMY_CONFIG_ENV, str(path))

    tax = load_taxonomy()
    types = [t.name for f in tax.families for t in f.types]
    assert "Rocket Manifest" in types  # new type available purely from config

    # ...and it classifies, with zero code change.
    clf = BaselineClassifier(tax)
    page = ExtractedPage(
        handle=PageHandle("b", "b.pdf", 1),
        page_text="this is a rocket manifest, code RKT 900",
        layout=LayoutFeatures(),
        ocr_quality_score=1.0,
    )
    assert clf.classify(page).document_type == "Rocket Manifest"


# --------------------------------------------------------------------------- #
# TC-G4-02 — routing threshold change via config re-routes the same page
# --------------------------------------------------------------------------- #
def test_threshold_change_reroutes_same_page(tmp_path):
    lenient = load_settings(_write(tmp_path, "routing:\n  confidence_threshold: 0.7\n", "a.yaml"))
    strict = load_settings(_write(tmp_path, "routing:\n  confidence_threshold: 0.95\n", "b.yaml"))

    r1 = _record(classification_confidence=0.9)
    r2 = _record(classification_confidence=0.9)
    route(r1, lenient)
    route(r2, strict)

    assert r1.review_status is ReviewStatus.AUTO_APPROVED     # 0.9 >= 0.7
    assert r2.review_status is ReviewStatus.NEEDS_REVIEW      # 0.9 < 0.95
    assert r2.routing_reason is RoutingReason.LOW_CONFIDENCE


# --------------------------------------------------------------------------- #
# TC-G4-03 — invalid config reports ALL errors, not just the first
# --------------------------------------------------------------------------- #
def test_all_invalid_values_reported_not_just_first(tmp_path):
    cfg = _write(
        tmp_path,
        """
        routing:
          confidence_threshold: 1.5
        classify:
          min_confidence: 2.0
        """,
    )
    with pytest.raises(SettingsConfigError) as exc:
        load_settings(cfg)

    # BOTH invalid fields are reported (not fail-fast on the first).
    assert len(exc.value.errors) >= 2
    message = str(exc.value)
    assert "confidence_threshold" in message
    assert "min_confidence" in message


def test_multiple_errors_across_sections_and_shapes(tmp_path):
    cfg = _write(
        tmp_path,
        """
        routing:
          confidence_threshold: 3
          per_type_thresholds:
            - not
            - a mapping
        segment:
          blank_text_threshold: -5
        """,
    )
    with pytest.raises(SettingsConfigError) as exc:
        load_settings(cfg)
    joined = " ".join(exc.value.errors)
    assert "confidence_threshold" in joined
    assert "per_type_thresholds" in joined and "must be a mapping" in joined
    assert "blank_text_threshold" in joined


# --------------------------------------------------------------------------- #
# TC-G4-04 — output.formats drives which record files are produced
# --------------------------------------------------------------------------- #
def test_output_formats_drive_files(tmp_path):
    record = _record()

    csv_only = load_settings(_write(tmp_path, "output:\n  formats: [csv]\n", "csv.yaml"))
    out1 = tmp_path / "run_csv"
    write_record_outputs([record], out1, csv_only.output.formats)
    assert (out1 / PAGE_RECORDS_CSV).exists()
    assert not (out1 / PAGE_RECORDS_JSONL).exists()

    both = load_settings(_write(tmp_path, "output:\n  formats: [csv, jsonl]\n", "both.yaml"))
    out2 = tmp_path / "run_both"
    write_record_outputs([record], out2, both.output.formats)
    assert (out2 / PAGE_RECORDS_CSV).exists()
    assert (out2 / PAGE_RECORDS_JSONL).exists()


# --------------------------------------------------------------------------- #
# TC-G4-05 — the config reference documents every field
# --------------------------------------------------------------------------- #
def test_every_settings_field_has_description_and_default():
    for name, field in _leaf_fields(SettingsSchema):
        assert field.description, f"{name} is missing a description"
        assert field.is_required() is False, f"{name} has no default"


def test_config_reference_doc_exists_and_is_current():
    gen = _load_gen_module()
    assert gen.DOC_PATH.exists(), "docs/CONFIG_REFERENCE.md not generated"
    on_disk = gen.DOC_PATH.read_text(encoding="utf-8")
    assert on_disk == gen.build_reference(), (
        "CONFIG_REFERENCE.md is stale — run scripts/gen_config_reference.py"
    )


def test_config_reference_has_type_default_description_columns():
    gen = _load_gen_module()
    content = gen.build_reference()
    assert "| Field | Type | Default | Description |" in content
    # Every documented field carries its three columns; spot-check representatives.
    for field_name in ("confidence_threshold", "min_confidence", "ocr_render_scale", "formats"):
        assert f"`{field_name}`" in content


# --------------------------------------------------------------------------- #
# Audit moves — previously-hardcoded behavior is now config-driven
# --------------------------------------------------------------------------- #
def _one_type_taxonomy() -> Taxonomy:
    return Taxonomy(
        classifier_version="v",
        families=[Family(name="F", types=[DocType(name="T", keywords=["alpha"], form_codes=[])])],
        exception_classes=["unknown"],
    )


def test_classifier_weights_are_config_driven():
    tax = _one_type_taxonomy()
    page = ExtractedPage(
        handle=PageHandle("b", "b.pdf", 1),
        page_text="alpha",  # matches the single keyword; no form code / layout
        layout=LayoutFeatures(),
        ocr_quality_score=1.0,
    )
    # Default weights: keyword signal 1.0 * 0.6 -> confidence 0.6.
    assert BaselineClassifier(tax).classify(page).classification_confidence == 0.6
    # Re-weight keyword to 1.0 via the factory (as the orchestrator does from config).
    reweighted = build_classifier(tax, weights=(1.0, 0.0, 0.0))
    assert reweighted.classify(page).classification_confidence == 1.0


def test_classify_weights_load_from_yaml(tmp_path):
    s = load_settings(
        _write(
            tmp_path,
            """
            classify:
              weights:
                keyword: 0.5
                form_code: 0.4
                layout: 0.1
              max_alternatives: 5
            """,
        )
    )
    assert (s.classify.keyword_weight, s.classify.form_code_weight, s.classify.layout_weight) == (
        0.5,
        0.4,
        0.1,
    )
    assert s.classify.max_alternatives == 5


def test_segment_continuity_and_separator_load_from_yaml(tmp_path):
    s = load_settings(
        _write(
            tmp_path,
            """
            segment:
              separator_max_words: 10
              continuity_weights:
                page_number: 0.9
                repeated_header: 0.6
                shared_form_code: 0.5
            """,
        )
    )
    assert s.segment.separator_max_words == 10
    assert s.segment.continuity_weights.page_number == 0.9
    assert s.segment.continuity_weights.repeated_header == 0.6
    assert s.segment.continuity_weights.shared_form_code == 0.5


def test_ocr_render_scale_loads_from_yaml(tmp_path):
    s = load_settings(_write(tmp_path, "extract:\n  ocr_render_scale: 3.5\n"))
    assert s.extract.ocr_render_scale == 3.5


# --------------------------------------------------------------------------- #
# AC3 — configuration is validated at startup (both files)
# --------------------------------------------------------------------------- #
def test_app_startup_loads_and_validates_settings(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from backend.api.app import create_app

    # Point both config files at valid temp copies via env (no repo edits).
    settings = _write(tmp_path, "routing:\n  confidence_threshold: 0.8\n")
    monkeypatch.setenv(SETTINGS_CONFIG_ENV, str(settings))

    app = create_app()
    with TestClient(app):  # runs the lifespan -> loads + validates config
        assert app.state.settings.routing.confidence_threshold == 0.8


def test_app_startup_fails_fast_on_invalid_settings(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from backend.api.app import create_app

    bad = _write(tmp_path, "routing:\n  confidence_threshold: 1.5\n")
    monkeypatch.setenv(SETTINGS_CONFIG_ENV, str(bad))

    with pytest.raises(SettingsConfigError):
        with TestClient(create_app()):
            pass
