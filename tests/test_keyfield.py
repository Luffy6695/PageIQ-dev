"""L-3 — Optional key-field extraction for selected document types.

Covers the L-3 acceptance criteria + test cases (TC-L3-01 … TC-L3-08):
  * extraction is per-type and fail-closed (unlisted / disabled types get nothing);
  * extracted fields are limited to the configured, approved field list — not a
    general extraction system (an unknown field name fails startup validation);
  * D-2's PII rules govern PII-adjacent fields (member name / identifier) via the
    reused gate — off by default, no second PII pathway;
  * every extracted field carries its OWN confidence, independent of the page's
    classification confidence, and a not-found field is omitted (never fabricated);
  * extracted fields flow into the F-1 export (CSV + JSONL) and are redacted from
    the export block when the D-2 role gate denies PII.
"""
from __future__ import annotations

import csv
import json
from datetime import date, datetime

import pytest

from backend.config import (
    ExtractionConfig,
    ExtractionTypeConfig,
    PIIConfig,
    _load_pii,
    load_settings,
)
from backend.errors import SettingsConfigError
from backend.export import (
    PII_FIELDS,
    SPEC_04_FIELDNAMES,
    CSVExporter,
    JSONLExporter,
    PIIExportPolicy,
)
from backend.keyfield import KeyFieldExtractor, known_field_names
from backend.models import (
    ExtractedPage,
    LayoutFeatures,
    PageHandle,
    PageRecord,
    ReviewStatus,
)


# --------------------------------------------------------------------------- #
# Builders
# --------------------------------------------------------------------------- #
def _page(text: str = "", *, document_date=None, form_codes=()) -> ExtractedPage:
    return ExtractedPage(
        handle=PageHandle("blob", "scan.pdf", 1),
        page_text=text,
        layout=LayoutFeatures(
            document_date=document_date, form_code_candidates=list(form_codes)
        ),
    )


def _extraction(**types) -> ExtractionConfig:
    """Build an ExtractionConfig from ``TypeName=(enabled, [fields])`` kwargs."""
    per_type = {
        name.replace("_", " ").casefold(): ExtractionTypeConfig(
            enabled=enabled, fields=tuple(fields)
        )
        for name, (enabled, fields) in types.items()
    }
    return ExtractionConfig(per_type=per_type)


def _one(fields: list[str], *, enabled: bool = True) -> ExtractionConfig:
    """Extraction config with a single enabled type 'Type A'."""
    return ExtractionConfig(
        per_type={"type a": ExtractionTypeConfig(enabled=enabled, fields=tuple(fields))}
    )


def _pii(enabled=False, ident=False, name=False) -> PIIConfig:
    return _load_pii(
        {
            "pii": {
                "enabled": enabled,
                "extract_member_identifier": ident,
                "extract_member_name": name,
            }
        }
    )


def _record(**overrides) -> PageRecord:
    base = dict(
        source_file_id="blob",
        source_file_name="scan.pdf",
        source_page_number=1,
        document_instance_id="blob__doc_01",
        page_of_document="1/1",
        document_family="Beneficiary & Death Benefit",
        document_type="Life Insurance Beneficiary Form",
        classification_confidence=0.42,
        review_status=ReviewStatus.AUTO_APPROVED,
        classified_at=datetime(2026, 7, 15, 10, 32),
        classifier_version="baseline-0.1",
    )
    return PageRecord(**{**base, **overrides})


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #
def test_known_field_names_cover_shipped_extractors():
    known = known_field_names()
    assert {"document_date", "form_code", "member_name", "member_identifier"} <= known


# --------------------------------------------------------------------------- #
# TC-L3-01 — extraction runs only when the type is enabled
# --------------------------------------------------------------------------- #
def test_extraction_runs_only_for_enabled_type():
    extraction = _extraction(
        Type_A=(True, ["document_date", "form_code"]),
        Type_B=(False, ["document_date"]),
    )
    ke = KeyFieldExtractor(extraction, _pii())
    page = _page(document_date=date(2024, 3, 4), form_codes=["FPF 185"])

    got_a = ke.extract(page, "Type A")
    assert set(got_a) == {"document_date", "form_code"}

    got_b = ke.extract(page, "Type B")  # listed but disabled
    assert got_b == {}


# --------------------------------------------------------------------------- #
# TC-L3-02 — unknown field name fails startup validation
# --------------------------------------------------------------------------- #
def test_unknown_field_name_fails_startup(tmp_path):
    p = tmp_path / "settings.yaml"
    p.write_text(
        'extraction:\n'
        '  "Type A":\n'
        '    enabled: true\n'
        '    fields: [document_date, made_up_field]\n',
        encoding="utf-8",
    )
    with pytest.raises(SettingsConfigError, match="made_up_field"):
        load_settings(p)


def test_known_field_names_load_cleanly(tmp_path):
    p = tmp_path / "settings.yaml"
    p.write_text(
        'extraction:\n'
        '  "Life Insurance Beneficiary Form":\n'
        '    enabled: true\n'
        '    fields: [document_date, form_code]\n',
        encoding="utf-8",
    )
    settings = load_settings(p)
    assert settings.extraction.fields_for("Life Insurance Beneficiary Form") == (
        "document_date",
        "form_code",
    )
    # Case-insensitive match on the document type name.
    assert settings.extraction.fields_for("life insurance beneficiary form")


def test_config_typo_in_type_block_rejected(tmp_path):
    # `field:` instead of `fields:` — extra="forbid" makes it a loud startup error.
    p = tmp_path / "settings.yaml"
    p.write_text(
        'extraction:\n  "Type A":\n    enabled: true\n    field: [document_date]\n',
        encoding="utf-8",
    )
    with pytest.raises(SettingsConfigError):
        load_settings(p)


# --------------------------------------------------------------------------- #
# TC-L3-03 — every field carries its own, independent confidence
# --------------------------------------------------------------------------- #
def test_field_level_confidence_present_and_independent():
    ke = KeyFieldExtractor(_one(["document_date", "form_code"]), _pii())
    page = _page(document_date=date(2024, 3, 4), form_codes=["FPF 185"])
    got = ke.extract(page, "Type A")

    assert got["document_date"].value == "2024-03-04"
    assert got["form_code"].value == "FPF 185"
    # Each field has its own score, and they are not forced equal (independent).
    assert 0.0 < got["document_date"].confidence <= 1.0
    assert 0.0 < got["form_code"].confidence <= 1.0
    assert got["document_date"].confidence != got["form_code"].confidence


def test_form_code_confidence_lower_when_ambiguous():
    ke = KeyFieldExtractor(_one(["form_code"]), _pii())
    single = ke.extract(_page(form_codes=["FPF 185"]), "Type A")["form_code"]
    ambiguous = ke.extract(_page(form_codes=["FPF 185", "W-4P"]), "Type A")["form_code"]
    assert ambiguous.confidence < single.confidence


def test_confidence_independent_of_classification_confidence():
    # A page classified at low confidence still extracts fields at their own scores.
    ke = KeyFieldExtractor(_one(["document_date"]), _pii())
    got = ke.extract(_page(document_date=date(2024, 3, 4)), "Type A")
    assert got["document_date"].confidence == 0.9  # not tied to any page score


# --------------------------------------------------------------------------- #
# TC-L3-04 — a not-found field is omitted, never fabricated
# --------------------------------------------------------------------------- #
def test_missing_field_is_omitted_never_fabricated():
    ke = KeyFieldExtractor(_one(["document_date", "form_code"]), _pii())
    got = ke.extract(_page(), "Type A")  # no date, no form code on the page
    assert got == {}


def test_partial_extraction_keeps_only_found_fields():
    ke = KeyFieldExtractor(_one(["document_date", "form_code"]), _pii())
    got = ke.extract(_page(document_date=date(2024, 3, 4)), "Type A")  # no form code
    assert set(got) == {"document_date"}


# --------------------------------------------------------------------------- #
# TC-L3-05 / TC-L3-06 — the D-2 PII gate overrides the extraction config
# --------------------------------------------------------------------------- #
def test_pii_field_withheld_when_policy_off():
    # member_name is configured, but the D-2 policy is OFF -> withheld from output,
    # even though it is present on the page. Non-PII fields still extract.
    ke = KeyFieldExtractor(_one(["member_name", "document_date"]), _pii(enabled=False))
    page = _page("Member Name: John Smith", document_date=date(2024, 3, 4))
    got = ke.extract(page, "Type A")
    assert "member_name" not in got
    assert "document_date" in got


def test_pii_field_withheld_when_master_off_even_if_field_flag_on():
    # Master switch off dominates the per-field flag (reuses PIIConfig.name_enabled).
    ke = KeyFieldExtractor(_one(["member_name"]), _pii(enabled=False, name=True))
    got = ke.extract(_page("Member Name: John Smith"), "Type A")
    assert got == {}


def test_pii_field_extracted_when_policy_on():
    ke = KeyFieldExtractor(_one(["member_name", "member_identifier"]), _pii(
        enabled=True, name=True, ident=True
    ))
    page = _page("Member Name: John Smith  SSN: 123-45-6789")
    got = ke.extract(page, "Type A")
    assert got["member_name"].value == "John Smith"
    assert got["member_identifier"].value == "123-45-6789"
    assert 0.0 < got["member_name"].confidence <= 1.0


def test_pii_per_field_flag_respected():
    # identifier enabled, name disabled -> only identifier is extracted.
    ke = KeyFieldExtractor(_one(["member_name", "member_identifier"]), _pii(
        enabled=True, name=False, ident=True
    ))
    got = ke.extract(_page("Member Name: John Smith  SSN: 123-45-6789"), "Type A")
    assert "member_name" not in got
    assert got["member_identifier"].value == "123-45-6789"


# --------------------------------------------------------------------------- #
# TC-L3-08 — a type not listed in config yields nothing (no error)
# --------------------------------------------------------------------------- #
def test_unlisted_type_yields_nothing():
    ke = KeyFieldExtractor(_one(["document_date"]), _pii())
    got = ke.extract(_page(document_date=date(2024, 3, 4)), "Totally Different Type")
    assert got == {}


def test_empty_config_is_global_noop():
    ke = KeyFieldExtractor(ExtractionConfig(), _pii())
    assert ke.extract(_page(document_date=date(2024, 3, 4)), "Any Type") == {}


# --------------------------------------------------------------------------- #
# TC-L3-07 — extracted fields flow into the F-1 export (CSV + JSONL)
# --------------------------------------------------------------------------- #
_EXTRACTED = {
    "document_date": {"value": "2024-03-04", "confidence": 0.9},
    "form_code": {"value": "FPF 185", "confidence": 0.95},
}


def test_export_jsonl_carries_extracted_fields(tmp_path):
    rec = _record(extracted_fields=_EXTRACTED)
    out = tmp_path / "out.jsonl"
    JSONLExporter().export([rec], out)  # export() also re-validates the written file
    row = json.loads(out.read_text(encoding="utf-8").strip())
    assert row["extracted_fields"] == _EXTRACTED


def test_export_csv_carries_extracted_fields(tmp_path):
    rec = _record(extracted_fields=_EXTRACTED)
    out = tmp_path / "out.csv"
    CSVExporter().export([rec], out)
    with out.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        assert list(reader.fieldnames) == SPEC_04_FIELDNAMES  # column present, in order
        row = next(reader)
    assert json.loads(row["extracted_fields"]) == _EXTRACTED


def test_export_absent_extracted_fields_is_empty_mapping(tmp_path):
    # A record with no extracted fields round-trips as an empty block (no error).
    out = tmp_path / "out.jsonl"
    JSONLExporter().export([_record()], out)
    row = json.loads(out.read_text(encoding="utf-8").strip())
    assert row["extracted_fields"] == {}


# --------------------------------------------------------------------------- #
# Privacy — the D-2 role gate also governs PII-adjacent extracted_fields
# --------------------------------------------------------------------------- #
_PII_EXTRACTED = {
    "member_name": {"value": "John Smith", "confidence": 0.9},
    "document_date": {"value": "2024-03-04", "confidence": 0.9},
}


def test_export_redacts_pii_extracted_fields_on_role_mismatch(tmp_path):
    rec = _record(member_name="John Smith", extracted_fields=_PII_EXTRACTED)
    policy = PIIExportPolicy(config=_pii(enabled=True, name=True), requesting_role="intern")
    out = tmp_path / "out.jsonl"
    JSONLExporter().export([rec], out, policy)
    row = json.loads(out.read_text(encoding="utf-8").strip())
    # Top-level PII column redacted AND the PII-adjacent extracted field stripped,
    # but the non-PII extracted field survives.
    for f in PII_FIELDS:
        assert row[f] is None
    assert "member_name" not in row["extracted_fields"]
    assert row["extracted_fields"]["document_date"]["value"] == "2024-03-04"


def test_export_keeps_pii_extracted_fields_when_authorized(tmp_path):
    rec = _record(member_name="John Smith", extracted_fields=_PII_EXTRACTED)
    policy = PIIExportPolicy(
        config=_pii(enabled=True, name=True), requesting_role="pii_reader"
    )
    out = tmp_path / "out.jsonl"
    JSONLExporter().export([rec], out, policy)
    row = json.loads(out.read_text(encoding="utf-8").strip())
    assert row["extracted_fields"]["member_name"]["value"] == "John Smith"
