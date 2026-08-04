"""D-2 — Member PII extraction: off by default & policy-controlled.

Covers the D-2 acceptance criteria:
  * member_identifier / member_name default to null and are NOT extracted unless
    the ENABLE_PII_EXTRACTION flag (pii.enabled) plus the per-field flag are set;
  * enabling extraction requires a deliberate config change;
  * when enabled, a regex extractor populates the fields from page text;
  * exports redact PII when the feature is disabled OR the requesting role does
    not match the configured access role;
  * when PII IS exported (enabled + authorized role), every disclosure writes a
    PII_EXPORT entry to the audit log;
  * edge cases: empty text, no-PII text, multiple PII types, missing config.
"""
from __future__ import annotations

import json
from datetime import datetime

import pytest

from backend.config import PIIConfig, _load_pii, load_settings
from backend.audit import AuditLog
from backend.export import PII_FIELDS, JSONLExporter, PIIExportPolicy
from backend.models import (
    ExtractedPage,
    LayoutFeatures,
    PageHandle,
    PageRecord,
    ReviewStatus,
)
from backend.pii import PIIExtractor, PIIResult


# --------------------------------------------------------------------------- #
# Builders
# --------------------------------------------------------------------------- #
def _page(text: str) -> ExtractedPage:
    return ExtractedPage(
        handle=PageHandle("blob", "scan.pdf", 1),
        page_text=text,
        layout=LayoutFeatures(),
    )


def _pii_config(enabled=True, ident=True, name=True, **kw) -> PIIConfig:
    return _load_pii(
        {
            "pii": {
                "enabled": enabled,
                "extract_member_identifier": ident,
                "extract_member_name": name,
                **kw,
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
        document_family="Member Identity & Profile",
        document_type="Change of Address",
        classification_confidence=0.9,
        review_status=ReviewStatus.AUTO_APPROVED,
        classified_at=datetime(2026, 7, 15, 10, 32),
        classifier_version="baseline-0.1",
    )
    return PageRecord(**{**base, **overrides})


_PII_TEXT = "Member Name: John Smith  SSN: 123-45-6789"


# --------------------------------------------------------------------------- #
# Config — off by default; deliberate change to enable
# --------------------------------------------------------------------------- #
def test_pii_disabled_by_default_in_shipped_config():
    pii = load_settings().pii
    assert pii.enabled is False
    assert pii.extract_member_identifier is False
    assert pii.extract_member_name is False
    assert pii.any_enabled() is False


def test_enabling_requires_master_and_field_flag():
    # Master off -> nothing enabled even if a field flag is on.
    assert _pii_config(enabled=False, ident=True, name=True).any_enabled() is False
    # Master on but both field flags off -> nothing enabled.
    assert _pii_config(enabled=True, ident=False, name=False).any_enabled() is False
    # Master on + a field flag -> that field enabled.
    cfg = _pii_config(enabled=True, ident=True, name=False)
    assert cfg.identifier_enabled() is True
    assert cfg.name_enabled() is False


def test_access_role_defaults_and_loads():
    assert _pii_config().access_role == "pii_reader"
    assert _pii_config(access_role="privacy_officer").access_role == "privacy_officer"


# --------------------------------------------------------------------------- #
# Extractor — no-op when disabled
# --------------------------------------------------------------------------- #
def test_extractor_is_noop_when_disabled():
    cfg = _pii_config(enabled=False)
    result = PIIExtractor(cfg).extract(_page(_PII_TEXT))
    assert result == PIIResult(member_identifier=None, member_name=None)


def test_extractor_respects_per_field_flags():
    # Only identifier enabled -> name stays None even though it's present.
    cfg = _pii_config(enabled=True, ident=True, name=False)
    result = PIIExtractor(cfg).extract(_page(_PII_TEXT))
    assert result.member_identifier == "123-45-6789"
    assert result.member_name is None


# --------------------------------------------------------------------------- #
# Extractor — regex detection when enabled
# --------------------------------------------------------------------------- #
def test_extractor_finds_identifier_and_name_when_enabled():
    result = PIIExtractor(_pii_config()).extract(_page(_PII_TEXT))
    assert result.member_identifier == "123-45-6789"
    assert result.member_name == "John Smith"


@pytest.mark.parametrize(
    "text,expected_id",
    [
        ("SSN: 123-45-6789", "123-45-6789"),
        ("Pension ID: ABX-9931", "ABX-9931"),
        ("member number # QQ12345", "QQ12345"),
        ("Tax No.: TX-0001", "TX-0001"),
    ],
)
def test_identifier_patterns_match_multiple_forms(text, expected_id):
    cfg = _pii_config(name=False)
    assert PIIExtractor(cfg).extract(_page(text)).member_identifier == expected_id


def test_multiword_name_extracted():
    result = PIIExtractor(_pii_config(ident=False)).extract(_page("name: Mary Jane Watson"))
    assert result.member_name == "Mary Jane Watson"


# --------------------------------------------------------------------------- #
# Edge cases
# --------------------------------------------------------------------------- #
def test_empty_text_yields_no_pii():
    assert PIIExtractor(_pii_config()).extract(_page("")) == PIIResult()


def test_text_without_pii_yields_no_pii():
    result = PIIExtractor(_pii_config()).extract(_page("A routine cover letter with no member data."))
    assert result == PIIResult()


def test_missing_pii_section_uses_safe_defaults():
    # No `pii:` block at all -> disabled, default role, default patterns compiled.
    cfg = _load_pii({})
    assert cfg.enabled is False
    assert cfg.any_enabled() is False
    assert cfg.identifier_patterns and cfg.name_patterns  # defaults present


def test_invalid_pii_regex_raises(tmp_path):
    p = tmp_path / "settings.yaml"
    p.write_text(
        "pii:\n  patterns:\n    identifier: ['(unclosed']\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="invalid regex in pii.patterns.identifier"):
        load_settings(p)


# --------------------------------------------------------------------------- #
# Export redaction — disabled or unauthorized role
# --------------------------------------------------------------------------- #
def test_export_redacts_pii_by_default_policy(tmp_path):
    # No policy passed -> safe default redacts PII even if the record carries it.
    rec = _record(member_identifier="123-45-6789", member_name="John Smith")
    out = tmp_path / "out.jsonl"
    JSONLExporter().export([rec], out)
    row = json.loads(out.read_text(encoding="utf-8").strip())
    for f in PII_FIELDS:
        assert row[f] is None


def test_export_redacts_when_feature_disabled(tmp_path):
    rec = _record(member_identifier="123-45-6789", member_name="John Smith")
    policy = PIIExportPolicy(
        config=_pii_config(enabled=False), requesting_role="pii_reader"
    )
    out = tmp_path / "out.jsonl"
    JSONLExporter().export([rec], out, policy)
    row = json.loads(out.read_text(encoding="utf-8").strip())
    assert row["member_identifier"] is None and row["member_name"] is None


def test_export_redacts_when_role_mismatch(tmp_path):
    rec = _record(member_identifier="123-45-6789", member_name="John Smith")
    policy = PIIExportPolicy(
        config=_pii_config(enabled=True), requesting_role="intern"  # not pii_reader
    )
    out = tmp_path / "out.jsonl"
    JSONLExporter().export([rec], out, policy)
    row = json.loads(out.read_text(encoding="utf-8").strip())
    assert row["member_identifier"] is None and row["member_name"] is None


# --------------------------------------------------------------------------- #
# Export inclusion + audit — enabled and authorized
# --------------------------------------------------------------------------- #
def test_export_includes_pii_when_enabled_and_authorized(tmp_path):
    rec = _record(member_identifier="123-45-6789", member_name="John Smith")
    policy = PIIExportPolicy(
        config=_pii_config(enabled=True),
        requesting_role="pii_reader",
        audit_log=AuditLog(tmp_path / "audit.log"),
    )
    out = tmp_path / "out.jsonl"
    JSONLExporter().export([rec], out, policy)
    row = json.loads(out.read_text(encoding="utf-8").strip())
    assert row["member_identifier"] == "123-45-6789"
    assert row["member_name"] == "John Smith"


def test_pii_export_writes_audit_entry(tmp_path):
    rec = _record(member_identifier="123-45-6789", member_name="John Smith")
    audit_path = tmp_path / "audit.log"
    policy = PIIExportPolicy(
        config=_pii_config(enabled=True),
        requesting_role="pii_reader",
        audit_log=AuditLog(audit_path),
        actor="analyst_1",
    )
    JSONLExporter().export([rec], tmp_path / "out.jsonl", policy)

    lines = audit_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    event = json.loads(lines[0])
    assert event["action"] == "pii_export"
    assert event["actor"] == "analyst_1"
    assert event["source_file_id"] == "blob"
    assert "member_identifier" in event["to_value"]
    assert "member_name" in event["to_value"]


def test_no_audit_entry_for_record_without_pii_values(tmp_path):
    # Enabled + authorized, but this record carries no PII -> no audit event.
    rec = _record()  # member_* are None
    audit_path = tmp_path / "audit.log"
    policy = PIIExportPolicy(
        config=_pii_config(enabled=True),
        requesting_role="pii_reader",
        audit_log=AuditLog(audit_path),
    )
    JSONLExporter().export([rec], tmp_path / "out.jsonl", policy)
    assert not audit_path.exists()  # nothing disclosed -> nothing logged


def test_no_audit_entry_when_redacted(tmp_path):
    # Role mismatch -> PII redacted -> no PII_EXPORT event even though record had PII.
    rec = _record(member_identifier="123-45-6789")
    audit_path = tmp_path / "audit.log"
    policy = PIIExportPolicy(
        config=_pii_config(enabled=True),
        requesting_role="intern",
        audit_log=AuditLog(audit_path),
    )
    JSONLExporter().export([rec], tmp_path / "out.jsonl", policy)
    assert not audit_path.exists()


def test_audit_one_entry_per_record_with_pii(tmp_path):
    records = [
        _record(source_page_number=1, member_identifier="111-11-1111"),
        _record(source_page_number=2),  # no PII
        _record(source_page_number=3, member_name="Jane Doe"),
    ]
    audit_path = tmp_path / "audit.log"
    policy = PIIExportPolicy(
        config=_pii_config(enabled=True),
        requesting_role="pii_reader",
        audit_log=AuditLog(audit_path),
    )
    JSONLExporter().export(records, tmp_path / "out.jsonl", policy)
    lines = audit_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2  # pages 1 and 3 only
    pages = sorted(json.loads(line)["source_page_number"] for line in lines)
    assert pages == [1, 3]


# --------------------------------------------------------------------------- #
# Regression — CSV export still spec-04 complete with PII columns present
# --------------------------------------------------------------------------- #
def test_redacted_csv_keeps_pii_columns_empty(tmp_path):
    import csv

    from backend.export import SPEC_04_FIELDNAMES, CSVExporter

    rec = _record(member_identifier="123-45-6789", member_name="John Smith")
    out = tmp_path / "out.csv"
    CSVExporter().export([rec], out)  # default policy -> redacted
    with out.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        assert list(reader.fieldnames) == SPEC_04_FIELDNAMES  # columns intact
        row = next(reader)
    assert row["member_identifier"] == "" and row["member_name"] == ""
