"""C8 — Export tests (Story F-1: CSV & JSONL exporters + schema validation).

Covers the F-1 acceptance criteria:
  * CSV export: correct spec-04 headers (names + order) and one row per page;
  * JSONL export: one valid JSON object per line, schema matching spec 04;
  * post-export schema validation succeeds on valid output and fails clearly on
    corrupted output;
  * atomic writes: success replaces cleanly; a mid-write failure leaves no
    partial/corrupted file and does not clobber a pre-existing file;
  * edge cases: empty dataset, single record, many records, unicode;
  * both auto-filed and reviewed records are exported (no filtering);
  * regression: re-run is idempotent; headers stay locked to spec-04 order.
"""
from __future__ import annotations

import csv
import json
from datetime import date, datetime

import pytest

from backend.errors import RecordValidationError
from backend.export import (
    SPEC_04_FIELDNAMES,
    CSVExporter,
    Exporter,
    JSONLExporter,
    _atomic_write,
    resolve_output_dir,
    validate_exported_file,
    write_csv,
    write_jsonl,
)
from backend.models import (
    Alternative,
    PageRecord,
    ReviewStatus,
    RoutingReason,
    TriState,
)

# --------------------------------------------------------------------------- #
# Builders
# --------------------------------------------------------------------------- #
_REQUIRED = dict(
    source_file_id="blob_017",
    source_file_name="scan_017.pdf",
    source_page_number=5,
    document_instance_id="blob_017__doc_03",
    page_of_document="1/2",
    document_family="Beneficiary & Death Benefit",
    document_type="Life Insurance Beneficiary Form",
    classification_confidence=0.91,
    review_status=ReviewStatus.AUTO_APPROVED,
    classified_at=datetime(2026, 7, 15, 10, 32),
    classifier_version="baseline-0.1",
)


def _record(**overrides) -> PageRecord:
    return PageRecord(**{**_REQUIRED, **overrides})


def _enriched() -> PageRecord:
    return _record(
        alternatives=[Alternative("VSF Beneficiary Form", 0.06)],
        form_code="FPF 142",
        form_revision="Rev 5/21",
        document_date=date(2024, 2, 18),
        signature_present=TriState.YES,
        notary_present=TriState.YES,
        ocr_quality_score=0.97,
    )


# --------------------------------------------------------------------------- #
# Protocol conformance
# --------------------------------------------------------------------------- #
def test_exporters_conform_to_protocol():
    assert isinstance(CSVExporter(), Exporter)
    assert isinstance(JSONLExporter(), Exporter)
    assert CSVExporter().suffix == ".csv"
    assert JSONLExporter().suffix == ".jsonl"


# --------------------------------------------------------------------------- #
# CSV export
# --------------------------------------------------------------------------- #
def test_csv_headers_match_spec_04_names_and_order(tmp_path):
    out = tmp_path / "out.csv"
    CSVExporter().export([_enriched()], out)
    with out.open(encoding="utf-8", newline="") as fh:
        header = next(csv.reader(fh))
    assert header == SPEC_04_FIELDNAMES
    # Sanity: the header starts with the 04 §4.1 required block in order.
    assert header[:5] == [
        "source_file_id",
        "source_file_name",
        "source_page_number",
        "document_instance_id",
        "page_of_document",
    ]


def test_csv_row_count_matches_record_count(tmp_path):
    out = tmp_path / "out.csv"
    records = [_record(source_page_number=i) for i in range(1, 6)]
    CSVExporter().export(records, out)
    with out.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 5  # one row per page, header excluded
    assert [int(r["source_page_number"]) for r in rows] == [1, 2, 3, 4, 5]


def test_csv_alternatives_are_json_encoded_in_cell(tmp_path):
    out = tmp_path / "out.csv"
    CSVExporter().export([_enriched()], out)
    with out.open(encoding="utf-8", newline="") as fh:
        row = next(csv.DictReader(fh))
    alts = json.loads(row["alternatives"])
    assert alts == [{"document_type": "VSF Beneficiary Form", "confidence": 0.06}]


def test_csv_none_fields_render_as_empty_cells(tmp_path):
    out = tmp_path / "out.csv"
    CSVExporter().export([_record()], out)  # form_code, document_date, etc. None
    with out.open(encoding="utf-8", newline="") as fh:
        row = next(csv.DictReader(fh))
    assert row["form_code"] == ""
    assert row["document_date"] == ""
    assert row["member_identifier"] == ""


# --------------------------------------------------------------------------- #
# JSONL export
# --------------------------------------------------------------------------- #
def test_jsonl_one_valid_json_object_per_line(tmp_path):
    out = tmp_path / "out.jsonl"
    records = [_record(source_page_number=i) for i in range(1, 4)]
    JSONLExporter().export(records, out)
    lines = out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    parsed = [json.loads(line) for line in lines]  # each line valid JSON
    assert [p["source_page_number"] for p in parsed] == [1, 2, 3]


def test_jsonl_schema_matches_spec_04_fields(tmp_path):
    out = tmp_path / "out.jsonl"
    JSONLExporter().export([_enriched()], out)
    obj = json.loads(out.read_text(encoding="utf-8").splitlines()[0])
    assert list(obj.keys()) == SPEC_04_FIELDNAMES
    # Nested alternatives preserved as structured JSON (not stringified).
    assert obj["alternatives"] == [
        {"document_type": "VSF Beneficiary Form", "confidence": 0.06}
    ]
    # Enums serialize to their string values (mode="json").
    assert obj["review_status"] == "auto_approved"
    assert obj["signature_present"] == "yes"


# --------------------------------------------------------------------------- #
# Post-export schema validation
# --------------------------------------------------------------------------- #
def test_validation_succeeds_on_valid_csv_and_jsonl(tmp_path):
    csv_path = tmp_path / "out.csv"
    jsonl_path = tmp_path / "out.jsonl"
    records = [_enriched(), _record(source_page_number=6)]
    # export() runs validation internally and returns the path (no raise).
    assert CSVExporter().export(records, csv_path) == csv_path
    assert JSONLExporter().export(records, jsonl_path) == jsonl_path
    assert validate_exported_file(csv_path, fmt="csv") == 2
    assert validate_exported_file(jsonl_path, fmt="jsonl") == 2


def test_validation_fails_on_corrupted_jsonl(tmp_path):
    out = tmp_path / "bad.jsonl"
    # A record missing a required field (document_type) -> schema failure.
    out.write_text(
        json.dumps({"source_file_id": "x", "source_page_number": 1}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(RecordValidationError, match="failed spec-04 validation"):
        validate_exported_file(out, fmt="jsonl")


def test_validation_fails_on_malformed_json_line(tmp_path):
    out = tmp_path / "bad.jsonl"
    out.write_text("{not valid json\n", encoding="utf-8")
    with pytest.raises(RecordValidationError, match="invalid JSON on line 1"):
        validate_exported_file(out, fmt="jsonl")


def test_validation_fails_on_wrong_csv_headers(tmp_path):
    out = tmp_path / "bad.csv"
    out.write_text("wrong,headers\n1,2\n", encoding="utf-8")
    with pytest.raises(RecordValidationError, match="do not match spec-04 field order"):
        validate_exported_file(out, fmt="csv")


def test_validation_unknown_format_raises(tmp_path):
    out = tmp_path / "out.xml"
    out.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown export format"):
        validate_exported_file(out, fmt="xml")


def test_validation_sample_limits_rows(tmp_path):
    out = tmp_path / "out.jsonl"
    JSONLExporter().export([_record(source_page_number=i) for i in range(1, 11)], out)
    assert validate_exported_file(out, fmt="jsonl", sample=3) == 3


# --------------------------------------------------------------------------- #
# Atomic writes
# --------------------------------------------------------------------------- #
def test_atomic_write_creates_parent_dirs(tmp_path):
    out = tmp_path / "nested" / "deep" / "out.jsonl"
    JSONLExporter().export([_record()], out)
    assert out.exists()


def test_atomic_write_failure_leaves_no_partial_and_preserves_existing(tmp_path):
    out = tmp_path / "out.csv"
    out.write_text("PRE-EXISTING", encoding="utf-8")

    def boom(fh):
        fh.write("partial data")
        raise RuntimeError("simulated mid-write failure")

    with pytest.raises(RuntimeError, match="simulated mid-write failure"):
        _atomic_write(out, boom)

    # Pre-existing file untouched; no leftover temp file.
    assert out.read_text(encoding="utf-8") == "PRE-EXISTING"
    assert [p.name for p in tmp_path.iterdir()] == ["out.csv"]


def test_no_temp_file_remains_after_successful_export(tmp_path):
    out = tmp_path / "out.jsonl"
    JSONLExporter().export([_record()], out)
    assert [p.name for p in tmp_path.iterdir()] == ["out.jsonl"]


# --------------------------------------------------------------------------- #
# Edge cases
# --------------------------------------------------------------------------- #
def test_empty_dataset_csv_writes_header_only(tmp_path):
    out = tmp_path / "empty.csv"
    CSVExporter().export([], out)
    lines = out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1  # header only
    assert lines[0].split(",") == SPEC_04_FIELDNAMES
    assert validate_exported_file(out, fmt="csv") == 0


def test_empty_dataset_jsonl_writes_empty_file(tmp_path):
    out = tmp_path / "empty.jsonl"
    JSONLExporter().export([], out)
    assert out.read_text(encoding="utf-8") == ""
    assert validate_exported_file(out, fmt="jsonl") == 0


def test_single_record_roundtrips(tmp_path):
    out = tmp_path / "one.jsonl"
    JSONLExporter().export([_enriched()], out)
    obj = json.loads(out.read_text(encoding="utf-8").strip())
    assert PageRecord.model_validate(obj).document_type == "Life Insurance Beneficiary Form"


def test_many_records(tmp_path):
    out = tmp_path / "many.csv"
    records = [_record(source_page_number=i) for i in range(1, 251)]
    CSVExporter().export(records, out)
    with out.open(encoding="utf-8", newline="") as fh:
        assert len(list(csv.DictReader(fh))) == 250


def test_unicode_and_special_characters_roundtrip(tmp_path):
    # Names/types with accents, CJK, commas, quotes, and newlines must survive
    # both formats intact (csv quoting + json ensure_ascii=False). Uses non-PII
    # free-text fields (document_type, form_revision) so the check is independent
    # of D-2 PII redaction (member_* are redacted by default; see test_pii.py).
    tricky = _record(
        document_type='Beneficiário "special", form',
        form_revision="Röv 史密斯\nLine2",
    )
    csv_path = tmp_path / "u.csv"
    jsonl_path = tmp_path / "u.jsonl"
    CSVExporter().export([tricky], csv_path)
    JSONLExporter().export([tricky], jsonl_path)

    with csv_path.open(encoding="utf-8", newline="") as fh:
        csv_row = next(csv.DictReader(fh))
    assert csv_row["document_type"] == 'Beneficiário "special", form'
    assert csv_row["form_revision"] == "Röv 史密斯\nLine2"

    obj = json.loads(jsonl_path.read_text(encoding="utf-8").strip())
    assert obj["document_type"] == 'Beneficiário "special", form'
    assert obj["form_revision"] == "Röv 史密斯\nLine2"
    assert "史密斯" in jsonl_path.read_text(encoding="utf-8")  # real unicode, not \u


# --------------------------------------------------------------------------- #
# Both auto-filed and reviewed records are exported (no filtering)
# --------------------------------------------------------------------------- #
def test_export_includes_auto_and_reviewed_records(tmp_path):
    records = [
        _record(source_page_number=1, review_status=ReviewStatus.AUTO_APPROVED),
        _record(
            source_page_number=2,
            review_status=ReviewStatus.NEEDS_REVIEW,
            routing_reason=RoutingReason.LOW_CONFIDENCE,
        ),
        _record(
            source_page_number=3,
            review_status=ReviewStatus.REVIEWED,
            reviewer_id="analyst_1",
            review_timestamp=datetime(2026, 7, 16, 9, 0),
        ),
    ]
    out = tmp_path / "all.jsonl"
    JSONLExporter().export(records, out)
    statuses = {
        json.loads(line)["review_status"]
        for line in out.read_text(encoding="utf-8").splitlines()
    }
    assert statuses == {"auto_approved", "needs_review", "reviewed"}


# --------------------------------------------------------------------------- #
# Regression
# --------------------------------------------------------------------------- #
def test_reexport_is_idempotent(tmp_path):
    out = tmp_path / "out.jsonl"
    records = [_enriched()]
    JSONLExporter().export(records, out)
    first = out.read_text(encoding="utf-8")
    JSONLExporter().export(records, out)  # same input, re-run
    assert out.read_text(encoding="utf-8") == first


def test_write_csv_write_jsonl_delegators_still_work(tmp_path):
    # Backward-compat module-level helpers delegate to the exporters.
    csv_path = tmp_path / "d.csv"
    jsonl_path = tmp_path / "d.jsonl"
    write_csv([_record()], csv_path)
    write_jsonl([_record()], jsonl_path)
    assert validate_exported_file(csv_path, fmt="csv") == 1
    assert validate_exported_file(jsonl_path, fmt="jsonl") == 1


def test_resolve_output_dir_honors_env(monkeypatch, tmp_path):
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "envdir"))
    assert resolve_output_dir("output") == tmp_path / "envdir"
    monkeypatch.delenv("OUTPUT_DIR")
    assert resolve_output_dir("output") == __import__("pathlib").Path("output")
