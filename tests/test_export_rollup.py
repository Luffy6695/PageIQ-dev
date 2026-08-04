"""F-2 — Per-document-instance rollup aggregator & export.

Covers the F-2 acceptance criteria:
  * group PageRecords by document_instance_id;
  * per instance: page_range (over source_page_numbers), page_count,
    min_confidence, overall_review_status (needs_review if ANY page needs review);
  * rollup written as CSV and JSONL against a documented schema;
  * rollup row count == distinct instance count;
  * edge cases: single-page, multi-page, multiple instances, empty, incomplete.
"""
from __future__ import annotations

import csv
import json
from datetime import datetime

import pytest

from backend.errors import RecordValidationError
from backend.export import (
    ROLLUP_FIELDNAMES,
    export_rollup,
    rollup_instances,
    write_rollup_csv,
    write_rollup_jsonl,
)
from backend.models import PageRecord, ReviewStatus


# --------------------------------------------------------------------------- #
# Builders
# --------------------------------------------------------------------------- #
def _record(
    page: int,
    instance_id: str,
    *,
    document_type: str = "Change of Address",
    document_family: str = "Member Identity & Profile",
    confidence: float = 0.9,
    status: ReviewStatus = ReviewStatus.AUTO_APPROVED,
) -> PageRecord:
    return PageRecord(
        source_file_id="blobA",
        source_file_name="a.pdf",
        source_page_number=page,
        document_instance_id=instance_id,
        page_of_document="x",
        document_family=document_family,
        document_type=document_type,
        classification_confidence=confidence,
        review_status=status,
        classified_at=datetime(2026, 7, 15, 10, 32),
        classifier_version="baseline-0.1",
    )


def _by_id(rollups):
    return {r.document_instance_id: r for r in rollups}


# --------------------------------------------------------------------------- #
# Aggregation — page_range / count / min_confidence / status
# --------------------------------------------------------------------------- #
def test_single_page_instance():
    (r,) = rollup_instances([_record(9, "inst1", confidence=0.99)])
    assert r.page_start == 9 and r.page_end == 9
    assert r.page_count == 1
    assert r.lowest_page_confidence == 0.99
    assert r.review_status is ReviewStatus.AUTO_APPROVED


def test_multi_page_instance_values():
    records = [
        _record(5, "inst1", confidence=0.9),
        _record(6, "inst1", confidence=0.7),
        _record(7, "inst1", confidence=0.95),
    ]
    (r,) = rollup_instances(records)
    assert (r.page_start, r.page_end) == (5, 7)
    assert r.page_count == 3
    assert r.lowest_page_confidence == 0.7  # min across the group


def test_page_range_uses_source_page_numbers_not_index():
    # Pages 12 and 14 (non-contiguous source numbers) -> range spans min..max.
    records = [_record(12, "inst1"), _record(14, "inst1")]
    (r,) = rollup_instances(records)
    assert (r.page_start, r.page_end) == (12, 14)
    assert r.page_count == 2


def test_overall_needs_review_if_any_page_needs_review():
    records = [
        _record(1, "inst1", status=ReviewStatus.AUTO_APPROVED),
        _record(2, "inst1", status=ReviewStatus.NEEDS_REVIEW),
        _record(3, "inst1", status=ReviewStatus.AUTO_APPROVED),
    ]
    (r,) = rollup_instances(records)
    assert r.review_status is ReviewStatus.NEEDS_REVIEW


def test_overall_auto_approved_when_no_page_needs_review():
    records = [
        _record(1, "inst1", status=ReviewStatus.AUTO_APPROVED),
        _record(2, "inst1", status=ReviewStatus.REVIEWED),
    ]
    (r,) = rollup_instances(records)
    assert r.review_status is ReviewStatus.AUTO_APPROVED  # F-2 "auto_filed"


def test_multiple_instances_grouped_separately():
    records = [
        _record(1, "inst1"),
        _record(2, "inst1"),
        _record(3, "inst2", status=ReviewStatus.NEEDS_REVIEW),
        _record(4, "inst3", confidence=0.5),
    ]
    rollups = _by_id(rollup_instances(records))
    assert set(rollups) == {"inst1", "inst2", "inst3"}
    assert rollups["inst1"].page_count == 2
    assert rollups["inst2"].review_status is ReviewStatus.NEEDS_REVIEW
    assert rollups["inst3"].lowest_page_confidence == 0.5


def test_type_and_family_taken_from_instance():
    records = [
        _record(1, "inst1", document_type="Death Certificate",
                document_family="Beneficiary & Death Benefit"),
        _record(2, "inst1", document_type="Death Certificate",
                document_family="Beneficiary & Death Benefit"),
    ]
    (r,) = rollup_instances(records)
    assert r.document_type == "Death Certificate"
    assert r.document_family == "Beneficiary & Death Benefit"


def test_instances_returned_in_first_seen_order():
    records = [_record(1, "b"), _record(2, "a"), _record(3, "b"), _record(4, "c")]
    ids = [r.document_instance_id for r in rollup_instances(records)]
    assert ids == ["b", "a", "c"]  # first-seen, stable across reruns


# --------------------------------------------------------------------------- #
# Empty & invalid input
# --------------------------------------------------------------------------- #
def test_empty_input_produces_no_rollups():
    assert rollup_instances([]) == []


def test_missing_instance_id_raises():
    bad = PageRecord.model_construct(
        **{
            **_record(1, "inst1").model_dump(),
            "document_instance_id": "",  # incomplete: no grouping key
        }
    )
    with pytest.raises(RecordValidationError, match="no document_instance_id"):
        rollup_instances([bad])


# --------------------------------------------------------------------------- #
# CSV export
# --------------------------------------------------------------------------- #
def test_rollup_csv_headers_and_rows(tmp_path):
    records = [
        _record(5, "inst1", confidence=0.7, status=ReviewStatus.NEEDS_REVIEW),
        _record(6, "inst1"),
        _record(9, "inst2"),
    ]
    out = tmp_path / "rollup.csv"
    write_rollup_csv(rollup_instances(records), out)
    with out.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        assert list(reader.fieldnames) == list(ROLLUP_FIELDNAMES)
        rows = list(reader)
    assert len(rows) == 2  # two distinct instances
    inst1 = next(r for r in rows if r["document_instance_id"] == "inst1")
    assert inst1["page_range"] == "5-6"
    assert inst1["page_count"] == "2"
    assert inst1["min_confidence"] == "0.7"
    assert inst1["overall_review_status"] == "needs_review"
    inst2 = next(r for r in rows if r["document_instance_id"] == "inst2")
    assert inst2["page_range"] == "9"  # single page


# --------------------------------------------------------------------------- #
# JSONL export
# --------------------------------------------------------------------------- #
def test_rollup_jsonl_rows(tmp_path):
    records = [_record(5, "inst1"), _record(6, "inst1"), _record(9, "inst2")]
    out = tmp_path / "rollup.jsonl"
    write_rollup_jsonl(rollup_instances(records), out)
    lines = out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    objs = [json.loads(line) for line in lines]
    assert set(objs[0].keys()) == set(ROLLUP_FIELDNAMES)
    inst1 = next(o for o in objs if o["document_instance_id"] == "inst1")
    assert inst1["page_range"] == "5-6"
    assert inst1["page_count"] == 2  # int in JSONL (not stringified)


def test_empty_rollup_csv_is_header_only(tmp_path):
    out = tmp_path / "rollup.csv"
    write_rollup_csv([], out)
    lines = out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert lines[0].split(",") == list(ROLLUP_FIELDNAMES)


def test_empty_rollup_jsonl_is_empty_file(tmp_path):
    out = tmp_path / "rollup.jsonl"
    write_rollup_jsonl([], out)
    assert out.read_text(encoding="utf-8") == ""


# --------------------------------------------------------------------------- #
# export_rollup entry point + integration (row count == instance count)
# --------------------------------------------------------------------------- #
def test_export_rollup_writes_both_formats(tmp_path):
    records = [_record(1, "inst1"), _record(2, "inst2")]
    written = export_rollup(records, tmp_path)
    assert (tmp_path / "rollup.csv").exists()
    assert (tmp_path / "rollup.jsonl").exists()
    assert set(written) == {"rollup_csv", "rollup_jsonl"}


def test_export_rollup_honors_format_selection(tmp_path):
    records = [_record(1, "inst1")]
    written = export_rollup(records, tmp_path, formats=["jsonl"])
    assert set(written) == {"rollup_jsonl"}
    assert not (tmp_path / "rollup.csv").exists()


def test_rollup_row_count_equals_distinct_instance_count(tmp_path):
    # 6 pages across 3 distinct instances -> exactly 3 rollup rows.
    records = [
        _record(1, "A"), _record(2, "A"), _record(3, "A"),
        _record(4, "B"), _record(5, "B"),
        _record(6, "C"),
    ]
    export_rollup(records, tmp_path)
    csv_rows = list(csv.DictReader((tmp_path / "rollup.csv").open(encoding="utf-8", newline="")))
    jsonl_rows = (tmp_path / "rollup.jsonl").read_text(encoding="utf-8").splitlines()
    distinct = {r.document_instance_id for r in rollup_instances(records)}
    assert len(csv_rows) == len(jsonl_rows) == len(distinct) == 3


# --------------------------------------------------------------------------- #
# Regression — rollup export is idempotent (F-3-style)
# --------------------------------------------------------------------------- #
def test_rollup_export_is_idempotent(tmp_path):
    records = [_record(1, "inst1"), _record(2, "inst1")]
    export_rollup(records, tmp_path)
    first = (tmp_path / "rollup.jsonl").read_text(encoding="utf-8")
    export_rollup(records, tmp_path)
    assert (tmp_path / "rollup.jsonl").read_text(encoding="utf-8") == first
