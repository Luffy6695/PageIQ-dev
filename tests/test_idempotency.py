"""F-3 — Re-runnable & idempotent exports: deterministic IDs + atomic write.

Verifies the four F-3 mechanisms already built across earlier stories, as one
cohesive contract:
  1. deterministic source_file_id (SHA-256 of file bytes, C1),
  2. deterministic document_instance_id (UUID5 seeded on first-page identity, C4),
  3. fixed output filenames (no timestamped/versioned names),
  4. atomic write (tempfile + os.replace) — success leaves no temp, failure
     leaves the previous file intact.
And the top-level guarantees: same input -> byte-identical output; different
input -> different IDs; re-run overwrites (not appends).

These exercise the export + id layers directly (not the orchestrator), so they
hold regardless of pipeline wiring.
"""
from __future__ import annotations

import uuid
from datetime import datetime

import pytest

from backend.export import (
    ROLLUP_CSV,
    ROLLUP_JSONL,
    CSVExporter,
    JSONLExporter,
    _atomic_write,
    export_rollup,
    rollup_instances,
    write_rollup_csv,
)
from backend.ingest import compute_source_file_id
from backend.models import PageRecord, ReviewStatus
from backend.segment import _INSTANCE_ID_NAMESPACE, _deterministic_instance_id

_TS = datetime(2026, 7, 15, 10, 32)


# --------------------------------------------------------------------------- #
# Builders
# --------------------------------------------------------------------------- #
class _Handle:
    """Minimal stand-in for a PageHandle (id + page number) for id-derivation tests."""

    def __init__(self, source_file_id: str, source_page_number: int):
        self.source_file_id = source_file_id
        self.source_page_number = source_page_number


def _record(page: int, instance_id: str = "inst1", *, confidence: float = 0.9) -> PageRecord:
    return PageRecord(
        source_file_id="blobA",
        source_file_name="a.pdf",
        source_page_number=page,
        document_instance_id=instance_id,
        page_of_document="1/1",
        document_family="Member Identity & Profile",
        document_type="Change of Address",
        classification_confidence=confidence,
        review_status=ReviewStatus.AUTO_APPROVED,
        classified_at=_TS,
        classifier_version="baseline-0.1",
    )


# --------------------------------------------------------------------------- #
# Task 1 — deterministic source_file_id (SHA-256 of bytes)
# --------------------------------------------------------------------------- #
def test_source_file_id_is_deterministic(tmp_path):
    f = tmp_path / "blob.pdf"
    f.write_bytes(b"%PDF-1.4 sample bytes")
    assert compute_source_file_id(f) == compute_source_file_id(f)


def test_identical_bytes_same_id_different_bytes_different_id(tmp_path):
    a = tmp_path / "a.pdf"
    b = tmp_path / "b.pdf"       # same bytes, different name
    c = tmp_path / "c.pdf"       # different bytes
    a.write_bytes(b"identical")
    b.write_bytes(b"identical")
    c.write_bytes(b"different")
    assert compute_source_file_id(a) == compute_source_file_id(b)  # content-addressed
    assert compute_source_file_id(a) != compute_source_file_id(c)  # diff input -> diff id


# --------------------------------------------------------------------------- #
# Task 1 — deterministic document_instance_id (UUID5)
# --------------------------------------------------------------------------- #
def test_instance_id_is_uuid5_and_deterministic():
    h = _Handle("blobA", 1)
    first = _deterministic_instance_id(h)
    second = _deterministic_instance_id(_Handle("blobA", 1))
    assert first == second
    # It really is a UUID5 over the namespace + "<file_id>:<page>" seed.
    expected = str(uuid.uuid5(_INSTANCE_ID_NAMESPACE, "blobA:1"))
    assert first == expected


def test_different_first_page_gives_different_instance_id():
    assert _deterministic_instance_id(_Handle("blobA", 1)) != _deterministic_instance_id(
        _Handle("blobA", 2)
    )
    assert _deterministic_instance_id(_Handle("blobA", 1)) != _deterministic_instance_id(
        _Handle("blobB", 1)
    )


# --------------------------------------------------------------------------- #
# Task 2 — fixed output filenames (no timestamp/version in the name)
# --------------------------------------------------------------------------- #
def test_fixed_output_filenames(tmp_path):
    records = [_record(1)]
    csv_path = CSVExporter().export(records, tmp_path / "page_records.csv")
    jsonl_path = JSONLExporter().export(records, tmp_path / "page_records.jsonl")
    assert csv_path.name == "page_records.csv"
    assert jsonl_path.name == "page_records.jsonl"
    # rollup filenames are fixed constants, not timestamped.
    assert ROLLUP_CSV == "rollup.csv" and ROLLUP_JSONL == "rollup.jsonl"


# --------------------------------------------------------------------------- #
# Task 2 — atomic write success / failure-cleanup
# --------------------------------------------------------------------------- #
def test_atomic_write_leaves_no_temp_on_success(tmp_path):
    out = tmp_path / "page_records.jsonl"
    JSONLExporter().export([_record(1)], out)
    assert [p.name for p in tmp_path.iterdir()] == ["page_records.jsonl"]


def test_atomic_write_failure_preserves_previous_and_cleans_temp(tmp_path):
    out = tmp_path / "page_records.csv"
    out.write_text("PREVIOUS GOOD OUTPUT", encoding="utf-8")

    def boom(_fh):
        _fh.write("partial")
        raise RuntimeError("mid-write failure")

    with pytest.raises(RuntimeError, match="mid-write failure"):
        _atomic_write(out, boom)

    assert out.read_text(encoding="utf-8") == "PREVIOUS GOOD OUTPUT"  # untouched
    assert [p.name for p in tmp_path.iterdir()] == ["page_records.csv"]  # no temp


# --------------------------------------------------------------------------- #
# Top-level — same input -> byte-identical output (CSV + JSONL + rollup)
# --------------------------------------------------------------------------- #
def test_same_records_produce_byte_identical_csv(tmp_path):
    records = [_record(1), _record(2), _record(3, instance_id="inst2")]
    p1 = CSVExporter().export(records, tmp_path / "run1.csv")
    p2 = CSVExporter().export(records, tmp_path / "run2.csv")
    assert p1.read_bytes() == p2.read_bytes()


def test_same_records_produce_byte_identical_jsonl(tmp_path):
    records = [_record(1), _record(2)]
    a = JSONLExporter().export(records, tmp_path / "a.jsonl").read_bytes()
    b = JSONLExporter().export(records, tmp_path / "b.jsonl").read_bytes()
    assert a == b


def test_rollup_byte_identical_across_runs(tmp_path):
    records = [_record(1), _record(2), _record(3, instance_id="inst2")]
    p1 = write_rollup_csv(rollup_instances(records), tmp_path / "r1.csv")
    p2 = write_rollup_csv(rollup_instances(records), tmp_path / "r2.csv")
    assert p1.read_bytes() == p2.read_bytes()


# --------------------------------------------------------------------------- #
# Re-run overwrites (not appends) on the SAME path
# --------------------------------------------------------------------------- #
def test_reexport_to_same_path_overwrites_not_appends(tmp_path):
    out = tmp_path / "page_records.jsonl"
    JSONLExporter().export([_record(1), _record(2)], out)
    first = out.read_text(encoding="utf-8")
    # Re-run same input to the same path.
    JSONLExporter().export([_record(1), _record(2)], out)
    second = out.read_text(encoding="utf-8")
    assert second == first  # overwritten, not doubled
    assert second.count("\n") == 2  # exactly 2 records, no duplication


def test_changed_input_changes_output(tmp_path):
    out = tmp_path / "page_records.jsonl"
    JSONLExporter().export([_record(1)], out)
    before = out.read_text(encoding="utf-8")
    # Add a page (simulating a re-run after adding one PDF's page).
    JSONLExporter().export([_record(1), _record(2)], out)
    after = out.read_text(encoding="utf-8")
    assert after != before
    assert after.count("\n") == 2  # reflects the new record


# --------------------------------------------------------------------------- #
# Empty input
# --------------------------------------------------------------------------- #
def test_empty_input_is_idempotent(tmp_path):
    a = JSONLExporter().export([], tmp_path / "a.jsonl").read_bytes()
    b = JSONLExporter().export([], tmp_path / "b.jsonl").read_bytes()
    assert a == b == b""
    written = export_rollup([], tmp_path)
    assert (tmp_path / "rollup.jsonl").read_text(encoding="utf-8") == ""
    assert set(written) == {"rollup_csv", "rollup_jsonl"}
