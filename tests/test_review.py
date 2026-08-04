"""C7 / E-1 — Review workflow tests: queue export + corrections import.

Covers the E-1 acceptance criteria:
  * export needs_review pages as JSONL with prediction, confidence, alternatives,
    and page reference;
  * corrections CSV schema (page_id, action, corrected_type, reviewer_id) is
    validated; corrected_type is checked against the taxonomy;
  * confirm/correct set review_status='reviewed', reviewer_id, review_timestamp;
  * each applied correction appends a reviewed/corrected audit event (E-3);
  * invalid rows (unknown page_id / action / type, missing fields) are reported
    clearly; malformed CSV and empty files are handled;
  * round-trip: export -> correct -> import -> re-export.
"""
from __future__ import annotations

import csv
import json
from datetime import datetime, timezone

import pytest

from backend.audit import AuditWriter
from backend.config import Family, Taxonomy
from backend.config import DocType as _DocType
from backend.errors import CorrectionsError
from backend.models import (
    Alternative,
    PageRecord,
    ReviewStatus,
)
from backend.review import (
    CORRECTIONS_COLUMNS,
    ReviewImporter,
    export_queue,
    import_corrections,
    page_id_of,
)

_REVIEW_TS = datetime(2026, 7, 16, 9, 0, tzinfo=timezone.utc)


# --------------------------------------------------------------------------- #
# Fixtures / builders
# --------------------------------------------------------------------------- #
def _taxonomy() -> Taxonomy:
    return Taxonomy(
        classifier_version="baseline-0.1",
        families=[
            Family(name="Member Identity & Profile", types=[_DocType(name="Change of Address")]),
            Family(name="Beneficiary & Death Benefit", types=[_DocType(name="Death Certificate")]),
        ],
        exception_classes=["unknown"],
    )


def _record(
    page: int = 1,
    *,
    document_type: str = "unknown",
    status: ReviewStatus = ReviewStatus.NEEDS_REVIEW,
    alternatives: list[Alternative] | None = None,
) -> PageRecord:
    return PageRecord(
        source_file_id="blobA",
        source_file_name="a.pdf",
        source_page_number=page,
        document_instance_id="blobA__doc_01",
        page_of_document="1/1",
        document_family="Exception Classes",
        document_type=document_type,
        classification_confidence=0.2,
        review_status=status,
        classified_at=datetime(2026, 7, 15, 10, 32),
        classifier_version="baseline-0.1",
        alternatives=alternatives or [],
    )


def _write_csv(path, rows: list[dict], *, header: list[str] | None = None):
    header = header or list(CORRECTIONS_COLUMNS)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=header)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def _import(records, path, **kw):
    return import_corrections(records, path, taxonomy=_taxonomy(), **kw)


# --------------------------------------------------------------------------- #
# Task 1 — review queue export
# --------------------------------------------------------------------------- #
def test_export_queue_includes_prediction_confidence_alternatives(tmp_path):
    rec = _record(
        document_type="Change of Address",
        alternatives=[Alternative("Name Change", 0.1)],
    )
    out = tmp_path / "review_queue.jsonl"
    written = export_queue([rec], out)
    assert written == 1
    row = json.loads(out.read_text(encoding="utf-8").strip())
    # prediction, confidence, alternatives, and page reference are all present.
    assert row["document_type"] == "Change of Address"
    assert row["classification_confidence"] == 0.2
    assert row["alternatives"] == [{"document_type": "Name Change", "confidence": 0.1}]
    assert row["source_file_id"] == "blobA" and row["source_page_number"] == 1
    # V11-M-1: page_id is written so a reviewer copies it straight into
    # corrections.csv — no hand-deriving <source_file_id>#p<page>.
    assert row["page_id"] == "blobA#p1"
    assert row["page_id"] == page_id_of(rec)


def test_export_queue_every_row_has_page_id(tmp_path):
    # V11-M-1 (FR-4 / UT-1): every needs_review row carries a correct page_id and
    # all original fields remain present.
    records = [_record(1), _record(2), _record(11)]  # multi-digit page too
    out = tmp_path / "q.jsonl"
    assert export_queue(records, out) == 3
    for line in out.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        assert row["page_id"] == f"{row['source_file_id']}#p{row['source_page_number']}"
        # additive-only: the model's fields are still there.
        assert "document_type" in row and "classification_confidence" in row


def test_export_queue_only_needs_review(tmp_path):
    records = [
        _record(1, status=ReviewStatus.NEEDS_REVIEW),
        _record(2, status=ReviewStatus.AUTO_APPROVED),
    ]
    out = tmp_path / "q.jsonl"
    assert export_queue(records, out) == 1


def test_page_id_scheme_matches_audit(tmp_path):
    assert page_id_of(_record(5)) == "blobA#p5"


def test_queue_page_id_is_accepted_by_importer(tmp_path):
    # V11-M-1 (UT-5): the whole point of gap 3 — a page_id copied verbatim from a
    # queue row is a valid corrections.csv key (no hand editing of the hash).
    rec = _record(3, document_type="Change of Address")
    queue = tmp_path / "review_queue.jsonl"
    export_queue([rec], queue)
    queue_page_id = json.loads(queue.read_text(encoding="utf-8").strip())["page_id"]

    csv_path = tmp_path / "corrections.csv"
    _write_csv(csv_path, [dict(page_id=queue_page_id, action="confirm",
                               corrected_type="", reviewer_id="qa")])
    _import([rec], csv_path, review_timestamp=_REVIEW_TS)
    assert rec.review_status is ReviewStatus.REVIEWED
    assert rec.reviewer_id == "qa"


# --------------------------------------------------------------------------- #
# Task 2/3 — corrections import: confirm & correct
# --------------------------------------------------------------------------- #
def test_confirm_sets_reviewed_without_changing_type(tmp_path):
    rec = _record(document_type="Change of Address")
    csv_path = tmp_path / "c.csv"
    _write_csv(csv_path, [dict(page_id="blobA#p1", action="confirm",
                               corrected_type="", reviewer_id="analyst_1")])
    _import([rec], csv_path, review_timestamp=_REVIEW_TS)
    assert rec.review_status is ReviewStatus.REVIEWED
    assert rec.document_type == "Change of Address"  # unchanged
    assert rec.reviewer_id == "analyst_1"
    assert rec.review_timestamp == _REVIEW_TS


def test_correct_changes_type_and_sets_reviewed(tmp_path):
    rec = _record(document_type="unknown")
    csv_path = tmp_path / "c.csv"
    _write_csv(csv_path, [dict(page_id="blobA#p1", action="correct",
                               corrected_type="Death Certificate", reviewer_id="analyst_2")])
    _import([rec], csv_path, review_timestamp=_REVIEW_TS)
    assert rec.review_status is ReviewStatus.REVIEWED
    assert rec.document_type == "Death Certificate"
    assert rec.reviewer_id == "analyst_2"


def test_corrected_type_is_canonicalized_to_taxonomy_casing(tmp_path):
    rec = _record()
    csv_path = tmp_path / "c.csv"
    _write_csv(csv_path, [dict(page_id="blobA#p1", action="correct",
                               corrected_type="death certificate", reviewer_id="r")])
    _import([rec], csv_path)
    assert rec.document_type == "Death Certificate"  # canonical, not the raw input


# --------------------------------------------------------------------------- #
# Audit integration (E-3)
# --------------------------------------------------------------------------- #
def test_confirm_and_correct_append_audit_events(tmp_path):
    records = [_record(1, document_type="unknown"), _record(2, document_type="unknown")]
    csv_path = tmp_path / "c.csv"
    _write_csv(csv_path, [
        dict(page_id="blobA#p1", action="confirm", corrected_type="", reviewer_id="r1"),
        dict(page_id="blobA#p2", action="correct",
             corrected_type="Death Certificate", reviewer_id="r2"),
    ])
    writer = AuditWriter(tmp_path / "audit.db")
    _import(records, csv_path, audit_writer=writer, review_timestamp=_REVIEW_TS)
    events = writer.all_entries()
    assert [e.action for e in events] == ["reviewed", "corrected"]
    assert events[0].actor_id == "r1"
    corrected = events[1]
    assert corrected.before_value == "unknown"
    assert corrected.after_value == "Death Certificate"
    assert corrected.actor_id == "r2"
    assert writer.verify_chain() is True


def test_no_audit_writer_still_updates_records(tmp_path):
    rec = _record()
    csv_path = tmp_path / "c.csv"
    _write_csv(csv_path, [dict(page_id="blobA#p1", action="confirm",
                               corrected_type="", reviewer_id="r")])
    _import([rec], csv_path)  # no audit_writer
    assert rec.review_status is ReviewStatus.REVIEWED


# --------------------------------------------------------------------------- #
# E-3 — reject action: status -> rejected, type untouched, audited, not stored
# --------------------------------------------------------------------------- #
def test_reject_sets_rejected_status_without_changing_type(tmp_path):
    rec = _record(document_type="Change of Address")
    csv_path = tmp_path / "c.csv"
    _write_csv(csv_path, [dict(page_id="blobA#p1", action="reject",
                               corrected_type="", reviewer_id="analyst_r")])
    _import([rec], csv_path, review_timestamp=_REVIEW_TS)
    assert rec.review_status is ReviewStatus.REJECTED
    assert rec.document_type == "Change of Address"  # prediction left untouched
    assert rec.reviewer_id == "analyst_r"
    assert rec.review_timestamp == _REVIEW_TS


def test_reject_appends_rejected_audit_event(tmp_path):
    rec = _record(document_type="Change of Address")
    csv_path = tmp_path / "c.csv"
    _write_csv(csv_path, [dict(page_id="blobA#p1", action="reject",
                               corrected_type="", reviewer_id="rj")])
    writer = AuditWriter(tmp_path / "audit.db")
    _import([rec], csv_path, audit_writer=writer, review_timestamp=_REVIEW_TS)
    events = writer.all_entries()
    assert [e.action for e in events] == ["rejected"]
    assert events[0].actor_id == "rj"
    # A reject affirms no type, so before == after (the untouched prediction).
    assert events[0].before_value == "Change of Address"
    assert events[0].after_value == "Change of Address"
    assert writer.verify_chain() is True


def test_reject_is_not_persisted_to_corrections_store(tmp_path):
    from backend.corrections import CorrectionsStore

    rec = _record(document_type="Change of Address")
    csv_path = tmp_path / "c.csv"
    _write_csv(csv_path, [dict(page_id="blobA#p1", action="reject",
                               corrected_type="", reviewer_id="rj")])
    store = CorrectionsStore(":memory:")
    try:
        _import([rec], csv_path, corrections_store=store, review_timestamp=_REVIEW_TS)
        # A refusal is not a ground-truth label -> nothing stored for feedback.
        assert store.count() == 0
    finally:
        store.close()


# --------------------------------------------------------------------------- #
# H-1 — skip action: status -> skipped, type untouched, audited, not stored
# --------------------------------------------------------------------------- #
def test_skip_sets_skipped_status_without_changing_type(tmp_path):
    rec = _record(document_type="Change of Address")
    csv_path = tmp_path / "c.csv"
    _write_csv(csv_path, [dict(page_id="blobA#p1", action="skip",
                               corrected_type="", reviewer_id="analyst_s")])
    _import([rec], csv_path, review_timestamp=_REVIEW_TS)
    assert rec.review_status is ReviewStatus.SKIPPED
    assert rec.document_type == "Change of Address"  # prediction left untouched
    assert rec.reviewer_id == "analyst_s"
    assert rec.review_timestamp == _REVIEW_TS


def test_skip_appends_skipped_audit_event(tmp_path):
    rec = _record(document_type="Change of Address")
    csv_path = tmp_path / "c.csv"
    _write_csv(csv_path, [dict(page_id="blobA#p1", action="skip",
                               corrected_type="", reviewer_id="sk")])
    writer = AuditWriter(tmp_path / "audit.db")
    _import([rec], csv_path, audit_writer=writer, review_timestamp=_REVIEW_TS)
    events = writer.all_entries()
    assert [e.action for e in events] == ["skipped"]
    assert events[0].actor_id == "sk"
    # A skip affirms no type, so before == after (the untouched prediction).
    assert events[0].before_value == "Change of Address"
    assert events[0].after_value == "Change of Address"
    assert writer.verify_chain() is True


def test_skip_is_not_persisted_to_corrections_store(tmp_path):
    from backend.corrections import CorrectionsStore

    rec = _record(document_type="Change of Address")
    csv_path = tmp_path / "c.csv"
    _write_csv(csv_path, [dict(page_id="blobA#p1", action="skip",
                               corrected_type="", reviewer_id="sk")])
    store = CorrectionsStore(":memory:")
    try:
        _import([rec], csv_path, corrections_store=store, review_timestamp=_REVIEW_TS)
        # A deferral is not a ground-truth label -> nothing stored for feedback.
        assert store.count() == 0
    finally:
        store.close()


# --------------------------------------------------------------------------- #
# Validation: schema, taxonomy, actions, fields
# --------------------------------------------------------------------------- #
def test_missing_required_column_raises(tmp_path):
    csv_path = tmp_path / "c.csv"
    _write_csv(csv_path, [{"page_id": "blobA#p1", "action": "confirm"}],
               header=["page_id", "action"])
    with pytest.raises(CorrectionsError, match="missing required column"):
        _import([_record()], csv_path)


def test_unknown_taxonomy_type_rejected(tmp_path):
    csv_path = tmp_path / "c.csv"
    _write_csv(csv_path, [dict(page_id="blobA#p1", action="correct",
                               corrected_type="Nonexistent Type", reviewer_id="r")])
    with pytest.raises(CorrectionsError, match="not a known taxonomy type"):
        _import([_record()], csv_path)


def test_invalid_action_rejected(tmp_path):
    csv_path = tmp_path / "c.csv"
    _write_csv(csv_path, [dict(page_id="blobA#p1", action="frobnicate",
                               corrected_type="", reviewer_id="r")])
    with pytest.raises(CorrectionsError, match="invalid action"):
        _import([_record()], csv_path)


def test_correct_without_corrected_type_rejected(tmp_path):
    csv_path = tmp_path / "c.csv"
    _write_csv(csv_path, [dict(page_id="blobA#p1", action="correct",
                               corrected_type="", reviewer_id="r")])
    with pytest.raises(CorrectionsError, match="requires a corrected_type"):
        _import([_record()], csv_path)


def test_unknown_page_id_rejected(tmp_path):
    csv_path = tmp_path / "c.csv"
    _write_csv(csv_path, [dict(page_id="blobA#p99", action="confirm",
                               corrected_type="", reviewer_id="r")])
    with pytest.raises(CorrectionsError, match="unknown page_id"):
        _import([_record()], csv_path)


def test_missing_reviewer_id_rejected(tmp_path):
    csv_path = tmp_path / "c.csv"
    _write_csv(csv_path, [dict(page_id="blobA#p1", action="confirm",
                               corrected_type="", reviewer_id="")])
    with pytest.raises(CorrectionsError, match="missing reviewer_id"):
        _import([_record()], csv_path)


# --------------------------------------------------------------------------- #
# Strict (atomic) vs non-strict
# --------------------------------------------------------------------------- #
def test_strict_mode_aborts_without_applying_any(tmp_path):
    records = [_record(1), _record(2)]
    csv_path = tmp_path / "c.csv"
    _write_csv(csv_path, [
        dict(page_id="blobA#p1", action="confirm", corrected_type="", reviewer_id="r1"),
        dict(page_id="blobA#p99", action="confirm", corrected_type="", reviewer_id="r2"),
    ])
    with pytest.raises(CorrectionsError):
        _import(records, csv_path)
    # Atomic: the valid p1 row was NOT applied because p99 was invalid.
    assert records[0].review_status is ReviewStatus.NEEDS_REVIEW


def test_non_strict_applies_valid_and_reports_invalid(tmp_path):
    records = [_record(1), _record(2)]
    csv_path = tmp_path / "c.csv"
    _write_csv(csv_path, [
        dict(page_id="blobA#p1", action="confirm", corrected_type="", reviewer_id="r1"),
        dict(page_id="blobA#p99", action="confirm", corrected_type="", reviewer_id="r2"),
    ])
    with pytest.raises(CorrectionsError) as exc:
        _import(records, csv_path, strict=False)
    assert records[0].review_status is ReviewStatus.REVIEWED  # valid row applied
    assert len(exc.value.errors) == 1


def test_all_invalid_rows_reported_at_once(tmp_path):
    csv_path = tmp_path / "c.csv"
    _write_csv(csv_path, [
        dict(page_id="blobA#p99", action="confirm", corrected_type="", reviewer_id="r"),
        dict(page_id="blobA#p1", action="frobnicate", corrected_type="", reviewer_id="r"),
    ])
    with pytest.raises(CorrectionsError) as exc:
        _import([_record()], csv_path)
    assert len(exc.value.errors) == 2  # both problems surfaced together


# --------------------------------------------------------------------------- #
# Edge cases
# --------------------------------------------------------------------------- #
def test_empty_corrections_file_is_noop(tmp_path):
    csv_path = tmp_path / "empty.csv"
    csv_path.write_text("", encoding="utf-8")
    rec = _record()
    _import([rec], csv_path)
    assert rec.review_status is ReviewStatus.NEEDS_REVIEW  # untouched


def test_header_only_corrections_file_is_noop(tmp_path):
    csv_path = tmp_path / "hdr.csv"
    _write_csv(csv_path, [])
    rec = _record()
    _import([rec], csv_path)
    assert rec.review_status is ReviewStatus.NEEDS_REVIEW


def test_missing_corrections_file_raises(tmp_path):
    with pytest.raises(CorrectionsError, match="not found"):
        _import([_record()], tmp_path / "does_not_exist.csv")


def test_empty_review_queue_export(tmp_path):
    out = tmp_path / "q.jsonl"
    assert export_queue([], out) == 0
    assert out.read_text(encoding="utf-8") == ""


# --------------------------------------------------------------------------- #
# Integration — round-trip: export -> correct -> import -> re-export
# --------------------------------------------------------------------------- #
def test_roundtrip_export_correct_import_reexport(tmp_path):
    records = [
        _record(1, document_type="unknown", status=ReviewStatus.NEEDS_REVIEW),
        _record(2, document_type="unknown", status=ReviewStatus.NEEDS_REVIEW),
    ]
    # 1. export the queue
    queue = tmp_path / "review_queue.jsonl"
    assert export_queue(records, queue) == 2

    # 2. reviewer writes corrections (confirm p1, correct p2)
    corrections = tmp_path / "corrections.csv"
    _write_csv(corrections, [
        dict(page_id="blobA#p1", action="confirm", corrected_type="", reviewer_id="analyst_1"),
        dict(page_id="blobA#p2", action="correct",
             corrected_type="Change of Address", reviewer_id="analyst_1"),
    ])

    # 3. import corrections (with audit)
    writer = AuditWriter(tmp_path / "audit.db")
    _import(records, corrections, audit_writer=writer, review_timestamp=_REVIEW_TS)

    # 4. re-export: both are now reviewed, so the needs_review queue is empty.
    requeue = tmp_path / "review_queue_2.jsonl"
    assert export_queue(records, requeue) == 0
    assert all(r.review_status is ReviewStatus.REVIEWED for r in records)
    assert records[1].document_type == "Change of Address"
    # Audit trail captured both actions and remains verifiable.
    assert [e.action for e in writer.all_entries()] == ["reviewed", "corrected"]
    assert writer.verify_chain() is True


# --------------------------------------------------------------------------- #
# ReviewImporter class direct use
# --------------------------------------------------------------------------- #
def test_review_importer_class_api(tmp_path):
    csv_path = tmp_path / "c.csv"
    _write_csv(csv_path, [dict(page_id="blobA#p1", action="confirm",
                               corrected_type="", reviewer_id="r")])
    importer = ReviewImporter(_taxonomy())
    rec = _record()
    importer.import_corrections([rec], csv_path, review_timestamp=_REVIEW_TS)
    assert rec.review_status is ReviewStatus.REVIEWED
