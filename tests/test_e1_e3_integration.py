"""E-1 x E-3 — integrated review-correction + audit tests.

The isolated units are covered in test_review.py (E-1) and test_audit.py (E-3).
This module covers the cross-cutting scenarios the story targets — "Round-Trip
Corrections, Tamper Detection & Audit Query Filters" — where an E-1 correction
must (a) produce E-3 audit entries, (b) be retrievable via every audit query
filter, (c) survive hash-chain verification, and (d) be tamper-detectable. Plus
the E-3 `reject` action and filtered-CSV export the unit files don't combine.
"""
from __future__ import annotations

import csv
import sqlite3
from datetime import datetime, timezone

import pytest

from backend.audit import AuditWriter, ChainIntegrityError
from backend.config import DocType, Family, Taxonomy
from backend.models import AuditAction, AuditEvent, PageRecord, ReviewStatus
from backend.review import export_queue, import_corrections

_TS = datetime(2026, 7, 16, 9, 0, tzinfo=timezone.utc)


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
def _taxonomy() -> Taxonomy:
    return Taxonomy(
        classifier_version="baseline-0.1",
        families=[
            Family(name="Member Identity & Profile", types=[DocType(name="Change of Address")]),
            Family(name="Beneficiary & Death Benefit", types=[DocType(name="Death Certificate")]),
        ],
        exception_classes=["unknown"],
    )


def _record(page: int, *, document_type="unknown", status=ReviewStatus.NEEDS_REVIEW) -> PageRecord:
    return PageRecord(
        source_file_id="blobA",
        source_file_name="a.pdf",
        source_page_number=page,
        document_instance_id="blobA__doc_01",
        page_of_document="1/1",
        document_family="Exception Classes",
        document_type=document_type,
        classification_confidence=0.3,
        review_status=status,
        classified_at=datetime(2026, 7, 15, 10, 32),
        classifier_version="baseline-0.1",
    )


def _write_corrections(path, rows):
    header = ["page_id", "action", "corrected_type", "reviewer_id"]
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=header)
        w.writeheader()
        w.writerows(rows)


# --------------------------------------------------------------------------- #
# E-1 x E-3 — corrections produce audit entries retrievable by every filter
# --------------------------------------------------------------------------- #
def test_corrections_produce_audit_entries_queryable_by_all_filters(tmp_path):
    records = [_record(1), _record(2)]
    corrections = tmp_path / "corrections.csv"
    _write_corrections(corrections, [
        dict(page_id="blobA#p1", action="confirm", corrected_type="", reviewer_id="analyst_1"),
        dict(page_id="blobA#p2", action="correct",
             corrected_type="Death Certificate", reviewer_id="analyst_2"),
    ])
    writer = AuditWriter(tmp_path / "audit.db")
    import_corrections(records, corrections, taxonomy=_taxonomy(),
                       audit_writer=writer, review_timestamp=_TS)

    # by page_id
    assert [e.action for e in writer.query(page_id="blobA#p1")] == ["reviewed"]
    assert [e.action for e in writer.query(page_id="blobA#p2")] == ["corrected"]
    # by actor
    assert [e.actor_id for e in writer.query(actor_id="analyst_2")] == ["analyst_2"]
    # by action
    assert len(writer.query(action=AuditAction.CORRECTED)) == 1
    assert len(writer.query(action="reviewed")) == 1
    # by date range (both correction events share _TS)
    assert len(writer.query(start=_TS, end=_TS)) == 2
    # chain intact after the corrections were written
    assert writer.verify_chain() is True


def test_correct_audit_entry_records_before_and_after_type(tmp_path):
    records = [_record(1, document_type="unknown")]
    corrections = tmp_path / "c.csv"
    _write_corrections(corrections, [
        dict(page_id="blobA#p1", action="correct",
             corrected_type="Change of Address", reviewer_id="r1"),
    ])
    writer = AuditWriter(tmp_path / "audit.db")
    import_corrections(records, corrections, taxonomy=_taxonomy(), audit_writer=writer)
    (event,) = writer.query(page_id="blobA#p1")
    assert event.before_value == "unknown"
    assert event.after_value == "Change of Address"


# --------------------------------------------------------------------------- #
# Round-trip integrity: export -> correct -> import -> re-export + audit query
# --------------------------------------------------------------------------- #
def test_full_roundtrip_with_audit_and_requery(tmp_path):
    records = [_record(1), _record(2)]
    # 1. export queue (both need review)
    assert export_queue(records, tmp_path / "queue.jsonl") == 2
    # 2. correct both, 3. import with audit
    corrections = tmp_path / "corrections.csv"
    _write_corrections(corrections, [
        dict(page_id="blobA#p1", action="confirm", corrected_type="", reviewer_id="r1"),
        dict(page_id="blobA#p2", action="correct",
             corrected_type="Change of Address", reviewer_id="r1"),
    ])
    writer = AuditWriter(tmp_path / "audit.db")
    import_corrections(records, corrections, taxonomy=_taxonomy(),
                       audit_writer=writer, review_timestamp=_TS)
    # 4. re-export -> queue is now empty (both reviewed)
    assert export_queue(records, tmp_path / "queue2.jsonl") == 0
    # audit trail is queryable and verifies
    assert len(writer.all_entries()) == 2
    assert writer.verify_chain() is True


def test_reimporting_same_corrections_is_stable(tmp_path):
    # Applying the same corrections twice leaves the record in the same state
    # (idempotent merge) — a regression guard for double-processing.
    records = [_record(1)]
    corrections = tmp_path / "c.csv"
    _write_corrections(corrections, [
        dict(page_id="blobA#p1", action="correct",
             corrected_type="Change of Address", reviewer_id="r1"),
    ])
    import_corrections(records, corrections, taxonomy=_taxonomy(), review_timestamp=_TS)
    snapshot = records[0].model_dump()
    import_corrections(records, corrections, taxonomy=_taxonomy(), review_timestamp=_TS)
    assert records[0].model_dump() == snapshot


# --------------------------------------------------------------------------- #
# Tamper detection on a CORRECTION audit entry (not just a classify entry)
# --------------------------------------------------------------------------- #
def test_tampering_with_a_correction_entry_breaks_chain(tmp_path):
    records = [_record(1), _record(2)]
    corrections = tmp_path / "c.csv"
    _write_corrections(corrections, [
        dict(page_id="blobA#p1", action="confirm", corrected_type="", reviewer_id="r1"),
        dict(page_id="blobA#p2", action="correct",
             corrected_type="Death Certificate", reviewer_id="r2"),
    ])
    db = tmp_path / "audit.db"
    writer = AuditWriter(db)
    import_corrections(records, corrections, taxonomy=_taxonomy(), audit_writer=writer)
    writer.close()

    # Forge the reviewer on the correction entry (log_id 2), bypassing the trigger.
    raw = sqlite3.connect(str(db))
    raw.execute("DROP TRIGGER audit_log_no_update")
    raw.execute("UPDATE audit_log SET actor_id='attacker' WHERE log_id=2")
    raw.commit()
    raw.close()

    w2 = AuditWriter(db)
    with pytest.raises(ChainIntegrityError) as exc:
        w2.verify_chain()
    assert exc.value.log_id == 2
    w2.close()


# --------------------------------------------------------------------------- #
# E-3 reject action + retrievable/hash-matches (Task 4 exact wording)
# --------------------------------------------------------------------------- #
def test_reject_action_recorded_and_retrievable(tmp_path):
    writer = AuditWriter(tmp_path / "audit.db")
    rec = writer.append(
        AuditEvent(
            timestamp=_TS, source_file_id="blobA", source_page_number=1,
            action=AuditAction.REJECTED, from_value="unknown", to_value=None,
            actor="analyst_9", confidence=None,
        )
    )
    (stored,) = writer.query(action=AuditAction.REJECTED)
    assert stored.log_id == rec.log_id
    assert stored.action == "rejected"
    assert stored.actor_id == "analyst_9"
    # appended entry is retrievable AND its stored hash matches the returned one
    assert stored.entry_hash == rec.entry_hash
    assert writer.verify_chain() is True


def test_classify_review_correct_reject_all_produce_entries(tmp_path):
    # The full action vocabulary flows through one log and stays chain-verifiable.
    writer = AuditWriter(tmp_path / "audit.db")
    for i, action in enumerate(
        [AuditAction.CLASSIFIED, AuditAction.REVIEWED,
         AuditAction.CORRECTED, AuditAction.REJECTED],
        start=1,
    ):
        writer.append(AuditEvent(
            timestamp=datetime(2026, 7, 16, 9, i, tzinfo=timezone.utc),
            source_file_id="blobA", source_page_number=1, action=action,
            from_value=None, to_value="x", actor="sys", confidence=0.5,
        ))
    assert [e.action for e in writer.all_entries()] == [
        "classified", "reviewed", "corrected", "rejected"
    ]
    assert writer.verify_chain() is True


# --------------------------------------------------------------------------- #
# Filtered CSV export (query filter + export combined)
# --------------------------------------------------------------------------- #
def test_export_csv_filtered_by_action(tmp_path):
    records = [_record(1), _record(2)]
    corrections = tmp_path / "c.csv"
    _write_corrections(corrections, [
        dict(page_id="blobA#p1", action="confirm", corrected_type="", reviewer_id="r1"),
        dict(page_id="blobA#p2", action="correct",
             corrected_type="Death Certificate", reviewer_id="r2"),
    ])
    writer = AuditWriter(tmp_path / "audit.db")
    import_corrections(records, corrections, taxonomy=_taxonomy(), audit_writer=writer)

    out = tmp_path / "corrected_only.csv"
    n = writer.export_csv(out, action=AuditAction.CORRECTED)
    assert n == 1
    rows = list(csv.DictReader(out.open(encoding="utf-8", newline="")))
    assert len(rows) == 1
    assert rows[0]["action"] == "corrected"
    assert rows[0]["page_id"] == "blobA#p2"


def test_export_csv_filtered_by_date(tmp_path):
    writer = AuditWriter(tmp_path / "audit.db")
    for minute in (1, 5, 9):
        writer.append(AuditEvent(
            timestamp=datetime(2026, 7, 16, 9, minute, tzinfo=timezone.utc),
            source_file_id="blobA", source_page_number=1, action=AuditAction.CLASSIFIED,
            from_value=None, to_value="x", actor="sys", confidence=0.5,
        ))
    out = tmp_path / "window.csv"
    n = writer.export_csv(
        out,
        start=datetime(2026, 7, 16, 9, 2, tzinfo=timezone.utc),
        end=datetime(2026, 7, 16, 9, 6, tzinfo=timezone.utc),
    )
    assert n == 1  # only the 9:05 entry falls in the window


# --------------------------------------------------------------------------- #
# Empty-state regressions across both features
# --------------------------------------------------------------------------- #
def test_empty_audit_log_and_empty_corrections_coexist(tmp_path):
    writer = AuditWriter(tmp_path / "audit.db")
    empty_corrections = tmp_path / "empty.csv"
    empty_corrections.write_text("", encoding="utf-8")
    records = [_record(1)]
    import_corrections(records, empty_corrections, taxonomy=_taxonomy(), audit_writer=writer)
    # no corrections applied -> no audit entries -> empty log still verifies
    assert records[0].review_status is ReviewStatus.NEEDS_REVIEW
    assert writer.all_entries() == []
    assert writer.verify_chain() is True
