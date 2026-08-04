"""Tests for D-1 — PageRecord model & pipeline exit-point validation.

Covers D-1 Task 4:
  * a PageRecord with all required fields validates,
  * a missing required field raises ValidationError,
  * invalid field types/ranges are rejected,
  * optional fields behave (defaults + fill-where-detected),
  * the ValidationStep runs over a batch,
  * schema-validation failures surface a clear RecordValidationError,
  * edge cases + regressions (enum members preserved, alternatives coercion,
    source-order preserved).
"""
from __future__ import annotations

from datetime import date, datetime

import pytest
from pydantic import ValidationError

from backend.errors import RecordValidationError
from backend.models import (
    Alternative,
    AlternativeModel,
    ExceptionReason,
    PageRecord,
    ReviewStatus,
    TriState,
)
from backend.validate import validate_record, validate_records

# Exactly the 8 required fields D-1 Task 1 enumerates, plus the 3 the 04 schema
# also marks Required (review_status, classified_at, classifier_version).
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


# --------------------------------------------------------------------------- #
# Valid record
# --------------------------------------------------------------------------- #
def test_valid_record_with_all_required_fields():
    rec = _record()
    assert rec.source_page_number == 5
    assert rec.review_status is ReviewStatus.AUTO_APPROVED  # enum member preserved
    assert validate_record(rec) is not None


def test_model_validate_accepts_a_plain_dict():
    # D-1: "ValidationStep calls model.model_validate()."
    rec = PageRecord.model_validate(_REQUIRED)
    assert rec.document_type == "Life Insurance Beneficiary Form"


# --------------------------------------------------------------------------- #
# Missing required fields
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("missing", sorted(_REQUIRED))
def test_missing_any_required_field_raises(missing):
    payload = {k: v for k, v in _REQUIRED.items() if k != missing}
    with pytest.raises(ValidationError):
        PageRecord.model_validate(payload)


# --------------------------------------------------------------------------- #
# Invalid types / ranges
# --------------------------------------------------------------------------- #
def test_confidence_out_of_range_rejected():
    with pytest.raises(ValidationError):
        _record(classification_confidence=1.5)


def test_negative_page_number_rejected():
    with pytest.raises(ValidationError):
        _record(source_page_number=0)


def test_unknown_field_rejected():
    with pytest.raises(ValidationError):
        _record(bogus_field="x")


def test_bad_enum_value_rejected():
    with pytest.raises(ValidationError):
        _record(review_status="not_a_status")


# --------------------------------------------------------------------------- #
# Optional field behavior
# --------------------------------------------------------------------------- #
def test_optional_fields_default_correctly():
    rec = _record()
    assert rec.form_code is None
    assert rec.document_date is None
    assert rec.signature_present is TriState.UNKNOWN
    assert rec.notary_present is TriState.UNKNOWN
    assert rec.exception_reason is None
    assert rec.routing_reason is None  # D-3: set only when Route sends to review
    assert rec.member_identifier is None and rec.member_name is None
    assert rec.alternatives == []


def test_optional_enrichment_fills_where_detected():
    rec = _record(
        form_code="FPF 142",
        form_revision="Rev 5/21",
        document_date=date(2024, 2, 18),
        signature_present=TriState.YES,
        notary_present=TriState.YES,
        ocr_quality_score=0.97,
    )
    assert rec.form_code == "FPF 142"
    assert rec.document_date == date(2024, 2, 18)
    assert rec.signature_present is TriState.YES


def test_alternatives_accept_classifier_dataclass():
    # The classifier emits Alternative dataclasses; the record coerces them.
    rec = _record(alternatives=[Alternative("VSF Beneficiary Form", 0.06)])
    assert isinstance(rec.alternatives[0], AlternativeModel)
    assert rec.alternatives[0].document_type == "VSF Beneficiary Form"
    assert rec.alternatives[0].confidence == 0.06


def test_alternatives_reject_bad_confidence():
    with pytest.raises(ValidationError):
        _record(alternatives=[{"document_type": "X", "confidence": 2.0}])


# --------------------------------------------------------------------------- #
# ValidationStep (exit point)
# --------------------------------------------------------------------------- #
def test_validate_records_passes_valid_batch_in_source_order():
    batch = [_record(source_page_number=i) for i in range(1, 4)]
    out = validate_records(batch)
    assert [r.source_page_number for r in out] == [1, 2, 3]  # order preserved


def test_validate_records_raises_on_invalid_member():
    good = _record()
    # Build an invalid record by bypassing construction validation, then mutate
    # via model_construct (no validation) to simulate a corrupt/replayed record.
    bad = PageRecord.model_construct(**{**_REQUIRED, "classification_confidence": 5.0})
    with pytest.raises(RecordValidationError) as exc:
        validate_records([good, bad])
    assert "failed 04-schema validation" in str(exc.value)


def test_validate_record_reports_offending_page():
    bad = PageRecord.model_construct(**{**_REQUIRED, "source_page_number": -3})
    with pytest.raises(RecordValidationError) as exc:
        validate_record(bad)
    assert "scan_017.pdf" in str(exc.value)  # names the page for the operator


# --------------------------------------------------------------------------- #
# Regression — record round-trips to JSON (export readiness, 04 §4.2)
# --------------------------------------------------------------------------- #
def test_record_serializes_to_json_with_plain_enum_strings():
    rec = _record(exception_reason=ExceptionReason.UNKNOWN)
    dumped = rec.model_dump(mode="json")
    assert dumped["review_status"] == "auto_approved"
    assert dumped["exception_reason"] == "unknown"
    assert dumped["signature_present"] == "unknown"
    # round-trips back into a valid record
    assert PageRecord.model_validate(dumped).document_type == rec.document_type
