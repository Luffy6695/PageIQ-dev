"""The page-record contract (04_DATA_MODEL.md) holds its shape and defaults."""
from datetime import datetime

from backend.models import (
    Alternative,
    ExceptionReason,
    PageRecord,
    ReviewStatus,
    TriState,
)


def _minimal_record() -> PageRecord:
    return PageRecord(
        source_file_id="batch_2024_03_blob_017",
        source_file_name="scan_2024_03_017.pdf",
        source_page_number=5,
        document_instance_id="batch_2024_03_blob_017__doc_03",
        page_of_document="1/2",
        document_family="Beneficiary & Death Benefit",
        document_type="Life Insurance Beneficiary Form",
        classification_confidence=0.91,
        review_status=ReviewStatus.AUTO_APPROVED,
        classified_at=datetime(2026, 7, 15, 10, 32),
        classifier_version="baseline-0.1",
    )


def test_required_fields_set():
    rec = _minimal_record()
    assert rec.source_page_number == 5
    assert rec.review_status is ReviewStatus.AUTO_APPROVED


def test_pii_fields_default_off():
    rec = _minimal_record()
    assert rec.member_identifier is None
    assert rec.member_name is None


def test_optional_signals_default_unknown():
    rec = _minimal_record()
    assert rec.signature_present is TriState.UNKNOWN
    assert rec.notary_present is TriState.UNKNOWN
    assert rec.exception_reason is None


def test_alternatives_attach():
    rec = _minimal_record()
    rec.alternatives = [Alternative("VSF Beneficiary Form", 0.06)]
    assert rec.alternatives[0].document_type == "VSF Beneficiary Form"


def test_exception_reason_enum_values():
    assert ExceptionReason.LOW_CONFIDENCE.value == "low_confidence"
