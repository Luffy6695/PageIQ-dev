"""C5 — Tagging tests: assemble the PageRecord (TC-C5-01..07).

Covers the C5 acceptance criteria: every required 04 field populated and the
record passes the D-1 exit check; PII gated OFF by default; layout signals mapped
to form_code / revision / signature / notary / ocr_quality; classifier and
segmentation exception reasons preserved; a valid pre-route review_status; and a
full round-trip through backend.validate.
"""
from __future__ import annotations

from datetime import datetime

from backend.config import PIIConfig, Settings, load_settings
from backend.models import (
    Alternative,
    ClassificationResult,
    ExceptionReason,
    ExtractedPage,
    LayoutFeatures,
    PageHandle,
    PageRecord,
    ReviewStatus,
    TriState,
)
from backend.tag import build_record
from backend.validate import validate_record

_CLASSIFIED_AT = datetime(2026, 7, 15, 10, 32)


# --------------------------------------------------------------------------- #
# Builders
# --------------------------------------------------------------------------- #
def _page(
    *,
    text: str = "a page with a full paragraph of genuine body text content",
    form_codes: list[str] | None = None,
    revisions: list[str] | None = None,
    signature: bool = False,
    notary: bool = False,
    header: str | None = None,
    ocr_quality: float | None = None,
) -> ExtractedPage:
    return ExtractedPage(
        handle=PageHandle("blob_017", "scan_017.pdf", 5, "test_data/scan_017.pdf"),
        page_text=text,
        layout=LayoutFeatures(
            header_text=header,
            form_code_candidates=form_codes or [],
            revision_candidates=revisions or [],
            signature_block_present=signature,
            notary_block_present=notary,
        ),
        ocr_quality_score=ocr_quality,
    )


def _result(
    *,
    document_type: str = "Life Insurance Beneficiary Form",
    document_family: str = "Beneficiary & Death Benefit",
    confidence: float = 0.91,
    alternatives: list[Alternative] | None = None,
    exception_reason: ExceptionReason | None = None,
) -> ClassificationResult:
    return ClassificationResult(
        document_type=document_type,
        document_family=document_family,
        classification_confidence=confidence,
        alternatives=alternatives or [],
        exception_reason=exception_reason,
    )


def _build(page: ExtractedPage, result: ClassificationResult, settings: Settings, **kw):
    return build_record(
        page=page,
        result=result,
        document_instance_id="blob_017__doc_03",
        page_of_document="1/2",
        classifier_version="baseline-0.1",
        settings=settings,
        classified_at=_CLASSIFIED_AT,
        **kw,
    )


def _pii_off() -> Settings:
    return load_settings()  # shipped config: PII off


def _pii_on() -> Settings:
    s = load_settings()
    s.pii = PIIConfig(
        enabled=True, extract_member_identifier=True, extract_member_name=True
    )
    return s


# --------------------------------------------------------------------------- #
# TC-C5-01 — fully-populated inputs -> all required fields; validates
# --------------------------------------------------------------------------- #
def test_tc_c5_01_full_record_validates():
    rec = _build(
        _page(form_codes=["FPF 142"], revisions=["Rev 5/21"], signature=True,
              notary=True, ocr_quality=0.97),
        _result(alternatives=[Alternative("VSF Beneficiary Form", 0.06)]),
        _pii_off(),
    )
    assert isinstance(rec, PageRecord)
    # Required fields sourced correctly.
    assert rec.source_file_id == "blob_017"
    assert rec.source_file_name == "scan_017.pdf"
    assert rec.source_page_number == 5
    assert rec.document_instance_id == "blob_017__doc_03"
    assert rec.page_of_document == "1/2"
    assert rec.document_family == "Beneficiary & Death Benefit"
    assert rec.document_type == "Life Insurance Beneficiary Form"
    assert rec.classification_confidence == 0.91
    assert rec.classifier_version == "baseline-0.1"
    assert rec.classified_at == _CLASSIFIED_AT
    # Passes the D-1 exit check with no error.
    assert PageRecord.model_validate(rec.model_dump()) is not None


# --------------------------------------------------------------------------- #
# TC-C5-02 — PII off (default) -> member_identifier / member_name None
# --------------------------------------------------------------------------- #
def test_tc_c5_02_pii_off_leaves_pii_none():
    rec = _build(_page(text="Member Name: John Smith SSN: 123-45-6789"),
                 _result(), _pii_off())
    assert rec.member_identifier is None
    assert rec.member_name is None


# --------------------------------------------------------------------------- #
# TC-C5-03 — PII flags on -> gate allows population (None here until extractor)
# --------------------------------------------------------------------------- #
def test_tc_c5_03_pii_on_gate_present_still_none_without_extractor():
    rec = _build(_page(text="Member Name: John Smith SSN: 123-45-6789"),
                 _result(), _pii_on())
    # The gate is present; no extractor exists yet, so values remain None either
    # way. Only enabling policy could ever populate them.
    assert rec.member_identifier is None
    assert rec.member_name is None


# --------------------------------------------------------------------------- #
# TC-C5-04 — layout has form code + notary -> mapped onto the record
# --------------------------------------------------------------------------- #
def test_tc_c5_04_layout_form_code_and_notary_mapped():
    rec = _build(
        _page(form_codes=["FPF 185", "FPF 999"], revisions=["Rev 9/22"], notary=True),
        _result(), _pii_off(),
    )
    assert rec.form_code == "FPF 185"  # first candidate
    assert rec.form_revision == "Rev 9/22"
    assert rec.notary_present is TriState.YES
    assert rec.signature_present is TriState.NO  # not present in layout


# --------------------------------------------------------------------------- #
# TC-C5-05 — no layout signals -> safe defaults; still validates
# --------------------------------------------------------------------------- #
def test_tc_c5_05_no_layout_signals_safe_defaults():
    rec = _build(_page(), _result(), _pii_off())
    assert rec.form_code is None
    assert rec.form_revision is None
    assert rec.signature_present is TriState.NO
    assert rec.notary_present is TriState.NO
    assert rec.ocr_quality_score is None
    assert rec.document_date is None
    assert PageRecord.model_validate(rec.model_dump()) is not None


# --------------------------------------------------------------------------- #
# TC-C5-06 — classifier exception_reason survives onto the record
# --------------------------------------------------------------------------- #
def test_tc_c5_06_classifier_exception_reason_preserved():
    rec = _build(
        _page(),
        _result(document_type="unknown", document_family="Exception Classes",
                exception_reason=ExceptionReason.UNKNOWN),
        _pii_off(),
    )
    assert rec.exception_reason is ExceptionReason.UNKNOWN


def test_tc_c5_06b_boundary_ambiguous_override_representable():
    # Coordination note: the segmenter's boundary_ambiguous is passed via override
    # and takes precedence over the classifier's exception_reason.
    rec = _build(
        _page(),
        _result(exception_reason=ExceptionReason.UNKNOWN),
        _pii_off(),
        exception_reason=ExceptionReason.BOUNDARY_AMBIGUOUS,
    )
    assert rec.exception_reason is ExceptionReason.BOUNDARY_AMBIGUOUS


# --------------------------------------------------------------------------- #
# TC-C5-07 — round-trips through backend.validate.validate_record
# --------------------------------------------------------------------------- #
def test_tc_c5_07_roundtrips_through_validate_record():
    rec = _build(
        _page(form_codes=["FPF 142"], signature=True, ocr_quality=0.88),
        _result(alternatives=[Alternative("VSF Beneficiary Form", 0.06)]),
        _pii_off(),
    )
    validated = validate_record(rec)
    assert validated.document_type == "Life Insurance Beneficiary Form"
    assert validated.form_code == "FPF 142"


# --------------------------------------------------------------------------- #
# Additional coverage — pre-route default, alternatives coercion, purity
# --------------------------------------------------------------------------- #
def test_review_status_is_pre_route_needs_review():
    # build_record never decides routing; NEEDS_REVIEW is the safe pre-route state.
    rec = _build(_page(), _result(confidence=0.99), _pii_off())
    assert rec.review_status is ReviewStatus.NEEDS_REVIEW
    assert rec.routing_reason is None
    assert rec.reviewer_id is None and rec.review_timestamp is None


def test_alternatives_coerced_to_model():
    from backend.models import AlternativeModel

    rec = _build(_page(), _result(alternatives=[Alternative("VSF Beneficiary Form", 0.06)]),
                 _pii_off())
    assert isinstance(rec.alternatives[0], AlternativeModel)
    assert rec.alternatives[0].document_type == "VSF Beneficiary Form"
    assert rec.alternatives[0].confidence == 0.06


def test_build_record_is_pure_and_repeatable():
    page, result, settings = _page(form_codes=["FPF 142"]), _result(), _pii_off()
    a = _build(page, result, settings)
    b = _build(page, result, settings)
    assert a.model_dump() == b.model_dump()  # same inputs -> identical record
