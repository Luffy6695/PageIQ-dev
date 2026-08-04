"""N-COMBINED delivery contract tests (§0.8) — the full §3 acceptance suite (T7).

Every acceptance criterion is exercised here, section by section:

* **AC1** — splitting follows the segmentation result; byte-preserved, order matches
  source (``test_pages_are_byte_preserved_and_in_source_order`` and the split tests;
  end-to-end in ``test_end_to_end_delivery_contract_through_real_pipeline``).
* **AC2** — separator/blank pages dropped per config, every drop recorded in the
  manifest (``test_package_records_dropped_separator_in_manifest`` + the T2 tests).
* **AC3** — needs_review instances held out (or shipped flagged) per policy
  (``test_needs_review_*`` + ``test_package_records_held_document_*``).
* **AC4** — naming template, null placeholder, sanitization, deterministic + **logged**
  collision resolution (the ``test_naming_*`` block incl. ``test_naming_collision_is_logged``).
* **AC5** — folder/zip + manifest.csv/.jsonl + SHA-256 per PDF, idempotent — build
  twice, identical checksums (``test_package_is_idempotent_*``, ``test_package_zip_format_is_deterministic``).
* **AC6** — reconciliation ``pages_in == out + dropped + held``; a corrupt/removed
  page fails the build **loudly** (``test_reconcile_raises_loudly_on_a_lost_page``,
  ``test_build_package_fails_loudly_on_a_corrupt_source_page``).

The two tests T7 calls out explicitly — the corrupt/removed-page loud reconciliation
failure and the build-twice determinism check — are present, plus an end-to-end run
of the real pipeline into a package as the contract's integration proof.
"""
from __future__ import annotations

import hashlib
import io
import json
import logging
import shutil
import zipfile
from datetime import date, datetime, timezone
from pathlib import Path

import pytest
from pypdf import PdfReader, PdfWriter

from backend.config import DeliveryConfig
from backend.delivery.naming import resolve_output_path
from backend.delivery.package import (
    MANIFEST_CSV,
    MANIFEST_JSONL,
    RECONCILIATION_JSON,
    PackageResult,
    build_package,
    build_package_from_run,
    instances_from_records,
)
from backend.delivery.reconcile import (
    ReconciliationReport,
    reconcile,
    reconcile_report,
)
from backend.delivery.split import (
    BlobSplitter,
    DroppedPage,
    SplitDocument,
    SplitResult,
    split_blob,
)
from backend.errors import ReconciliationError
from backend.export import JSONLExporter
from backend.ingest import iter_pages
from backend.models import ExceptionReason, PageHandle, PageRecord, ReviewStatus
from backend.segment import DocumentInstance
from tests.test_extract_documents import _valid_text_pdf

_FROZEN_TS = datetime(2024, 1, 1, tzinfo=timezone.utc)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _make_pdf(tmp_path: Path, page_texts: list[str], name: str = "blob.pdf") -> Path:
    """Assemble one multi-page PDF, one page per text string (readable by pypdf)."""
    writer = PdfWriter()
    for i, text in enumerate(page_texts):
        part = _valid_text_pdf(tmp_path / f"_{name}_part_{i}.pdf", text)
        for page in PdfReader(str(part)).pages:
            writer.add_page(page)
    blob = tmp_path / name
    with open(blob, "wb") as fh:
        writer.write(fh)
    return blob


def _page_texts(pdf_bytes: bytes) -> list[str]:
    """Extracted text per page of an in-memory PDF (whitespace-normalized)."""
    reader = PdfReader(io.BytesIO(pdf_bytes))
    return [" ".join((p.extract_text() or "").split()) for p in reader.pages]


def _record_for(
    locator: PageHandle,
    *,
    exception_reason: ExceptionReason | None = None,
    review_status: ReviewStatus = ReviewStatus.AUTO_APPROVED,
) -> PageRecord:
    """A minimal valid PageRecord addressed to a locator's source identity.

    Only the fields the delivery split joins on (source identity) and reads
    (exception_reason) matter here; the rest carry safe, schema-valid defaults.
    """
    return PageRecord(
        source_file_id=locator.source_file_id,
        source_file_name=locator.source_file_name,
        source_page_number=locator.source_page_number,
        document_instance_id="inst",
        page_of_document="1/1",
        document_family="F",
        document_type="T",
        classification_confidence=0.9,
        review_status=review_status,
        classified_at=datetime(2024, 1, 1, tzinfo=timezone.utc),
        classifier_version="test-1",
        exception_reason=exception_reason,
    )


def _naming_record(
    *,
    document_family: str = "Pension",
    document_type: str = "W-4P",
    document_instance_id: str = "abc123",
    document_date: date | None = date(2024, 3, 9),
    form_code: str | None = "FPF 185",
) -> PageRecord:
    """A PageRecord carrying the fields the naming template renders (T4)."""
    return PageRecord(
        source_file_id="fid",
        source_file_name="blob.pdf",
        source_page_number=1,
        document_instance_id=document_instance_id,
        page_of_document="1/1",
        document_family=document_family,
        document_type=document_type,
        classification_confidence=0.9,
        review_status=ReviewStatus.AUTO_APPROVED,
        classified_at=datetime(2024, 1, 1, tzinfo=timezone.utc),
        classifier_version="test-1",
        document_date=document_date,
        form_code=form_code,
    )


_TEMPLATE = "{family}/{type}/{document_date}_{form_code}_{instance_id}.pdf"


def _pkg_record(
    locator: PageHandle,
    *,
    instance_id: str,
    document_type: str = "Physician Statement",
    document_family: str = "Medical",
    document_date: date | None = date(2024, 3, 9),
    form_code: str | None = "FPF 185",
    exception_reason: ExceptionReason | None = None,
    review_status: ReviewStatus = ReviewStatus.AUTO_APPROVED,
) -> PageRecord:
    """A PageRecord for a package test, addressed to a locator and an instance."""
    return PageRecord(
        source_file_id=locator.source_file_id,
        source_file_name=locator.source_file_name,
        source_page_number=locator.source_page_number,
        document_instance_id=instance_id,
        page_of_document="1/1",
        document_family=document_family,
        document_type=document_type,
        classification_confidence=0.9,
        review_status=review_status,
        classified_at=_FROZEN_TS,
        classifier_version="test-1",
        document_date=document_date,
        form_code=form_code,
        exception_reason=exception_reason,
    )


def _two_doc_scenario(tmp_path):
    """A 3-page run: pages 1-2 = one Pension doc, page 3 = one Medical doc."""
    blob = _make_pdf(tmp_path, ["a1", "a2", "b1"])
    locators = list(iter_pages(blob))
    instances = [
        DocumentInstance("ia", "Disability Application", "Pension", [0, 1], "first_page"),
        DocumentInstance("ib", "Physician Statement", "Medical", [2], "type_change"),
    ]
    records = [
        _pkg_record(locators[0], instance_id="ia",
                    document_type="Disability Application", document_family="Pension"),
        _pkg_record(locators[1], instance_id="ia",
                    document_type="Disability Application", document_family="Pension"),
        _pkg_record(locators[2], instance_id="ib",
                    document_type="Physician Statement", document_family="Medical"),
    ]
    return locators, instances, records


def _manifest_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


# --------------------------------------------------------------------------- #
# AC1 — one PDF per instance, byte-preserved, page order matches the source
# --------------------------------------------------------------------------- #
def test_one_document_per_instance(tmp_path):
    blob = _make_pdf(tmp_path, ["a", "b", "c"])
    locators = list(iter_pages(blob))
    instances = [
        DocumentInstance("inst-a", "Disability Application", "Pension", [0, 1], "first_page"),
        DocumentInstance("inst-b", "Physician Statement", "Medical", [2], "type_change"),
    ]

    result = split_blob(instances, locators)

    assert isinstance(result, SplitResult)
    assert result.document_count == 2
    assert result.pages_written == 3
    assert not result.skipped_pages
    assert all(isinstance(d, SplitDocument) for d in result.documents)


def test_pages_are_byte_preserved_and_in_source_order(tmp_path):
    blob = _make_pdf(tmp_path, ["alpha", "bravo", "charlie"])
    locators = list(iter_pages(blob))
    instances = [DocumentInstance("i", "T", "F", [0, 1, 2], "first_page")]

    result = split_blob(instances, locators)
    doc = result.documents[0]

    # Page order matches the source order (AC1).
    assert _page_texts(doc.pdf_bytes) == ["alpha", "bravo", "charlie"]
    # Every output page's content stream is identical to the source page's — a
    # true byte-preserved copy, not a re-render.
    source = PdfReader(str(blob))
    out = PdfReader(io.BytesIO(doc.pdf_bytes))
    for src_page, out_page in zip(source.pages, out.pages):
        assert out_page.get_contents().get_data() == src_page.get_contents().get_data()


def test_source_page_numbers_recorded(tmp_path):
    blob = _make_pdf(tmp_path, ["a", "b", "c"])
    locators = list(iter_pages(blob))
    instances = [
        DocumentInstance("inst-a", "T", "F", [0, 1]),
        DocumentInstance("inst-b", "T", "F", [2]),
    ]

    docs = {d.instance_id: d for d in split_blob(instances, locators).documents}

    assert docs["inst-a"].source_page_numbers == [1, 2]
    assert docs["inst-b"].source_page_numbers == [3]


def test_every_source_page_written_exactly_once(tmp_path):
    blob = _make_pdf(tmp_path, [f"page {i}" for i in range(6)])
    locators = list(iter_pages(blob))
    instances = [
        DocumentInstance("a", "T", "F", [0, 1, 2]),
        DocumentInstance("b", "T", "F", [3, 4]),
        DocumentInstance("c", "T", "F", [5]),
    ]

    result = split_blob(instances, locators)
    written = sorted(n for d in result.documents for n in d.source_page_numbers)
    assert written == [1, 2, 3, 4, 5, 6]


# --------------------------------------------------------------------------- #
# §0.3 — pages are located via PageHandle.source_file_path (multi-source runs)
# --------------------------------------------------------------------------- #
def test_opens_the_correct_source_across_multiple_files(tmp_path):
    # Two separate source PDFs; the run's page order interleaves them and an
    # instance draws a page from each. Splitting must open the right file per page.
    blob_x = _make_pdf(tmp_path, ["x-one", "x-two"], name="x.pdf")
    blob_y = _make_pdf(tmp_path, ["y-one"], name="y.pdf")
    locators = list(iter_pages(blob_x)) + list(iter_pages(blob_y))  # indices 0,1,2

    instances = [
        DocumentInstance("mixed", "T", "F", [1, 2]),  # x page 2 + y page 1
    ]
    result = split_blob(instances, locators)

    doc = result.documents[0]
    assert _page_texts(doc.pdf_bytes) == ["x-two", "y-one"]
    # Provenance points at the actual source files, not one shared blob.
    assert [p.source_file_name for p in doc.pages] == ["x.pdf", "y.pdf"]


# --------------------------------------------------------------------------- #
# §0.5 — deterministic: same input -> identical checksums; metadata normalized
# --------------------------------------------------------------------------- #
def test_split_is_deterministic_identical_checksums(tmp_path):
    blob = _make_pdf(tmp_path, ["one", "two", "three"])
    locators = list(iter_pages(blob))
    instances = [
        DocumentInstance("a", "T", "F", [0, 1]),
        DocumentInstance("b", "T", "F", [2]),
    ]

    first = {d.instance_id: hashlib.sha256(d.pdf_bytes).hexdigest()
             for d in split_blob(instances, locators).documents}
    second = {d.instance_id: hashlib.sha256(d.pdf_bytes).hexdigest()
              for d in split_blob(instances, locators).documents}

    assert first == second


def test_written_metadata_is_normalized(tmp_path):
    # A source carrying volatile metadata (producer + dates) must not leak into the
    # output — the written PDF gets normalized metadata with no creation/mod dates.
    src = PdfWriter()
    for _ in range(1):
        part = _valid_text_pdf(tmp_path / "p.pdf", "content")
        for page in PdfReader(str(part)).pages:
            src.add_page(page)
    src.add_metadata(
        {"/Producer": "AcmeScanner", "/CreationDate": "D:20200101000000Z",
         "/ModDate": "D:20200101000000Z"}
    )
    blob = tmp_path / "meta.pdf"
    with open(blob, "wb") as fh:
        src.write(fh)

    locators = list(iter_pages(blob))
    result = split_blob([DocumentInstance("i", "T", "F", [0])], locators)

    meta = PdfReader(io.BytesIO(result.documents[0].pdf_bytes)).metadata
    assert "/CreationDate" not in meta
    assert "/ModDate" not in meta
    assert meta.get("/Producer") == "DocSort"


def test_instances_are_written_in_stable_order(tmp_path):
    # Instances presented out of source order still write in a stable order keyed
    # on (source_file_id, first source_page_number) — a precondition for AC5.
    blob = _make_pdf(tmp_path, ["p1", "p2", "p3"])
    locators = list(iter_pages(blob))
    presented = [
        DocumentInstance("late", "T", "F", [2]),
        DocumentInstance("early", "T", "F", [0, 1]),
    ]

    order = [d.instance_id for d in split_blob(presented, locators).documents]
    assert order == ["early", "late"]


# --------------------------------------------------------------------------- #
# Fault tolerance — nothing is silently lost
# --------------------------------------------------------------------------- #
def test_out_of_range_page_index_is_skipped_not_crashed(tmp_path):
    blob = _make_pdf(tmp_path, ["only one page"])
    locators = list(iter_pages(blob))
    instances = [DocumentInstance("i", "T", "F", [0, 5])]  # index 5 beyond the run

    result = split_blob(instances, locators)

    assert result.pages_written == 1
    assert len(result.skipped_pages) == 1
    assert result.skipped_pages[0].page_index == 5


def test_out_of_range_source_page_number_is_skipped(tmp_path):
    blob = _make_pdf(tmp_path, ["one page"])
    locators = [
        PageHandle("fid", "one.pdf", 1, str(blob)),
        PageHandle("fid", "one.pdf", 99, str(blob)),  # no page 99 in the source
    ]
    instances = [DocumentInstance("i", "T", "F", [0, 1])]

    result = split_blob(instances, locators)

    assert result.pages_written == 1
    assert result.skipped_pages[0].source_page_number == 99


def test_unreadable_source_records_pages_and_continues(tmp_path):
    good = _make_pdf(tmp_path, ["good page"], name="good.pdf")
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"%PDF-1.7 not actually a pdf")
    locators = list(iter_pages(good)) + [PageHandle("bad", "bad.pdf", 1, str(bad))]
    instances = [
        DocumentInstance("ok", "T", "F", [0]),
        DocumentInstance("broken", "T", "F", [1]),
    ]

    result = split_blob(instances, locators)

    # The good instance is produced; the broken source's page is recorded, not fatal.
    assert result.document_count == 1
    assert result.documents[0].instance_id == "ok"
    assert any("unreadable" in s.reason for s in result.skipped_pages)


def test_instance_with_no_writable_pages_produces_no_document(tmp_path):
    blob = _make_pdf(tmp_path, ["one page"])
    locators = list(iter_pages(blob))
    instances = [DocumentInstance("ghost", "T", "F", [99])]

    result = split_blob(instances, locators)

    assert result.document_count == 0
    assert result.skipped_pages


def test_empty_instances_yields_empty_result(tmp_path):
    blob = _make_pdf(tmp_path, ["a"])
    locators = list(iter_pages(blob))

    result = split_blob([], locators)

    assert result.document_count == 0
    assert result.pages_written == 0
    assert not result.skipped_pages


def test_direct_splitter_matches_entry_point(tmp_path):
    blob = _make_pdf(tmp_path, ["a", "b"])
    locators = list(iter_pages(blob))
    instances = [DocumentInstance("i", "T", "F", [0, 1])]

    via_class = BlobSplitter().split(instances, locators)
    via_func = split_blob(instances, locators)

    assert [d.pdf_bytes for d in via_class.documents] == [d.pdf_bytes for d in via_func.documents]


# --------------------------------------------------------------------------- #
# T2 / AC2 — separator/blank pages dropped per config, every drop recorded
# --------------------------------------------------------------------------- #
def test_separator_page_dropped_from_output_and_recorded(tmp_path):
    # A 3-page run where the middle page is a separator; it must not appear in the
    # output document, and the drop must be recorded (AC2).
    blob = _make_pdf(tmp_path, ["content one", "SEPARATOR", "content two"])
    locators = list(iter_pages(blob))
    records = [
        _record_for(locators[0]),
        _record_for(locators[1], exception_reason=ExceptionReason.SEPARATOR),
        _record_for(locators[2]),
    ]
    instances = [DocumentInstance("i", "T", "F", [0, 1, 2])]

    result = split_blob(instances, locators, records)

    doc = result.documents[0]
    assert _page_texts(doc.pdf_bytes) == ["content one", "content two"]  # separator gone
    assert doc.source_page_numbers == [1, 3]
    assert result.pages_dropped == 1
    drop = result.dropped_pages[0]
    assert isinstance(drop, DroppedPage)
    assert drop.reason == "separator"
    assert (drop.source_page_number, drop.page_index) == (2, 1)


def test_blank_page_dropped_and_reason_recorded(tmp_path):
    blob = _make_pdf(tmp_path, ["real", "blank-ish"])
    locators = list(iter_pages(blob))
    records = [
        _record_for(locators[0]),
        _record_for(locators[1], exception_reason=ExceptionReason.BLANK),
    ]
    instances = [DocumentInstance("i", "T", "F", [0, 1])]

    result = split_blob(instances, locators, records)

    assert result.documents[0].source_page_numbers == [1]
    assert [d.reason for d in result.dropped_pages] == ["blank"]


def test_non_separator_exception_is_not_dropped(tmp_path):
    # Only blank/separator drop; other exception reasons (e.g. unreadable) stay.
    blob = _make_pdf(tmp_path, ["kept a", "kept b"])
    locators = list(iter_pages(blob))
    records = [
        _record_for(locators[0], exception_reason=ExceptionReason.UNREADABLE),
        _record_for(locators[1], exception_reason=ExceptionReason.LOW_CONFIDENCE),
    ]
    instances = [DocumentInstance("i", "T", "F", [0, 1])]

    result = split_blob(instances, locators, records)

    assert result.documents[0].source_page_numbers == [1, 2]
    assert not result.dropped_pages


def test_drop_separators_false_keeps_separator_pages(tmp_path):
    blob = _make_pdf(tmp_path, ["content", "SEPARATOR"])
    locators = list(iter_pages(blob))
    records = [
        _record_for(locators[0]),
        _record_for(locators[1], exception_reason=ExceptionReason.SEPARATOR),
    ]
    instances = [DocumentInstance("i", "T", "F", [0, 1])]

    result = split_blob(
        instances, locators, records, config=DeliveryConfig(drop_separators=False)
    )

    assert result.documents[0].source_page_numbers == [1, 2]  # nothing dropped
    assert not result.dropped_pages


def test_no_records_means_no_drops(tmp_path):
    # Without records the split cannot know a page is a separator -> T1 behaviour.
    blob = _make_pdf(tmp_path, ["a", "b"])
    locators = list(iter_pages(blob))
    instances = [DocumentInstance("i", "T", "F", [0, 1])]

    result = split_blob(instances, locators)  # no records

    assert result.pages_written == 2
    assert not result.dropped_pages


def test_pure_separator_instance_produces_no_document_but_records_drop(tmp_path):
    # A separator page segments into its own instance upstream; dropping it yields
    # no document for that instance, and the drop is still recorded (not a fault).
    blob = _make_pdf(tmp_path, ["content", "SEPARATOR"])
    locators = list(iter_pages(blob))
    records = [
        _record_for(locators[0]),
        _record_for(locators[1], exception_reason=ExceptionReason.SEPARATOR),
    ]
    instances = [
        DocumentInstance("doc", "T", "F", [0], "first_page"),
        DocumentInstance("sep", "Separator", "Exception Classes", [1], "separator_page"),
    ]

    result = split_blob(instances, locators, records)

    assert [d.instance_id for d in result.documents] == ["doc"]  # separator instance gone
    assert result.pages_dropped == 1
    assert result.dropped_pages[0].instance_id == "sep"
    assert not result.skipped_pages  # an intentional drop is not a fault


def test_drop_is_deterministic(tmp_path):
    blob = _make_pdf(tmp_path, ["one", "SEPARATOR", "two"])
    locators = list(iter_pages(blob))
    records = [
        _record_for(locators[0]),
        _record_for(locators[1], exception_reason=ExceptionReason.SEPARATOR),
        _record_for(locators[2]),
    ]
    instances = [DocumentInstance("i", "T", "F", [0, 1, 2])]

    first = split_blob(instances, locators, records).documents[0].pdf_bytes
    second = split_blob(instances, locators, records).documents[0].pdf_bytes
    assert hashlib.sha256(first).hexdigest() == hashlib.sha256(second).hexdigest()


# --------------------------------------------------------------------------- #
# T3 / AC3 — needs_review instances held back (or shipped flagged), never as final
# --------------------------------------------------------------------------- #
def test_needs_review_instance_held_by_default(tmp_path):
    # Default policy is "hold": an unresolved instance is kept OUT of the package.
    blob = _make_pdf(tmp_path, ["needs a look"])
    locators = list(iter_pages(blob))
    records = [_record_for(locators[0], review_status=ReviewStatus.NEEDS_REVIEW)]
    instances = [DocumentInstance("i", "T", "F", [0])]

    result = split_blob(instances, locators, records)

    assert result.documents == []           # not shipped
    assert result.held_count == 1           # held instead
    assert result.pages_held == 1
    assert result.held_documents[0].instance_id == "i"
    assert result.held_documents[0].needs_review is True


def test_resolved_instance_ships_normally(tmp_path):
    blob = _make_pdf(tmp_path, ["approved"])
    locators = list(iter_pages(blob))
    records = [_record_for(locators[0], review_status=ReviewStatus.AUTO_APPROVED)]
    instances = [DocumentInstance("i", "T", "F", [0])]

    result = split_blob(instances, locators, records)

    assert result.document_count == 1
    assert not result.held_documents
    assert result.documents[0].needs_review is False


def test_include_flagged_ships_but_flags(tmp_path):
    blob = _make_pdf(tmp_path, ["needs a look"])
    locators = list(iter_pages(blob))
    records = [_record_for(locators[0], review_status=ReviewStatus.NEEDS_REVIEW)]
    instances = [DocumentInstance("i", "T", "F", [0])]

    result = split_blob(
        instances, locators, records,
        config=DeliveryConfig(needs_review_policy="include_flagged"),
    )

    assert result.held_documents == []           # not held
    assert result.document_count == 1            # shipped ...
    assert result.documents[0].needs_review is True  # ... but flagged (not "resolved")


def test_one_needs_review_page_holds_whole_document(tmp_path):
    # A document ships whole; a single unresolved page marks the whole instance.
    blob = _make_pdf(tmp_path, ["p1 ok", "p2 needs review", "p3 ok"])
    locators = list(iter_pages(blob))
    records = [
        _record_for(locators[0], review_status=ReviewStatus.AUTO_APPROVED),
        _record_for(locators[1], review_status=ReviewStatus.NEEDS_REVIEW),
        _record_for(locators[2], review_status=ReviewStatus.AUTO_APPROVED),
    ]
    instances = [DocumentInstance("i", "T", "F", [0, 1, 2])]

    result = split_blob(instances, locators, records)

    assert result.documents == []
    assert result.held_count == 1
    assert result.held_documents[0].page_count == 3  # the whole document is held


def test_hold_does_not_affect_other_instances(tmp_path):
    blob = _make_pdf(tmp_path, ["doc a ok", "doc b review"])
    locators = list(iter_pages(blob))
    records = [
        _record_for(locators[0], review_status=ReviewStatus.AUTO_APPROVED),
        _record_for(locators[1], review_status=ReviewStatus.NEEDS_REVIEW),
    ]
    instances = [
        DocumentInstance("a", "T", "F", [0]),
        DocumentInstance("b", "T", "F", [1]),
    ]

    result = split_blob(instances, locators, records)

    assert [d.instance_id for d in result.documents] == ["a"]
    assert [d.instance_id for d in result.held_documents] == ["b"]


def test_dropped_separator_does_not_trigger_hold(tmp_path):
    # A page that is BOTH a separator (dropped) AND needs_review must not hold its
    # instance: the drop wins, so the page is not among the written pages checked.
    blob = _make_pdf(tmp_path, ["real content", "SEPARATOR"])
    locators = list(iter_pages(blob))
    records = [
        _record_for(locators[0], review_status=ReviewStatus.AUTO_APPROVED),
        _record_for(
            locators[1],
            exception_reason=ExceptionReason.SEPARATOR,
            review_status=ReviewStatus.NEEDS_REVIEW,
        ),
    ]
    instances = [DocumentInstance("i", "T", "F", [0, 1])]

    result = split_blob(instances, locators, records)

    assert result.document_count == 1               # shipped, not held
    assert not result.held_documents
    assert result.documents[0].needs_review is False
    assert result.documents[0].source_page_numbers == [1]  # separator dropped
    assert result.pages_dropped == 1


def test_no_records_holds_nothing(tmp_path):
    blob = _make_pdf(tmp_path, ["a", "b"])
    locators = list(iter_pages(blob))
    instances = [DocumentInstance("i", "T", "F", [0, 1])]

    result = split_blob(instances, locators)  # no records

    assert result.document_count == 1
    assert not result.held_documents


def test_held_documents_are_deterministic(tmp_path):
    blob = _make_pdf(tmp_path, ["review me"])
    locators = list(iter_pages(blob))
    records = [_record_for(locators[0], review_status=ReviewStatus.NEEDS_REVIEW)]
    instances = [DocumentInstance("i", "T", "F", [0])]

    a = split_blob(instances, locators, records).held_documents[0].pdf_bytes
    b = split_blob(instances, locators, records).held_documents[0].pdf_bytes
    assert hashlib.sha256(a).hexdigest() == hashlib.sha256(b).hexdigest()


# --------------------------------------------------------------------------- #
# T4 / AC4 — naming: template + null placeholder + sanitization + collisions
# --------------------------------------------------------------------------- #
def test_naming_renders_full_template_from_record_fields():
    path = resolve_output_path(_naming_record(), _TEMPLATE, taken=set())
    assert path == "Pension/W-4P/2024-03-09_FPF 185_abc123.pdf"


def test_naming_template_slashes_are_folders():
    path = resolve_output_path(_naming_record(), _TEMPLATE, taken=set())
    parts = path.split("/")
    assert parts[0] == "Pension"        # {family} folder
    assert parts[1] == "W-4P"           # {type} folder
    assert parts[2].endswith(".pdf")    # filename


def test_naming_date_renders_iso_yyyy_mm_dd():
    rec = _naming_record(document_date=date(2023, 1, 5))
    path = resolve_output_path(rec, _TEMPLATE, taken=set())
    assert "2023-01-05" in path


def test_naming_null_fields_use_placeholder_not_none():
    rec = _naming_record(document_date=None, form_code=None)
    path = resolve_output_path(rec, _TEMPLATE, taken=set())
    # Null document_date and form_code both render the placeholder, never "None".
    assert path == "Pension/W-4P/NA_NA_abc123.pdf"
    assert "None" not in path


def test_naming_custom_null_placeholder():
    rec = _naming_record(form_code=None)
    path = resolve_output_path(rec, _TEMPLATE, taken=set(), null_placeholder="MISSING")
    assert "MISSING" in path


def test_naming_sanitizes_illegal_characters():
    # Illegal filename characters in a field value are replaced; the value cannot
    # inject a spurious folder separator.
    rec = _naming_record(document_type='A/B:C*?"D')
    path = resolve_output_path(rec, _TEMPLATE, taken=set())
    type_segment = path.split("/")[1]
    assert type_segment == "A_B_C___D"
    assert path.count("/") == 2  # only the template's two separators


def test_naming_custom_sanitize_replacement():
    rec = _naming_record(document_type="A/B")
    path = resolve_output_path(rec, _TEMPLATE, taken=set(), sanitize_replacement="-")
    assert path.split("/")[1] == "A-B"


def test_naming_whitespace_only_field_falls_back_to_placeholder():
    # A field that collapses to empty after sanitising must not produce an empty
    # path segment (§0.7) — it uses the placeholder instead.
    rec = _naming_record(form_code="   ")
    path = resolve_output_path(rec, _TEMPLATE, taken=set())
    assert "NA" in path
    assert "__" not in path.split("/")[-1].replace("_abc123", "")  # no empty segment


def test_naming_collision_appends_deterministic_suffix():
    taken: set[str] = set()
    rec = _naming_record()
    first = resolve_output_path(rec, _TEMPLATE, taken=taken)
    second = resolve_output_path(rec, _TEMPLATE, taken=taken)
    third = resolve_output_path(rec, _TEMPLATE, taken=taken)

    assert first == "Pension/W-4P/2024-03-09_FPF 185_abc123.pdf"
    assert second == "Pension/W-4P/2024-03-09_FPF 185_abc123-2.pdf"
    assert third == "Pension/W-4P/2024-03-09_FPF 185_abc123-3.pdf"
    assert taken == {first, second, third}  # taken is updated as names are assigned


def test_naming_is_deterministic_across_runs():
    def run() -> list[str]:
        taken: set[str] = set()
        return [resolve_output_path(_naming_record(), _TEMPLATE, taken=taken) for _ in range(3)]

    assert run() == run()


def test_naming_accepts_record_field_name_aliases():
    template = "{document_family}/{document_type}/{document_instance_id}.pdf"
    path = resolve_output_path(_naming_record(), template, taken=set())
    assert path == "Pension/W-4P/abc123.pdf"


def test_naming_unknown_placeholder_raises():
    with pytest.raises(ValueError, match="unknown placeholder"):
        resolve_output_path(_naming_record(), "{nope}.pdf", taken=set())


# --------------------------------------------------------------------------- #
# T5 / AC5 — package builder: folder tree/zip + manifest.csv/.jsonl + SHA-256
# --------------------------------------------------------------------------- #
def test_package_writes_folder_tree_at_convention_paths(tmp_path):
    locators, instances, records = _two_doc_scenario(tmp_path)
    result = build_package(records, instances, locators, tmp_path / "pkg")

    assert isinstance(result, PackageResult)
    assert result.document_count == 2
    a = tmp_path / "pkg" / "Pension" / "Disability Application" / "2024-03-09_FPF 185_ia.pdf"
    b = tmp_path / "pkg" / "Medical" / "Physician Statement" / "2024-03-09_FPF 185_ib.pdf"
    assert a.is_file() and b.is_file()
    # Byte-preserved: total output pages == source pages.
    assert len(PdfReader(str(a)).pages) == 2
    assert len(PdfReader(str(b)).pages) == 1


def test_package_writes_both_manifests(tmp_path):
    locators, instances, records = _two_doc_scenario(tmp_path)
    result = build_package(records, instances, locators, tmp_path / "pkg")

    assert (tmp_path / "pkg" / MANIFEST_CSV).is_file()
    assert (tmp_path / "pkg" / MANIFEST_JSONL).is_file()
    assert result.manifest_csv.name == MANIFEST_CSV
    assert result.manifest_jsonl.name == MANIFEST_JSONL


def test_manifest_has_sha256_matching_written_pdf(tmp_path):
    locators, instances, records = _two_doc_scenario(tmp_path)
    result = build_package(records, instances, locators, tmp_path / "pkg")

    rows = {r["output_path"]: r for r in _manifest_rows(tmp_path / "pkg" / MANIFEST_JSONL)
            if r["kind"] == "document"}
    for rel_path, row in rows.items():
        on_disk = (tmp_path / "pkg").joinpath(*rel_path.split("/")).read_bytes()
        assert row["sha256"] == hashlib.sha256(on_disk).hexdigest()
        assert result.checksums[rel_path] == row["sha256"]


def test_manifest_links_output_to_source_pages_and_records(tmp_path):
    locators, instances, records = _two_doc_scenario(tmp_path)
    build_package(records, instances, locators, tmp_path / "pkg")

    rows = {r["instance_id"]: r for r in _manifest_rows(tmp_path / "pkg" / MANIFEST_JSONL)}
    ia = rows["ia"]
    assert ia["kind"] == "document"
    assert [p["source_page_number"] for p in ia["source_pages"]] == [1, 2]
    assert ia["page_ids"] == [
        f"{locators[0].source_file_id}#p1",
        f"{locators[1].source_file_id}#p2",
    ]
    assert ia["document_type"] == "Disability Application"
    assert ia["page_count"] == 2


def test_manifest_csv_and_jsonl_agree_on_documents(tmp_path):
    locators, instances, records = _two_doc_scenario(tmp_path)
    build_package(records, instances, locators, tmp_path / "pkg")

    import csv as _csv

    with (tmp_path / "pkg" / MANIFEST_CSV).open(encoding="utf-8", newline="") as fh:
        csv_rows = list(_csv.DictReader(fh))
    jsonl_rows = _manifest_rows(tmp_path / "pkg" / MANIFEST_JSONL)
    assert len(csv_rows) == len(jsonl_rows) == 2
    # SHA-256 and output_path round-trip identically between the two manifests.
    assert {r["output_path"]: r["sha256"] for r in csv_rows} == {
        r["output_path"]: r["sha256"] for r in jsonl_rows
    }


def test_package_manifest_run_timestamp_is_frozen(tmp_path):
    locators, instances, records = _two_doc_scenario(tmp_path)
    build_package(records, instances, locators, tmp_path / "pkg", run_timestamp=_FROZEN_TS)
    rows = _manifest_rows(tmp_path / "pkg" / MANIFEST_JSONL)
    assert all(r["run_timestamp"] == _FROZEN_TS.isoformat() for r in rows)


def test_package_is_idempotent_identical_checksums_and_manifests(tmp_path):
    locators, instances, records = _two_doc_scenario(tmp_path)
    r1 = build_package(records, instances, locators, tmp_path / "p1", run_timestamp=_FROZEN_TS)
    r2 = build_package(records, instances, locators, tmp_path / "p2", run_timestamp=_FROZEN_TS)

    assert r1.checksums == r2.checksums
    assert (tmp_path / "p1" / MANIFEST_CSV).read_bytes() == (tmp_path / "p2" / MANIFEST_CSV).read_bytes()
    assert (tmp_path / "p1" / MANIFEST_JSONL).read_bytes() == (tmp_path / "p2" / MANIFEST_JSONL).read_bytes()


def test_package_zip_format_is_deterministic(tmp_path):
    locators, instances, records = _two_doc_scenario(tmp_path)
    cfg = DeliveryConfig(package_format="zip")
    r1 = build_package(records, instances, locators, tmp_path / "z1", config=cfg, run_timestamp=_FROZEN_TS)
    r2 = build_package(records, instances, locators, tmp_path / "z2", config=cfg, run_timestamp=_FROZEN_TS)

    assert r1.zip_path is not None and r1.zip_path.is_file()
    assert r1.zip_path.read_bytes() == r2.zip_path.read_bytes()  # reproducible archive
    with zipfile.ZipFile(r1.zip_path) as zf:
        names = zf.namelist()
        assert len(names) == 2
        total = sum(len(PdfReader(io.BytesIO(zf.read(n))).pages) for n in names)
    assert total == 3  # every source page preserved in the archive


def test_package_records_dropped_separator_in_manifest(tmp_path):
    blob = _make_pdf(tmp_path, ["content", "SEPARATOR"])
    locators = list(iter_pages(blob))
    instances = [DocumentInstance("i", "T", "F", [0, 1])]
    records = [
        _pkg_record(locators[0], instance_id="i"),
        _pkg_record(locators[1], instance_id="i", exception_reason=ExceptionReason.SEPARATOR),
    ]

    build_package(records, instances, locators, tmp_path / "pkg")

    rows = _manifest_rows(tmp_path / "pkg" / MANIFEST_JSONL)
    dropped = [r for r in rows if r["kind"] == "dropped_page"]
    assert len(dropped) == 1
    assert dropped[0]["reason"] == "separator"
    assert dropped[0]["source_pages"][0]["source_page_number"] == 2


def test_package_records_held_document_and_keeps_it_out_of_tree(tmp_path):
    blob = _make_pdf(tmp_path, ["needs review"])
    locators = list(iter_pages(blob))
    instances = [DocumentInstance("i", "Physician Statement", "Medical", [0])]
    records = [_pkg_record(locators[0], instance_id="i", review_status=ReviewStatus.NEEDS_REVIEW)]

    result = build_package(records, instances, locators, tmp_path / "pkg")

    assert result.document_count == 0            # nothing shipped
    assert not list((tmp_path / "pkg").rglob("*.pdf"))  # held out of the tree
    rows = _manifest_rows(tmp_path / "pkg" / MANIFEST_JSONL)
    held = [r for r in rows if r["kind"] == "held_document"]
    assert len(held) == 1
    assert held[0]["instance_id"] == "i"
    assert held[0]["needs_review"] is True


def test_package_include_flagged_ships_and_flags_in_manifest(tmp_path):
    blob = _make_pdf(tmp_path, ["needs review"])
    locators = list(iter_pages(blob))
    instances = [DocumentInstance("i", "Physician Statement", "Medical", [0])]
    records = [_pkg_record(locators[0], instance_id="i", review_status=ReviewStatus.NEEDS_REVIEW)]

    result = build_package(
        records, instances, locators, tmp_path / "pkg",
        config=DeliveryConfig(needs_review_policy="include_flagged"),
    )

    assert result.document_count == 1
    doc_rows = [r for r in _manifest_rows(tmp_path / "pkg" / MANIFEST_JSONL) if r["kind"] == "document"]
    assert doc_rows[0]["needs_review"] is True
    assert doc_rows[0]["reason"] == "needs_review"


def test_package_collision_produces_distinct_files(tmp_path):
    # Two instances that render to the same convention path get distinct outputs.
    blob = _make_pdf(tmp_path, ["one", "two"])
    locators = list(iter_pages(blob))
    instances = [
        DocumentInstance("i1", "Physician Statement", "Medical", [0]),
        DocumentInstance("i2", "Physician Statement", "Medical", [1]),
    ]
    # Same instance_id string in the template field forces a name collision.
    records = [
        _pkg_record(locators[0], instance_id="i1"),
        _pkg_record(locators[1], instance_id="i2"),
    ]
    # Override the template so it does NOT include the (unique) instance id.
    cfg = DeliveryConfig(naming_template="{family}/{type}/{document_date}_{form_code}.pdf")
    result = build_package(records, instances, locators, tmp_path / "pkg", config=cfg)

    written = sorted(p.relative_to(tmp_path / "pkg").as_posix()
                     for p in (tmp_path / "pkg").rglob("*.pdf"))
    assert written == [
        "Medical/Physician Statement/2024-03-09_FPF 185-2.pdf",
        "Medical/Physician Statement/2024-03-09_FPF 185.pdf",
    ]
    assert result.document_count == 2


# --------------------------------------------------------------------------- #
# T5 — instance reconstruction + the `docsort package` (from-run) path
# --------------------------------------------------------------------------- #
def test_instances_from_records_reconstructs_grouping(tmp_path):
    blob = _make_pdf(tmp_path, ["a", "b", "c"])
    locators = list(iter_pages(blob))
    records = [
        _pkg_record(locators[0], instance_id="ia", document_type="X", document_family="Fx"),
        _pkg_record(locators[1], instance_id="ia", document_type="X", document_family="Fx"),
        _pkg_record(locators[2], instance_id="ib", document_type="Y", document_family="Fy"),
    ]

    instances = instances_from_records(records)
    assert [(i.instance_id, i.page_indices) for i in instances] == [
        ("ia", [0, 1]),
        ("ib", [2]),
    ]
    assert instances[1].document_type == "Y"


def _write_run_output(tmp_path, page_texts, *, instance_id="i"):
    """Create a source dir + a run output dir with an aligned page_records.jsonl."""
    built = _make_pdf(tmp_path, page_texts, name="doc.pdf")
    src = tmp_path / "src"
    src.mkdir()
    shutil.copy(built, src / "doc.pdf")
    locators = list(iter_pages(src / "doc.pdf"))
    records = [_pkg_record(loc, instance_id=instance_id) for loc in locators]
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    JSONLExporter().export(records, out_dir / "page_records.jsonl")
    return src, out_dir, records


def test_build_package_from_run_reingests_and_builds(tmp_path):
    src, out_dir, _records = _write_run_output(tmp_path, ["a", "b"])

    result = build_package_from_run(src, out_dir)

    assert result.output_dir == out_dir / "package"
    assert result.document_count == 1
    assert (out_dir / "package" / MANIFEST_JSONL).is_file()
    # The one instance's two pages are byte-preserved in the single output PDF.
    pdfs = list((out_dir / "package").rglob("*.pdf"))
    assert len(pdfs) == 1
    assert len(PdfReader(str(pdfs[0])).pages) == 2


def test_build_package_from_run_is_idempotent(tmp_path):
    src, out_dir, _records = _write_run_output(tmp_path, ["a", "b"])
    first = build_package_from_run(src, out_dir, package_dir=tmp_path / "p1")
    second = build_package_from_run(src, out_dir, package_dir=tmp_path / "p2")
    assert first.checksums == second.checksums
    assert (tmp_path / "p1" / MANIFEST_JSONL).read_bytes() == (tmp_path / "p2" / MANIFEST_JSONL).read_bytes()


def test_build_package_from_run_rejects_mismatched_input(tmp_path):
    _src, out_dir, _records = _write_run_output(tmp_path, ["a", "b"])
    # A different source folder whose page count does not match the run's records.
    other = tmp_path / "other"
    other.mkdir()
    built = _make_pdf(tmp_path, ["x", "y", "z"], name="other.pdf")
    shutil.copy(built, other / "other.pdf")

    with pytest.raises(ValueError, match="does not match"):
        build_package_from_run(other, out_dir)


def test_cli_package_builds_from_run(tmp_path, capsys):
    from backend.cli import main

    src, out_dir, _records = _write_run_output(tmp_path, ["a", "b"])
    rc = main(["package", "--input", str(src), "--output", str(out_dir), "--log-level", "ERROR"])

    assert rc == 0
    out = capsys.readouterr().out
    assert "manifest" in out
    assert (out_dir / "package" / MANIFEST_CSV).is_file()


def test_cli_package_missing_records_returns_error(tmp_path, capsys):
    from backend.cli import main

    src = tmp_path / "src"
    src.mkdir()
    built = _make_pdf(tmp_path, ["a"], name="doc.pdf")
    shutil.copy(built, src / "doc.pdf")
    empty_out = tmp_path / "empty"
    empty_out.mkdir()

    rc = main(["package", "--input", str(src), "--output", str(empty_out)])
    assert rc == 1
    assert "error:" in capsys.readouterr().err


# --------------------------------------------------------------------------- #
# T6 / AC6 — reconciliation: pages-in == out + dropped + held, or raise loudly
# --------------------------------------------------------------------------- #
def _ghost_page(locator: PageHandle, page_number: int) -> PageHandle:
    """A locator pointing at a source page that does not exist (a 'removed' page)."""
    return PageHandle(
        locator.source_file_id, locator.source_file_name, page_number,
        locator.source_file_path,
    )


def test_reconcile_ok_when_every_page_accounted(tmp_path):
    locators, instances, records = _two_doc_scenario(tmp_path)
    split = split_blob(instances, locators, records)

    report = reconcile(records, split)
    assert isinstance(report, ReconciliationReport)
    assert report.ok
    assert report.pages_in == 3
    assert report.pages_out == 3
    assert report.remainder == 0


def test_reconcile_equation_accounts_for_dropped_and_held(tmp_path):
    blob = _make_pdf(tmp_path, ["content", "SEPARATOR", "needs review"])
    locators = list(iter_pages(blob))
    instances = [
        DocumentInstance("doc", "T", "F", [0]),
        DocumentInstance("sep", "Separator", "Exception Classes", [1]),
        DocumentInstance("hold", "T", "F", [2]),
    ]
    records = [
        _pkg_record(locators[0], instance_id="doc"),
        _pkg_record(locators[1], instance_id="sep", exception_reason=ExceptionReason.SEPARATOR),
        _pkg_record(locators[2], instance_id="hold", review_status=ReviewStatus.NEEDS_REVIEW),
    ]

    report = reconcile(records, split_blob(instances, locators, records))
    assert (report.pages_in, report.pages_out, report.dropped, report.held) == (3, 1, 1, 1)
    assert report.remainder == 0 and report.ok


def test_reconcile_raises_loudly_on_a_lost_page(tmp_path):
    # A source page that cannot be copied (removed/corrupt) is skipped by the split,
    # leaving a remainder — reconciliation must fail loudly (AC6 / the T7 scenario).
    blob = _make_pdf(tmp_path, ["only page"])
    locators = list(iter_pages(blob))
    locators.append(_ghost_page(locators[0], 2))  # page 2 does not exist
    instances = [DocumentInstance("i", "T", "F", [0, 1])]
    records = [
        _pkg_record(locators[0], instance_id="i"),
        _pkg_record(locators[1], instance_id="i"),
    ]
    split = split_blob(instances, locators, records)

    report = reconcile_report(records, split)
    assert not report.ok
    assert report.remainder == 1
    assert report.skipped == 1
    assert report.missing == [f"{locators[1].source_file_id}#p2"]

    with pytest.raises(ReconciliationError, match="Reconciliation: FAILED") as exc:
        reconcile(records, split)
    assert exc.value.report is report or exc.value.report.remainder == 1


def test_reconcile_detects_a_page_filed_twice(tmp_path):
    # Two instances referencing the same page -> the page is filed twice ("invented").
    blob = _make_pdf(tmp_path, ["p"])
    locators = list(iter_pages(blob))
    instances = [
        DocumentInstance("a", "T", "F", [0]),
        DocumentInstance("b", "T", "F", [0]),
    ]
    records = [_pkg_record(locators[0], instance_id="a")]
    split = split_blob(instances, locators, records)

    report = reconcile_report(records, split)
    assert not report.ok
    assert report.duplicated == [f"{locators[0].source_file_id}#p1"]
    assert report.remainder == -1
    with pytest.raises(ReconciliationError):
        reconcile(records, split)


def test_build_package_fails_loudly_and_writes_nothing_on_mismatch(tmp_path):
    blob = _make_pdf(tmp_path, ["only page"])
    locators = list(iter_pages(blob))
    locators.append(_ghost_page(locators[0], 2))
    instances = [DocumentInstance("i", "T", "F", [0, 1])]
    records = [
        _pkg_record(locators[0], instance_id="i"),
        _pkg_record(locators[1], instance_id="i"),
    ]
    pkg = tmp_path / "pkg"

    with pytest.raises(ReconciliationError):
        build_package(records, instances, locators, pkg)

    # Nothing shipped: no manifest, no reconciliation.json, no output PDFs.
    assert not (pkg / MANIFEST_CSV).exists()
    assert not (pkg / RECONCILIATION_JSON).exists()
    assert not list(pkg.rglob("*.pdf"))


def test_build_package_writes_reconciliation_proof_on_success(tmp_path):
    locators, instances, records = _two_doc_scenario(tmp_path)
    result = build_package(records, instances, locators, tmp_path / "pkg")

    assert result.reconciliation is not None and result.reconciliation.ok
    proof = tmp_path / "pkg" / RECONCILIATION_JSON
    assert proof.is_file()
    data = json.loads(proof.read_text(encoding="utf-8"))
    assert data["ok"] is True
    assert data["pages_in"] == data["pages_out"] == 3
    assert data["remainder"] == 0


# --------------------------------------------------------------------------- #
# T7 — §3 contract completeness: collision logging, corrupt-page failure, e2e
# --------------------------------------------------------------------------- #
def test_naming_collision_is_logged(caplog):
    # AC4: collisions are resolved deterministically AND logged.
    taken: set[str] = set()
    rec = _naming_record()
    resolve_output_path(rec, _TEMPLATE, taken=taken)  # first: no collision, no log
    with caplog.at_level(logging.INFO, logger="backend.delivery.naming"):
        resolve_output_path(rec, _TEMPLATE, taken=taken)  # second: collision -> logged
    assert any("collision" in r.message and "resolved" in r.message for r in caplog.records)


def test_build_package_fails_loudly_on_a_corrupt_source_page(tmp_path):
    # AC6 / the T7 "corrupts a page" scenario: a corrupt source PDF cannot be copied,
    # so its page is unaccounted for and the build fails loudly rather than shipping.
    good = _make_pdf(tmp_path, ["real content"], name="good.pdf")
    corrupt = tmp_path / "bad.pdf"
    corrupt.write_bytes(b"%PDF-1.7 this is not a valid pdf")
    locators = list(iter_pages(good)) + [
        PageHandle("badid", "bad.pdf", 1, str(corrupt)),
    ]
    instances = [DocumentInstance("i", "T", "F", [0, 1])]
    records = [
        _pkg_record(locators[0], instance_id="i"),
        _pkg_record(locators[1], instance_id="i"),
    ]
    pkg = tmp_path / "pkg"

    with pytest.raises(ReconciliationError) as exc:
        build_package(records, instances, locators, pkg)

    assert exc.value.report.skipped == 1
    assert exc.value.report.missing == ["badid#p1"]
    # Nothing shipped on a corrupt page.
    assert not (pkg / MANIFEST_CSV).exists()
    assert not list(pkg.rglob("*.pdf"))


def _blob_into(dir_: Path, tmp_path: Path, texts: list[str], name: str) -> Path:
    """Place ONLY the finished blob (no scratch part files) into ``dir_``."""
    built = _make_pdf(tmp_path, texts, name=name)
    dest = dir_ / name
    shutil.copy(built, dest)
    return dest


def test_end_to_end_delivery_contract_through_real_pipeline(tmp_path):
    # The full contract, from a REAL pipeline run to a packaged, reconciled hand-off:
    # ingest -> extract -> classify -> segment -> tag -> route -> validate produces the
    # records/instances, then the delivery package is built over them.
    from backend.config import load_settings
    from backend.orchestrator import Pipeline

    input_dir = tmp_path / "input"
    input_dir.mkdir()
    _blob_into(
        input_dir, tmp_path,
        [
            "Application for Service Retirement - Page 1 of 2 - service retirement",
            "Application for Service Retirement - Page 2 of 2 - service retirement",
        ],
        "a_retirement.pdf",
    )
    _blob_into(input_dir, tmp_path, ["Change of Address form - update mailing address"],
               "b_change.pdf")
    out_dir = tmp_path / "out"
    Pipeline().run(input_dir, out_dir, run_timestamp=_FROZEN_TS)

    # Ship every instance (include_flagged) so the contract is checked over all pages
    # regardless of per-page routing outcomes.
    settings = load_settings()
    settings.delivery = DeliveryConfig(needs_review_policy="include_flagged")
    result = build_package_from_run(
        input_dir, out_dir, package_dir=tmp_path / "pkg",
        settings=settings, run_timestamp=_FROZEN_TS,
    )

    # AC6 — reconciliation certifies nothing lost or invented.
    assert result.reconciliation.ok
    assert result.reconciliation.pages_in == 3          # 2 + 1 source pages
    assert result.reconciliation.remainder == 0

    # AC1 — every source page is byte-preserved into some output document.
    assert result.pages_packaged == 3
    assert result.document_count >= 1

    # AC5 — the manifest links every output PDF to a matching SHA-256 on disk, and the
    # union of source page ids across the documents is exactly the 3 input pages, once.
    doc_rows = [r for r in _manifest_rows(tmp_path / "pkg" / MANIFEST_JSONL)
                if r["kind"] == "document"]
    accounted_ids: list[str] = []
    for row in doc_rows:
        on_disk = (tmp_path / "pkg").joinpath(*row["output_path"].split("/")).read_bytes()
        assert row["sha256"] == hashlib.sha256(on_disk).hexdigest()
        accounted_ids += row["page_ids"]
    assert len(accounted_ids) == len(set(accounted_ids)) == 3  # each page filed exactly once

    # AC5 — determinism: rebuilding from the same run yields identical checksums.
    again = build_package_from_run(
        input_dir, out_dir, package_dir=tmp_path / "pkg2",
        settings=settings, run_timestamp=_FROZEN_TS,
    )
    assert result.checksums == again.checksums
