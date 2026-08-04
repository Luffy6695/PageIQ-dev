"""C4 — Segmentation tests (C-1 grouping + C-2 conservative over-splitting).

C-1 (TC-C1-01..05): every page gets an instance id shared across its instance and
a "position/total" page_of_document; a multi-page document groups into ONE
instance; different types, blank separators, and "Page 1 of N" restarts each start
a new instance; single-page docs each get their own instance; out-of-order input
is segmented as presented and logged.

C-2 (TC-C2-01..05): blank/separator pages always break; a same-type boundary with
no continuity signal is SPLIT (never merged) and flagged boundary_ambiguous on
both sides; clear page continuity is not falsely split; ambiguous pages reach the
review queue.

Reconciliation note: under the combined C-1+C-2 semantics, a same-type run merges
only with a real continuity signal (genuine multi-page docs have one — modelled
here with "Page X of Y"). Bare, signalless same-type pages are exactly C-2's
"prefer over-splitting" case, so they split + flag.
"""
from __future__ import annotations

import logging

from backend.config import SegmentConfig, load_settings
from backend.models import (
    ClassificationResult,
    ExceptionReason,
    ExtractedPage,
    LayoutFeatures,
    PageHandle,
)
from backend.segment import (
    DocumentInstance,
    ReviewReason,
    Segmenter,
    _is_separator,
    _parse_page_x_of_y,
    resegment_records,
    review_items,
    segment,
)


class _Rec:
    """Minimal PageRecordProto stand-in for resegment_records (E-1)."""

    def __init__(self, page: int, doc_type: str, instance_id: str) -> None:
        self.source_file_id = "blobA"
        self.source_page_number = page
        self.document_type = doc_type
        self.document_instance_id = instance_id
        self.page_of_document = "?/?"

# A body with comfortably more than the default 20 non-whitespace chars, so a
# "real" page is never mistaken for blank.
_BODY = "this page carries a full paragraph of genuine body text content"


# --------------------------------------------------------------------------- #
# Builders
# --------------------------------------------------------------------------- #
def _pair(
    page_number: int,
    doc_type: str,
    *,
    text: str = _BODY,
    family: str = "Fam",
    page_x_of_y: str | None = None,
    header: str | None = None,
    form_codes: list[str] | None = None,
    file_id: str = "blobA",
    confidence: float = 0.9,
    exception: ExceptionReason | None = None,
) -> tuple[ExtractedPage, ClassificationResult]:
    handle = PageHandle(file_id, f"{file_id}.pdf", page_number, source_file_path=f"/x/{file_id}.pdf")
    extracted = ExtractedPage(
        handle=handle,
        page_text=text,
        layout=LayoutFeatures(
            page_x_of_y=page_x_of_y, header_text=header, form_code_candidates=form_codes or []
        ),
        ocr_quality_score=1.0,
    )
    result = ClassificationResult(
        document_type=doc_type,
        document_family=family,
        classification_confidence=confidence,
        exception_reason=exception,
    )
    return extracted, result


def _blank(page_number: int, *, file_id: str = "blobA") -> tuple[ExtractedPage, ClassificationResult]:
    """A blank/separator page: no meaningful text, classified unknown."""
    return _pair(
        page_number, "unknown", text="", family="Exception Classes",
        file_id=file_id, confidence=0.0, exception=ExceptionReason.UNKNOWN,
    )


def _separator(page_number: int, *, file_id: str = "blobA") -> tuple[ExtractedPage, ClassificationResult]:
    """An explicit divider sheet: short, marker text, but NOT blank (>= 20 chars)."""
    return _pair(
        page_number, "unknown", text="OFFICIAL DOCUMENT SEPARATOR DIVIDER",
        family="Exception Classes", file_id=file_id, confidence=0.0,
    )


# =========================================================================== #
# C-1 — grouping
# =========================================================================== #

# TC-C1-01 — a multi-page same-type document (with continuity) groups into ONE.
def test_multi_page_document_groups_into_one_instance():
    pages = [
        _pair(1, "Service Retirement", page_x_of_y="1/3"),
        _pair(2, "Service Retirement", page_x_of_y="2/3"),
        _pair(3, "Service Retirement", page_x_of_y="3/3"),
    ]
    out = segment(pages)
    assert len({inst_id for inst_id, _ in out}) == 1  # all three share one id
    assert [pod for _, pod in out] == ["1/3", "2/3", "3/3"]


# TC-C1-02 — two different forms back-to-back -> two instances.
def test_two_different_types_back_to_back_split():
    out = segment([_pair(1, "Service Retirement"), _pair(2, "W-4P")])
    assert out[0][0] != out[1][0]
    assert [pod for _, pod in out] == ["1/1", "1/1"]


# TC-C1-03 — a single-page document is its own instance, "1/1".
def test_single_page_document_is_one_instance():
    out = segment([_pair(1, "Change of Address")])
    assert len(out) == 1
    assert out[0][1] == "1/1"


def test_each_single_page_document_gets_its_own_id():
    pages = [_pair(1, "TypeA"), _pair(2, "TypeB"), _pair(3, "TypeC")]
    out = segment(pages)
    assert len({inst_id for inst_id, _ in out}) == 3
    assert all(pod == "1/1" for _, pod in out)


# TC-C1-05 — pages presented out of source order: segment as presented + log.
def test_out_of_order_pages_segment_by_presented_order_and_log(caplog):
    pages = [_pair(2, "TypeA"), _pair(1, "TypeA")]  # page 2 fed before page 1
    with caplog.at_level(logging.WARNING, logger="backend.segment"):
        out = segment(pages)
    assert len(out) == 2  # both pages still emitted, in presented order
    assert any("out of source order" in rec.message for rec in caplog.records)


# Page-numbering signals: "Page 1 of N" restart & "of N" total mismatch.
def test_page_one_marker_restarts_a_same_type_instance():
    pages = [
        _pair(1, "TypeA", page_x_of_y="1/2"),
        _pair(2, "TypeA", page_x_of_y="2/2"),
        _pair(3, "TypeA", page_x_of_y="1/2"),
        _pair(4, "TypeA", page_x_of_y="2/2"),
    ]
    result = Segmenter().run(pages)
    assert [inst.page_count for inst in result.instances] == [2, 2]
    assert [p.page_of_document for p in result.pages] == ["1/2", "2/2", "1/2", "2/2"]
    assert result.instances[1].boundary_reason == "page_one_restart"


def test_stated_total_mismatch_splits_instance():
    pages = [
        _pair(1, "TypeA", page_x_of_y="1/3"),
        _pair(2, "TypeA", page_x_of_y="2/3"),
        _pair(3, "TypeA", page_x_of_y="2/7"),  # total 7 != established 3 -> split
    ]
    result = Segmenter().run(pages)
    assert [inst.page_count for inst in result.instances] == [2, 1]
    assert result.instances[1].boundary_reason == "total_mismatch"


# =========================================================================== #
# C-2 — conservative over-splitting
# =========================================================================== #

# TC-C2-01 — a blank separator page breaks the run and is its own instance.
def test_blank_separator_produces_three_instances():
    pages = [_pair(1, "Service Retirement"), _blank(2), _pair(3, "Service Retirement")]
    result = Segmenter().run(pages)
    assert len(result.instances) == 3  # (doc, blank, doc)
    assert [inst.page_count for inst in result.instances] == [1, 1, 1]
    assert result.pages[0].instance_id != result.pages[2].instance_id
    assert result.instances[1].boundary_reason == "blank_separator"
    assert result.instances[2].boundary_reason == "after_separator"


def test_explicit_separator_sheet_breaks_and_is_its_own_instance():
    pages = [
        _pair(1, "TypeA", page_x_of_y="1/2"),
        _pair(2, "TypeA", page_x_of_y="2/2"),
        _separator(3),
        _pair(4, "TypeB"),
    ]
    result = Segmenter().run(pages)
    assert [inst.page_count for inst in result.instances] == [2, 1, 1]
    assert result.instances[1].boundary_reason == "separator_page"


def test_consecutive_blanks_each_form_their_own_instance():
    result = Segmenter().run([_blank(1), _blank(2), _pair(3, "TypeA")])
    assert len(result.instances) == 3


# TC-C2-02 — same-type, no continuity signal -> split + BOTH sides flagged.
def test_same_type_without_continuity_splits_and_flags_both():
    pages = [_pair(1, "Pension Application"), _pair(2, "Pension Application")]
    result = Segmenter().run(pages)
    assert len(result.instances) == 2  # split, never merged
    assert all(p.boundary_ambiguous for p in result.pages)  # both flagged
    assert result.instances[1].boundary_reason == "ambiguous_boundary"


# TC-C2-03 — two different members' same-type docs are never merged.
def test_different_member_docs_are_never_merged():
    pages = [
        _pair(1, "Death Benefit Claim", text="claim on behalf of member A, john smith, id 111"),
        _pair(2, "Death Benefit Claim", text="claim on behalf of member B, jane doe, id 222"),
    ]
    result = Segmenter().run(pages)
    assert len(result.instances) == 2
    assert all(inst.page_count == 1 for inst in result.instances)  # no cross-member instance
    assert all(p.boundary_ambiguous for p in result.pages)  # flagged for human confirm


# TC-C2-04 — every boundary_ambiguous page reaches the review queue.
def test_all_ambiguous_pages_appear_in_review_items():
    pages = [_pair(1, "TypeA"), _pair(2, "TypeA")]  # ambiguous split
    result = Segmenter().run(pages)

    ambiguous = [i for i, p in enumerate(result.pages) if p.boundary_ambiguous]
    items = review_items(pages, result)
    assert len(items) == len(ambiguous) > 0
    assert {it.source_page_number for it in items} == {
        pages[i][0].handle.source_page_number for i in ambiguous
    }
    assert all(it.reason == "boundary_ambiguous" for it in items)


def test_boundary_ambiguous_reason_is_wired_for_review_routing():
    # Forward-compat with the Router (C6/D-3): the flag's reason is in the
    # configured always-review exceptions, so it will be routed to review.
    assert ReviewReason == "boundary_ambiguous"
    assert ReviewReason in load_settings().routing.always_review_exceptions


# TC-C2-05 — clear page continuity is NOT falsely split or flagged.
def test_clear_continuity_is_not_split_or_flagged():
    pages = [_pair(1, "TypeA", page_x_of_y="1/3"), _pair(2, "TypeA", page_x_of_y="2/3")]
    result = Segmenter().run(pages)
    assert len(result.instances) == 1
    assert not any(p.boundary_ambiguous for p in result.pages)


def test_definite_type_change_split_is_not_flagged_ambiguous():
    # A confident boundary (different type) splits but is NOT ambiguous.
    result = Segmenter().run([_pair(1, "TypeA"), _pair(2, "TypeB")])
    assert len(result.instances) == 2
    assert not any(p.boundary_ambiguous for p in result.pages)


def test_repeated_header_merges_only_when_threshold_lowered():
    # Same type, no page numbers, identical header band on both pages.
    pages = [
        _pair(1, "TypeA", header="ACME PENSION FUND LETTERHEAD"),
        _pair(2, "TypeA", header="ACME PENSION FUND LETTERHEAD"),
    ]
    # Default (0.5): a header alone (0.4) is not enough -> conservative split.
    assert len(Segmenter().run(pages).instances) == 2
    # Lower the bar: header continuity now holds the pages together.
    lenient = Segmenter(SegmentConfig(split_confidence_threshold=0.4)).run(pages)
    assert len(lenient.instances) == 1


# =========================================================================== #
# Instance ids, forward-fit, contract, and unit helpers
# =========================================================================== #
def test_instance_ids_are_deterministic_across_runs():
    pages = [_pair(1, "TypeA", page_x_of_y="1/2"), _pair(2, "TypeA", page_x_of_y="2/2"), _pair(3, "TypeB")]
    assert [i for i, _ in segment(pages)] == [i for i, _ in segment(pages)]


def test_instance_ids_are_valid_uuids_and_unique_per_instance():
    import uuid

    # TypeA pair carries continuity -> one instance; TypeB -> a second.
    pages = [_pair(1, "TypeA", page_x_of_y="1/2"), _pair(2, "TypeA", page_x_of_y="2/2"), _pair(3, "TypeB")]
    ids = [i for i, _ in segment(pages)]
    for i in ids:
        uuid.UUID(i)
    assert len(set(ids)) == 2


def test_instance_id_factory_is_injectable():
    seg = Segmenter(instance_id_factory=lambda h: f"inst-{h.source_page_number}")
    pages = [_pair(1, "TypeA", page_x_of_y="1/2"), _pair(2, "TypeA", page_x_of_y="2/2"), _pair(3, "TypeB")]
    result = seg.run(pages)
    assert result.pages[0].instance_id == "inst-1"
    assert result.pages[2].instance_id == "inst-3"


def test_instances_expose_rollup_fields():
    pages = [_pair(1, "TypeA", page_x_of_y="1/2"), _pair(2, "TypeA", page_x_of_y="2/2"), _pair(3, "TypeB")]
    result = Segmenter().run(pages)
    first = result.instances[0]
    assert isinstance(first, DocumentInstance)
    assert first.document_type == "TypeA"
    assert first.document_family == "Fam"
    assert first.page_indices == [0, 1]
    assert first.page_count == 2


def test_boundary_reason_recorded_for_continuation_and_start():
    split = Segmenter().run([_pair(1, "TypeA"), _pair(2, "TypeB")])
    assert split.pages[0].boundary_reason == "first_page"
    assert split.pages[0].starts_instance is True
    assert split.pages[1].boundary_reason == "type_change"

    cont = Segmenter().run([_pair(1, "TypeA", page_x_of_y="1/2"), _pair(2, "TypeA", page_x_of_y="2/2")])
    assert cont.pages[1].starts_instance is False
    assert cont.pages[1].boundary_reason is None


def test_blank_threshold_is_config_driven():
    # A 10-char middle page: "blank" at threshold 20, real content at threshold 5.
    pages = [
        _pair(1, "TypeA", page_x_of_y="1/3"),
        _pair(2, "TypeA", text="short line !", page_x_of_y="2/3"),
        _pair(3, "TypeA", page_x_of_y="3/3"),
    ]
    strict = Segmenter(SegmentConfig(blank_text_threshold=20)).run(pages)
    assert len(strict.instances) == 3  # middle treated as a blank separator

    lenient = Segmenter(SegmentConfig(blank_text_threshold=5)).run(pages)
    assert len(lenient.instances) == 1  # middle is content, page continuity holds


def test_segment_output_aligns_with_input_order_and_length():
    pages = [
        _pair(1, "TypeA", page_x_of_y="1/2"),
        _pair(2, "TypeA", page_x_of_y="2/2"),
        _pair(3, "TypeB", page_x_of_y="1/2"),
        _pair(4, "TypeB", page_x_of_y="2/2"),
    ]
    out = segment(pages)
    assert len(out) == len(pages)
    assert [pod for _, pod in out] == ["1/2", "2/2", "1/2", "2/2"]
    assert all(isinstance(i, str) and isinstance(p, str) for i, p in out)


def test_empty_input_returns_empty():
    assert segment([]) == []
    assert Segmenter().run([]).instances == []
    assert review_items([], Segmenter().run([])) == []


def test_parse_page_x_of_y():
    assert _parse_page_x_of_y("2/3") == (2, 3)
    assert _parse_page_x_of_y(" 1 / 5 ") == (1, 5)
    assert _parse_page_x_of_y(None) == (None, None)
    assert _parse_page_x_of_y("garbage") == (None, None)
    assert _parse_page_x_of_y("x/y") == (None, None)


def test_is_separator_detection():
    cfg = SegmentConfig()
    assert _is_separator("OFFICIAL DOCUMENT SEPARATOR DIVIDER", cfg) is True
    assert _is_separator("", cfg) is False
    # Long prose that merely mentions the word is not a divider sheet.
    assert _is_separator(
        "please review the separator clause in section four of this lengthy agreement", cfg
    ) is False
    # Markers are config-driven.
    custom = SegmentConfig(separator_markers=["barcode"])
    assert _is_separator("BARCODE 998877 PAGE MARKER", custom) is True
    assert _is_separator("OFFICIAL DOCUMENT SEPARATOR DIVIDER", custom) is False


# --------------------------------------------------------------------------- #
# E-1 — record-level re-segmentation after a reviewer correction
# --------------------------------------------------------------------------- #
def test_resegment_splits_instance_when_a_page_type_is_corrected():
    """Correcting the middle page of a 3-page instance splits it into 1 + 1 + 1
    and renumbers every page's position/total truthfully."""
    inst = "orig_doc_01"
    records = [
        _Rec(1, "Employment Application", inst),
        _Rec(2, "Insurance Form", inst),  # <- reviewer corrected this page's type
        _Rec(3, "Employment Application", inst),
    ]

    resegment_records(records)

    # Three distinct instances now (each a type boundary); positions renumbered.
    ids = [r.document_instance_id for r in records]
    assert len({*ids}) == 3
    assert [r.page_of_document for r in records] == ["1/1", "1/1", "1/1"]
    # Deterministic ids: seeded on each group's first page identity.
    assert all(r.document_instance_id for r in records)


def test_resegment_keeps_same_type_run_together_and_renumbers():
    """A same-type run that shared one original instance stays one instance and
    is renumbered position/total."""
    inst = "orig_doc_01"
    records = [
        _Rec(1, "Employment Application", inst),
        _Rec(2, "Employment Application", inst),
        _Rec(3, "Insurance Form", "orig_doc_02"),
    ]

    resegment_records(records)

    assert records[0].document_instance_id == records[1].document_instance_id
    assert records[2].document_instance_id != records[0].document_instance_id
    assert [r.page_of_document for r in records] == ["1/2", "2/2", "1/1"]


def test_resegment_never_merges_across_original_boundaries():
    """Two originally-separate same-type instances are NOT merged (conservative:
    only splits, never merges what the original run kept apart)."""
    records = [
        _Rec(1, "Insurance Form", "orig_doc_01"),
        _Rec(2, "Insurance Form", "orig_doc_02"),  # same type, different origin
    ]

    resegment_records(records)

    assert records[0].document_instance_id != records[1].document_instance_id
    assert [r.page_of_document for r in records] == ["1/1", "1/1"]
