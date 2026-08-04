"""Bug 2 / V11-M-2 — ambiguous-type routing (Physician Statement / Medical Evidence).

Option (b) from the write-up: keep the two near-duplicate types separate, but route
any page predicted as either one to review — with a reason code naming BOTH — when
the A-vs-B call can't be trusted, instead of silently auto-filing it. No taxonomy
merge/split is made in code; this is the existing review-queue safety net.

Covers the four test cases:
  1. a top-2 near-tie between the pair routes to review regardless of raw confidence;
  2. the review-queue row carries an ambiguity reason code naming both types;
  3. unrelated, unambiguous types are unaffected (no over-triggering);
  4. all four ground-truth Physician Statement fixture pages route to review with
     the ambiguity reason (end-to-end through the real pipeline).
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from backend.config import (
    OutputConfig,
    PathsConfig,
    PIIConfig,
    RoutingConfig,
    Settings,
)
from backend.models import PageRecord, ReviewStatus, RoutingReason
from backend.review import export_queue
from backend.route import route

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURE_DIR = REPO_ROOT / "test.docs"

_PAIR = ("Physician Statement", "Medical Evidence")

_REQUIRED = dict(
    source_file_id="blob_042",
    source_file_name="scan_042.pdf",
    source_page_number=1,
    document_instance_id="blob_042__doc_01",
    page_of_document="1/1",
    document_family="Disability / Medical",
    document_type="Medical Evidence",
    classification_confidence=0.30,
    review_status=ReviewStatus.AUTO_APPROVED,  # placeholder; route() overwrites
    classified_at=datetime(2026, 7, 8, 10, 0),
    classifier_version="baseline-0.1",
)


def _record(**overrides) -> PageRecord:
    return PageRecord(**{**_REQUIRED, **overrides})


def _settings(**routing_overrides) -> Settings:
    routing = dict(
        confidence_threshold=0.85,
        always_review_families=["Legal / Compliance / Notary", "Beneficiary & Death Benefit"],
        always_review_exceptions=["unknown", "mixed", "unreadable", "boundary_ambiguous"],
        always_review_types=[],
        per_type_thresholds={},
        ambiguous_type_pairs=[_PAIR],
        ambiguous_margin=0.10,
    )
    routing.update(routing_overrides)
    return Settings(
        routing=RoutingConfig(**routing),
        pii=PIIConfig(),
        output=OutputConfig(),
        paths=PathsConfig(),
    )


# --------------------------------------------------------------------------- #
# Case 1 — a near-tie between the two types routes to review, even when the top
#          prediction's raw confidence is HIGH (well above the auto-approve gate).
# --------------------------------------------------------------------------- #
def test_top2_near_tie_routes_to_review_regardless_of_confidence():
    rec = _record(
        document_type="Physician Statement",
        classification_confidence=0.95,  # would auto-approve on its own
        alternatives=[{"document_type": "Medical Evidence", "confidence": 0.90}],
    )
    status = route(rec, _settings())
    assert status is ReviewStatus.NEEDS_REVIEW
    assert rec.routing_reason is RoutingReason.AMBIGUOUS_TYPE


def test_near_tie_beyond_margin_is_not_flagged_ambiguous():
    # 0.95 vs 0.80 -> 0.15 gap > 0.10 margin, and 0.95 >= threshold -> a confident,
    # cleanly-separated pick. Not ambiguous (and here it auto-approves).
    rec = _record(
        document_type="Physician Statement",
        classification_confidence=0.95,
        alternatives=[{"document_type": "Medical Evidence", "confidence": 0.80}],
    )
    status = route(rec, _settings())
    assert status is ReviewStatus.AUTO_APPROVED
    assert rec.routing_reason is None
    assert rec.routing_reason_detail is None


def test_low_confidence_pair_member_is_flagged_ambiguous_not_low_confidence():
    # The shipped-fixture shape: top = Medical Evidence @ 0.30 (below the 0.85 gate),
    # competing type absent from alternatives. The A-vs-B call is untrustworthy, so
    # the specific ambiguity reason supersedes the generic low_confidence.
    rec = _record(
        document_type="Medical Evidence",
        classification_confidence=0.30,
        alternatives=[{"document_type": "Letter to Retiree", "confidence": 0.20}],
    )
    route(rec, _settings())
    assert rec.review_status is ReviewStatus.NEEDS_REVIEW
    assert rec.routing_reason is RoutingReason.AMBIGUOUS_TYPE


def test_always_review_still_wins_over_ambiguous():
    # Precedence guard: a sensitive family beats the ambiguity reason.
    rec = _record(
        document_family="Beneficiary & Death Benefit",
        document_type="Physician Statement",  # (contrived) member of the pair
        classification_confidence=0.30,
        alternatives=[{"document_type": "Medical Evidence", "confidence": 0.28}],
    )
    route(rec, _settings())
    assert rec.routing_reason is RoutingReason.ALWAYS_REVIEW_CATEGORY


# --------------------------------------------------------------------------- #
# Case 2 — the review-queue row / audit output names BOTH competing types.
# --------------------------------------------------------------------------- #
def test_reason_code_names_both_competing_types(tmp_path):
    rec = _record(
        document_type="Medical Evidence",
        classification_confidence=0.30,
        alternatives=[{"document_type": "Physician Statement", "confidence": 0.28}],
    )
    route(rec, _settings())
    # In canonical (configured) order, regardless of which one is the top pick.
    assert rec.routing_reason_detail == "Physician Statement / Medical Evidence"

    queue_path = tmp_path / "review_queue.jsonl"
    export_queue([rec], queue_path)
    row = json.loads(queue_path.read_text(encoding="utf-8").strip())
    assert row["routing_reason"] == "ambiguous_type"
    assert row["routing_reason_detail"] == "Physician Statement / Medical Evidence"


def test_reason_detail_uses_configured_order_even_when_other_is_top():
    # Top pick is the SECOND-listed pair member; detail still lists the pair in
    # configured order so the queue is consistent across pages.
    rec = _record(
        document_type="Physician Statement",
        classification_confidence=0.30,
        alternatives=[{"document_type": "Medical Evidence", "confidence": 0.30}],
    )
    route(rec, _settings())
    assert rec.routing_reason_detail == "Physician Statement / Medical Evidence"


# --------------------------------------------------------------------------- #
# Case 3 — non-regression: unrelated, unambiguous types are unaffected.
# --------------------------------------------------------------------------- #
def test_unrelated_type_routing_unchanged():
    # A confident, non-pair type still auto-approves (no over-triggering).
    rec = _record(
        document_family="Member Identity & Profile",
        document_type="Change of Address",
        classification_confidence=0.95,
        alternatives=[{"document_type": "Name Change", "confidence": 0.90}],
    )
    route(rec, _settings())
    assert rec.review_status is ReviewStatus.AUTO_APPROVED
    assert rec.routing_reason is None
    assert rec.routing_reason_detail is None


def test_unrelated_low_confidence_type_still_low_confidence_not_ambiguous():
    rec = _record(
        document_family="Member Identity & Profile",
        document_type="Change of Address",
        classification_confidence=0.40,
        alternatives=[{"document_type": "Name Change", "confidence": 0.38}],
    )
    route(rec, _settings())
    assert rec.review_status is ReviewStatus.NEEDS_REVIEW
    assert rec.routing_reason is RoutingReason.LOW_CONFIDENCE


def test_confident_medical_evidence_without_competitor_auto_approves():
    # Bounded trigger: a confident pair-member with no near-tie is NOT blanket
    # flagged (proves case-3 doesn't leak into the pair itself).
    rec = _record(
        document_type="Medical Evidence",
        classification_confidence=0.95,
        alternatives=[{"document_type": "Disability Application", "confidence": 0.50}],
    )
    route(rec, _settings())
    assert rec.review_status is ReviewStatus.AUTO_APPROVED
    assert rec.routing_reason is None


def test_disabling_pairs_reverts_to_plain_routing():
    # With no configured pairs, a low-confidence Medical Evidence is plain
    # low_confidence again — the feature is entirely config-driven.
    rec = _record(document_type="Medical Evidence", classification_confidence=0.30)
    route(rec, _settings(ambiguous_type_pairs=[]))
    assert rec.routing_reason is RoutingReason.LOW_CONFIDENCE


# --------------------------------------------------------------------------- #
# Case 4 — end-to-end: all four ground-truth Physician Statement fixture pages
#          route to review with the ambiguity reason (not silently auto-filed).
# --------------------------------------------------------------------------- #
# The four ground-truth "physician_statement_medical" pages (test.docs answer key:
# blob_02 p3-4, blob_04 p10-11), by the pipeline's <sha256>#p<n> page_id scheme.
_PHYSICIAN_PAGE_IDS = {
    "a9d87371335dfe9dfb069d58b48906b37358cfa494f61cf840779d92f8390eb9#p3",
    "a9d87371335dfe9dfb069d58b48906b37358cfa494f61cf840779d92f8390eb9#p4",
    "9ac9d878e5769b346f5226846c44623c5581c75e81497fbd9b0692997137665e#p10",
    "9ac9d878e5769b346f5226846c44623c5581c75e81497fbd9b0692997137665e#p11",
}


def test_all_four_fixture_physician_pages_route_to_review_as_ambiguous():
    from backend.audit import _page_id
    from backend.orchestrator import Pipeline

    result = Pipeline().run(FIXTURE_DIR, write_outputs=False)
    by_id = {
        _page_id(r.source_file_id, r.source_page_number): r for r in result.records
    }
    seen = _PHYSICIAN_PAGE_IDS & by_id.keys()
    assert seen == _PHYSICIAN_PAGE_IDS, f"missing fixture pages: {_PHYSICIAN_PAGE_IDS - seen}"

    for pid in _PHYSICIAN_PAGE_IDS:
        rec = by_id[pid]
        assert rec.review_status is ReviewStatus.NEEDS_REVIEW, pid
        assert rec.routing_reason is RoutingReason.AMBIGUOUS_TYPE, (pid, rec.routing_reason)
        assert rec.routing_reason_detail == "Physician Statement / Medical Evidence", pid
