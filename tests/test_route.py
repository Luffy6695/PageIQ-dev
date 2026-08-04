"""C6 — Routing tests (Story D-3).

Covers the D-3 acceptance criteria:
  * pages below the confidence threshold route to needs_review (low_confidence);
  * configurable always-review categories (family / type / exception class) route
    to review regardless of confidence (always_review_category), and take
    precedence over low_confidence;
  * confident, non-sensitive pages auto-approve with no routing_reason;
  * the routing decision AND reason are recorded per page;
  * 100% of qualifying pages reach the review queue file — none silently dropped
    (unit + integration), and the post-write count matches the qualifying pages.
"""
from __future__ import annotations

import json
from datetime import datetime

from backend.config import (
    OutputConfig,
    PathsConfig,
    PIIConfig,
    RoutingConfig,
    Settings,
    load_settings,
)
from backend.models import PageRecord, ReviewStatus, RoutingReason
from backend.review import export_queue
from backend.route import route, route_all

# --------------------------------------------------------------------------- #
# Builders
# --------------------------------------------------------------------------- #
_REQUIRED = dict(
    source_file_id="blob_017",
    source_file_name="scan_017.pdf",
    source_page_number=1,
    document_instance_id="blob_017__doc_01",
    page_of_document="1/1",
    document_family="Payment & Banking",
    document_type="EFT / Direct Deposit Authorization",
    classification_confidence=0.95,
    review_status=ReviewStatus.AUTO_APPROVED,  # placeholder; route() overwrites
    classified_at=datetime(2026, 7, 15, 10, 32),
    classifier_version="baseline-0.1",
)


def _record(**overrides) -> PageRecord:
    return PageRecord(**{**_REQUIRED, **overrides})


def _settings(**routing_overrides) -> Settings:
    routing = dict(
        confidence_threshold=0.7,  # D-3 default
        always_review_families=["Legal / Compliance / Notary", "Beneficiary & Death Benefit"],
        always_review_exceptions=["unknown", "mixed", "unreadable", "boundary_ambiguous"],
        always_review_types=[],
        per_type_thresholds={},
    )
    routing.update(routing_overrides)
    return Settings(
        routing=RoutingConfig(**routing),
        pii=PIIConfig(),
        output=OutputConfig(),
        paths=PathsConfig(),
    )


# --------------------------------------------------------------------------- #
# Task 1 — threshold router
# --------------------------------------------------------------------------- #
def test_below_threshold_routes_to_needs_review_low_confidence():
    rec = _record(classification_confidence=0.5)
    status = route(rec, _settings(confidence_threshold=0.7))
    assert status is ReviewStatus.NEEDS_REVIEW
    assert rec.review_status is ReviewStatus.NEEDS_REVIEW
    assert rec.routing_reason is RoutingReason.LOW_CONFIDENCE


def test_at_or_above_threshold_auto_approves_with_no_reason():
    # Confident, non-sensitive page -> auto_approved (D-3 "auto_filed").
    rec = _record(classification_confidence=0.95)
    status = route(rec, _settings(confidence_threshold=0.7))
    assert status is ReviewStatus.AUTO_APPROVED
    assert rec.review_status is ReviewStatus.AUTO_APPROVED
    assert rec.routing_reason is None


def test_exactly_at_threshold_is_confident_not_reviewed():
    # Logic is `confidence < threshold` -> a page exactly at the threshold is
    # confident (boundary/regression guard).
    rec = _record(classification_confidence=0.7)
    route(rec, _settings(confidence_threshold=0.7))
    assert rec.review_status is ReviewStatus.AUTO_APPROVED
    assert rec.routing_reason is None


# --------------------------------------------------------------------------- #
# D-4 — per-type threshold overrides in the Router
# --------------------------------------------------------------------------- #
def test_per_type_override_stricter_than_global_routes_to_review():
    # Type override 0.95; page at 0.9 clears the global 0.7 but not the override.
    rec = _record(
        document_type="Death Benefit Claim",
        document_family="Payment & Banking",  # non-sensitive family, so type rule drives
        classification_confidence=0.9,
    )
    route(rec, _settings(confidence_threshold=0.7,
                         per_type_thresholds={"Death Benefit Claim": 0.95}))
    assert rec.review_status is ReviewStatus.NEEDS_REVIEW
    assert rec.routing_reason is RoutingReason.LOW_CONFIDENCE


def test_per_type_override_looser_than_global_auto_approves():
    # Type override 0.6; page at 0.65 would fail the global 0.8 but passes the override.
    rec = _record(
        document_type="Change of Address",
        document_family="Member Identity & Profile",
        classification_confidence=0.65,
    )
    route(rec, _settings(confidence_threshold=0.8,
                         per_type_thresholds={"Change of Address": 0.6}))
    assert rec.review_status is ReviewStatus.AUTO_APPROVED
    assert rec.routing_reason is None


def test_unlisted_type_falls_back_to_global_threshold():
    rec = _record(
        document_type="Retirement Checklist",
        document_family="Retirement Application & Checklist",
        classification_confidence=0.75,
    )
    route(rec, _settings(confidence_threshold=0.8,
                         per_type_thresholds={"Change of Address": 0.6}))
    # No override for this type -> global 0.8 applies -> 0.75 < 0.8 -> review.
    assert rec.review_status is ReviewStatus.NEEDS_REVIEW
    assert rec.routing_reason is RoutingReason.LOW_CONFIDENCE


def test_per_type_override_match_is_case_insensitive():
    rec = _record(
        document_type="Death Benefit Claim",
        document_family="Payment & Banking",
        classification_confidence=0.9,
    )
    route(rec, _settings(confidence_threshold=0.7,
                         per_type_thresholds={"death benefit claim": 0.95}))
    assert rec.review_status is ReviewStatus.NEEDS_REVIEW


def test_always_review_still_wins_over_per_type_threshold():
    # Even with a lenient per-type threshold, a sensitive family always reviews.
    rec = _record(
        document_family="Beneficiary & Death Benefit",
        document_type="Life Insurance Beneficiary Form",
        classification_confidence=0.99,
    )
    route(rec, _settings(per_type_thresholds={"Life Insurance Beneficiary Form": 0.1}))
    assert rec.review_status is ReviewStatus.NEEDS_REVIEW
    assert rec.routing_reason is RoutingReason.ALWAYS_REVIEW_CATEGORY


# --------------------------------------------------------------------------- #
# Task 2 — always-review rules (regardless of confidence)
# --------------------------------------------------------------------------- #
def test_always_review_family_routed_regardless_of_confidence():
    # Sensitive family + very high confidence still routes to review.
    rec = _record(
        document_family="Legal / Compliance / Notary",
        document_type="Notarized Affidavit",
        classification_confidence=0.99,
    )
    route(rec, _settings())
    assert rec.review_status is ReviewStatus.NEEDS_REVIEW
    assert rec.routing_reason is RoutingReason.ALWAYS_REVIEW_CATEGORY


def test_always_review_type_routed_regardless_of_confidence():
    # D-3 ALWAYS_REVIEW_TYPES: match on document_type even in a non-sensitive family.
    rec = _record(
        document_family="Payment & Banking",
        document_type="Death Benefit Claim",
        classification_confidence=0.99,
    )
    route(rec, _settings(always_review_types=["Death Benefit Claim"]))
    assert rec.review_status is ReviewStatus.NEEDS_REVIEW
    assert rec.routing_reason is RoutingReason.ALWAYS_REVIEW_CATEGORY


def test_always_review_type_match_is_case_insensitive():
    rec = _record(document_type="Death Benefit Claim", classification_confidence=0.99)
    route(rec, _settings(always_review_types=["death benefit claim"]))
    assert rec.routing_reason is RoutingReason.ALWAYS_REVIEW_CATEGORY


def test_always_review_exception_class_routed():
    from backend.models import ExceptionReason

    rec = _record(
        document_type="unknown",
        document_family="Exception Classes",
        classification_confidence=0.99,
        exception_reason=ExceptionReason.UNKNOWN,
    )
    route(rec, _settings())
    assert rec.review_status is ReviewStatus.NEEDS_REVIEW
    assert rec.routing_reason is RoutingReason.ALWAYS_REVIEW_CATEGORY


def test_always_review_takes_precedence_over_low_confidence():
    # A sensitive page that is ALSO low-confidence records the stronger reason.
    rec = _record(
        document_family="Beneficiary & Death Benefit",
        document_type="Life Insurance Beneficiary Form",
        classification_confidence=0.1,
    )
    route(rec, _settings(confidence_threshold=0.7))
    assert rec.review_status is ReviewStatus.NEEDS_REVIEW
    assert rec.routing_reason is RoutingReason.ALWAYS_REVIEW_CATEGORY


# --------------------------------------------------------------------------- #
# Task 3 — queue output + count assertion
# --------------------------------------------------------------------------- #
def test_export_queue_writes_only_needs_review_pages(tmp_path):
    records = [
        _record(source_page_number=1, classification_confidence=0.95),  # auto
        _record(source_page_number=2, classification_confidence=0.4),   # low conf
        _record(
            source_page_number=3,
            document_family="Legal / Compliance / Notary",
            classification_confidence=0.99,
        ),  # always-review
    ]
    route_all(records, _settings(confidence_threshold=0.7))
    queue_path = tmp_path / "review_queue.jsonl"
    written = export_queue(records, queue_path)

    lines = queue_path.read_text(encoding="utf-8").strip().splitlines()
    qualifying = [r for r in records if r.review_status is ReviewStatus.NEEDS_REVIEW]
    # D-3: queue count == qualifying pages; none dropped.
    assert written == len(qualifying) == 2
    assert len(lines) == 2
    pages = {json.loads(line)["source_page_number"] for line in lines}
    assert pages == {2, 3}


def test_queue_rows_carry_routing_reason(tmp_path):
    rec = _record(classification_confidence=0.3)
    route(rec, _settings(confidence_threshold=0.7))
    queue_path = tmp_path / "q.jsonl"
    export_queue([rec], queue_path)
    row = json.loads(queue_path.read_text(encoding="utf-8").strip())
    assert row["review_status"] == "needs_review"
    assert row["routing_reason"] == "low_confidence"


def test_export_queue_empty_when_all_confident(tmp_path):
    records = [_record(classification_confidence=0.95) for _ in range(3)]
    route_all(records, _settings(confidence_threshold=0.7))
    queue_path = tmp_path / "q.jsonl"
    written = export_queue(records, queue_path)
    assert written == 0
    assert queue_path.read_text(encoding="utf-8") == ""


# --------------------------------------------------------------------------- #
# Task 4 — integration: 100% of qualifying pages reach the queue
# --------------------------------------------------------------------------- #
def test_integration_all_qualifying_pages_reach_queue(tmp_path):
    # A mixed batch: confident, low-confidence, sensitive-family, always-review
    # type, and an exception-class page. Every non-confident/sensitive page must
    # appear in the queue exactly once.
    from backend.models import ExceptionReason

    settings = _settings(confidence_threshold=0.7, always_review_types=["QDRO"])
    records = [
        _record(source_page_number=1, classification_confidence=0.95),  # auto
        _record(source_page_number=2, classification_confidence=0.69),  # low conf
        _record(
            source_page_number=3,
            document_family="Legal / Compliance / Notary",
            classification_confidence=0.99,
        ),  # sensitive family
        _record(
            source_page_number=4,
            document_family="Legal / Compliance / Notary",
            document_type="QDRO",
            classification_confidence=0.99,
        ),  # always-review type
        _record(
            source_page_number=5,
            document_type="unknown",
            document_family="Exception Classes",
            classification_confidence=0.99,
            exception_reason=ExceptionReason.UNKNOWN,
        ),  # exception class
        _record(source_page_number=6, classification_confidence=0.85),  # auto
    ]
    route_all(records, settings)

    expected_review = {2, 3, 4, 5}
    got_review = {
        r.source_page_number
        for r in records
        if r.review_status is ReviewStatus.NEEDS_REVIEW
    }
    assert got_review == expected_review

    queue_path = tmp_path / "review_queue.jsonl"
    written = export_queue(records, queue_path)
    queued_pages = {
        json.loads(line)["source_page_number"]
        for line in queue_path.read_text(encoding="utf-8").strip().splitlines()
    }
    # 100% of qualifying pages reach the queue; count matches; none dropped.
    assert written == len(expected_review)
    assert queued_pages == expected_review

    # And no confident page leaked into the queue.
    assert 1 not in queued_pages and 6 not in queued_pages


# --------------------------------------------------------------------------- #
# D-4 integration — a config change re-routes the SAME page, no code change
# --------------------------------------------------------------------------- #
def test_config_change_reroutes_same_page_without_code_change(tmp_path):
    """Same page + same code; only the YAML per-type threshold differs.

    Proves D-4's core promise: tuning the config changes routing output on the
    next run with no code change.
    """
    def _write(threshold: float):
        p = tmp_path / f"settings_{threshold}.yaml"
        p.write_text(
            "routing:\n"
            "  confidence_threshold: 0.7\n"
            "  per_type_thresholds:\n"
            f'    "Change of Address": {threshold}\n',
            encoding="utf-8",
        )
        return p

    def _fresh_record() -> PageRecord:
        return _record(
            document_type="Change of Address",
            document_family="Member Identity & Profile",
            classification_confidence=0.8,
        )

    # Lenient override (0.6): 0.8 >= 0.6 -> auto_approved.
    lenient = _fresh_record()
    route(lenient, load_settings(_write(0.6)))
    assert lenient.review_status is ReviewStatus.AUTO_APPROVED

    # Strict override (0.9): SAME page, SAME code -> now needs_review.
    strict = _fresh_record()
    route(strict, load_settings(_write(0.9)))
    assert strict.review_status is ReviewStatus.NEEDS_REVIEW
    assert strict.routing_reason is RoutingReason.LOW_CONFIDENCE
