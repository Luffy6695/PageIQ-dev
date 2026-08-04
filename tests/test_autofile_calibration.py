"""V11-M-3 — Auto-approve threshold calibration + safety-net guards.

Regression tests for the "auto-approve is effectively dead" finding: the shipped
``routing.confidence_threshold`` (0.85) sat above the baseline classifier's real
score ceiling (~0.60), so 0 of 37 fixture pages auto-filed (100% review rate) and
the product's headline "confident pages auto-file" claim never actually happened.

The fix calibrates the shipped threshold to the baseline's real distribution
(0.40). These tests pin BOTH sides of the guarantee, and are written to survive a
Phase-1 retune (they assert *behaviour* — non-zero auto-file, perfect auto-file
accuracy, safety net intact — not the specific number, except the one shipped-
default regression guard):

  * the auto-file path is demonstrably ALIVE on the shipped fixture (non-zero
    auto-filed pages, review rate < 1.0), and every auto-filed page is correct
    (``auto_accuracy == 1.0`` — a too-low threshold cannot sneak a wrong label
    through), and
  * the safety net is UNTOUCHED — sensitive families, exception classes, and the
    Physician/Medical ambiguity never auto-file, no matter how confident.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pytest

from backend.cli import main as cli_main
from backend.config import (
    OutputConfig,
    PathsConfig,
    PIIConfig,
    RoutingConfig,
    Settings,
    load_settings,
)
from backend.models import (
    Alternative,
    ExceptionReason,
    PageRecord,
    ReviewStatus,
    RoutingReason,
)
from backend.orchestrator import PAGE_RECORDS_JSONL
from backend.route import route

REPO_ROOT = Path(__file__).resolve().parent.parent
SHIPPED_FIXTURE = REPO_ROOT / "test.docs"
FROZEN_TS = "2026-07-03T12:00:00+00:00"


# --------------------------------------------------------------------------- #
# Builders (mirror tests/test_route.py so these are self-contained)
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
        confidence_threshold=0.40,
        always_review_families=["Legal / Compliance / Notary", "Beneficiary & Death Benefit"],
        always_review_exceptions=["unknown", "mixed", "unreadable", "boundary_ambiguous"],
        always_review_types=[],
        per_type_thresholds={},
        ambiguous_type_pairs=[["Physician Statement", "Medical Evidence"]],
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
# Fixture-level end-to-end tests (the actual product behaviour Ken sees)
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def fixture_report(tmp_path_factory) -> dict:
    """Run the REAL pipeline over the shipped fixture, score it against the shipped
    ground truth, and return the score_report.json — once, shared across tests."""
    out_dir = tmp_path_factory.mktemp("m3_run")
    assert cli_main([
        "run", "--input", str(SHIPPED_FIXTURE), "--output", str(out_dir),
        "--run-timestamp", FROZEN_TS, "--log-level", "ERROR",
    ]) == 0
    assert cli_main([
        "score",
        "--predictions", str(out_dir / PAGE_RECORDS_JSONL),
        "--ground-truth", str(SHIPPED_FIXTURE / "ground_truth.csv"),
        "--output", str(out_dir),
    ]) == 0
    report = json.loads((out_dir / "score_report.json").read_text(encoding="utf-8"))
    report["_records"] = [
        json.loads(line)
        for line in (out_dir / PAGE_RECORDS_JSONL).read_text(encoding="utf-8").splitlines()
    ]
    return report


def test_autofile_nonzero_on_fixture(fixture_report):
    """THE regression: with the shipped config, some pages must auto-file. Under the
    old 0.85 threshold this was 0 (the bug)."""
    assert fixture_report["auto_filed_pages"] > 0


def test_review_rate_below_one_on_fixture(fixture_report):
    """Both halves of the product are exercised — not 100% to a human (was 1.0)."""
    assert fixture_report["review_rate"] < 1.0


def test_auto_accuracy_perfect_on_fixture(fixture_report):
    """The guardrail against a too-low threshold: every page we auto-filed must be
    correctly classified. If a future retune drops the threshold far enough to
    auto-file a misclassified page, this fails."""
    assert fixture_report["auto_accuracy"] == 1.0


def test_no_sensitive_or_ambiguous_page_autofiles_on_fixture(fixture_report):
    """No page in a sensitive family / exception class / ambiguous pair is ever
    auto_approved on the real fixture (defence-in-depth over the unit tests)."""
    sensitive_families = {"Legal / Compliance / Notary", "Beneficiary & Death Benefit"}
    ambiguous = {"Physician Statement", "Medical Evidence"}
    for r in fixture_report["_records"]:
        if r["review_status"] != ReviewStatus.AUTO_APPROVED.value:
            continue
        assert r["document_family"] not in sensitive_families, r
        assert r["document_type"] not in ambiguous, r
        assert r["document_type"] != "unknown", r


# --------------------------------------------------------------------------- #
# Shipped-config regression guard
# --------------------------------------------------------------------------- #
def test_shipped_threshold_is_calibrated_default():
    """Pin the shipped default so a silent revert to an unreachable placeholder is
    caught. 0.40 is the V11-M-3 pilot calibration; change it here deliberately."""
    settings = load_settings()
    assert settings.routing.confidence_threshold == 0.40


# --------------------------------------------------------------------------- #
# Safety-net unit tests — high confidence must NOT override the review rules
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "family",
    ["Legal / Compliance / Notary", "Beneficiary & Death Benefit"],
)
def test_always_review_family_never_autofiles_above_threshold(family):
    """A sensitive-family page far ABOVE the auto-approve threshold still reviews."""
    rec = _record(document_family=family, document_type="Notarized Affidavit",
                  classification_confidence=0.99)
    route(rec, _settings())
    assert rec.review_status is ReviewStatus.NEEDS_REVIEW
    assert rec.routing_reason is RoutingReason.ALWAYS_REVIEW_CATEGORY


@pytest.mark.parametrize("exc", [
    ExceptionReason.UNKNOWN, ExceptionReason.MIXED,
    ExceptionReason.UNREADABLE, ExceptionReason.BOUNDARY_AMBIGUOUS,
])
def test_exception_class_never_autofiles_above_threshold(exc):
    """An exception-class page above threshold still routes to review."""
    rec = _record(document_family="Member Identity & Profile",
                  document_type="Change of Address",
                  classification_confidence=0.99, exception_reason=exc)
    route(rec, _settings())
    assert rec.review_status is ReviewStatus.NEEDS_REVIEW
    assert rec.routing_reason is RoutingReason.ALWAYS_REVIEW_CATEGORY


def test_ambiguous_pair_never_autofiles_above_threshold():
    """A Physician/Medical page whose top type is above threshold but has the other
    pair member as a near-tie still routes ambiguous_type (V11-M-2 guard)."""
    rec = _record(
        document_family="Disability / Medical",
        document_type="Medical Evidence",
        classification_confidence=0.90,
        alternatives=[Alternative(document_type="Physician Statement", confidence=0.85)],
    )
    route(rec, _settings())
    assert rec.review_status is ReviewStatus.NEEDS_REVIEW
    assert rec.routing_reason is RoutingReason.AMBIGUOUS_TYPE
    assert rec.routing_reason_detail == "Physician Statement / Medical Evidence"


# --------------------------------------------------------------------------- #
# Threshold mechanics
# --------------------------------------------------------------------------- #
def test_threshold_boundary_is_inclusive():
    """conf == threshold auto-approves (>=); one epsilon below routes low_confidence."""
    at = _record(document_type="W-4P", document_family="Tax & Withholding",
                 classification_confidence=0.40)
    below = _record(document_type="W-4P", document_family="Tax & Withholding",
                    classification_confidence=0.399)
    route(at, _settings(confidence_threshold=0.40))
    route(below, _settings(confidence_threshold=0.40))
    assert at.review_status is ReviewStatus.AUTO_APPROVED
    assert at.routing_reason is None
    assert below.review_status is ReviewStatus.NEEDS_REVIEW
    assert below.routing_reason is RoutingReason.LOW_CONFIDENCE


def test_per_type_override_still_wins_over_global():
    """The Phase-1 mechanism: a per-type threshold above the global forces that type
    to review below the override, while the global still auto-files other types."""
    settings = _settings(
        confidence_threshold=0.40,
        per_type_thresholds={"W-4P": 0.95},
    )
    strict = _record(document_type="W-4P", document_family="Tax & Withholding",
                     classification_confidence=0.60)
    lenient = _record(document_type="EFT / Direct Deposit Authorization",
                      document_family="Payment & Banking",
                      classification_confidence=0.60)
    route(strict, settings)
    route(lenient, settings)
    assert strict.review_status is ReviewStatus.NEEDS_REVIEW  # 0.60 < 0.95 override
    assert strict.routing_reason is RoutingReason.LOW_CONFIDENCE
    assert lenient.review_status is ReviewStatus.AUTO_APPROVED  # 0.60 >= 0.40 global
