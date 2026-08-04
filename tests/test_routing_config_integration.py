"""Integration tests bridging config loading and routing (Stories D-3 + D-4).

The unit suites cover each side in isolation:
  * tests/test_config.py   — load_settings parses + validates routing config;
  * tests/test_route.py    — route() decides status/reason from a Settings object.

This module closes the seam between them: routing rules loaded *from a YAML file*
must drive the actual routing decision, with NO code change — the core promise of
D-3 ("threshold and always-review list are config values, not hardcoded") and D-4
("changing them re-routes pages on the next run"). It also asserts fail-fast is
atomic (an invalid file yields no half-loaded Settings) and that the shipped
config/settings.yaml routes as documented.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pytest

from backend.config import load_settings
from backend.errors import SettingsConfigError
from backend.models import ExceptionReason, PageRecord, ReviewStatus, RoutingReason
from backend.review import export_queue
from backend.route import route, route_all

# --------------------------------------------------------------------------- #
# Builders
# --------------------------------------------------------------------------- #
_REQUIRED = dict(
    source_file_id="blob_042",
    source_file_name="scan_042.pdf",
    source_page_number=1,
    document_instance_id="blob_042__doc_01",
    page_of_document="1/1",
    document_family="Member Identity & Profile",
    document_type="Change of Address",
    classification_confidence=0.9,
    review_status=ReviewStatus.AUTO_APPROVED,  # placeholder; route() overwrites
    classified_at=datetime(2026, 7, 15, 10, 32),
    classifier_version="baseline-0.1",
)


def _record(**overrides) -> PageRecord:
    return PageRecord(**{**_REQUIRED, **overrides})


def _write_settings(tmp_path: Path, body: str, name: str = "settings.yaml") -> Path:
    p = tmp_path / name
    p.write_text(body, encoding="utf-8")
    return p


# --------------------------------------------------------------------------- #
# D-3/D-4 — a loaded GLOBAL threshold drives routing (config, not code)
# --------------------------------------------------------------------------- #
def test_global_threshold_from_yaml_drives_routing(tmp_path):
    cfg = _write_settings(tmp_path, "routing:\n  confidence_threshold: 0.8\n")
    settings = load_settings(cfg)

    below = _record(classification_confidence=0.79)
    at = _record(classification_confidence=0.8)
    route(below, settings)
    route(at, settings)

    assert below.review_status is ReviewStatus.NEEDS_REVIEW
    assert below.routing_reason is RoutingReason.LOW_CONFIDENCE
    assert at.review_status is ReviewStatus.AUTO_APPROVED  # >= threshold
    assert at.routing_reason is None


def test_raising_global_threshold_in_config_reroutes_same_page(tmp_path):
    # Same page/code; only the YAML global threshold changes -> different route.
    page_conf = 0.82

    lenient = load_settings(_write_settings(
        tmp_path, "routing:\n  confidence_threshold: 0.7\n", "a.yaml"))
    strict = load_settings(_write_settings(
        tmp_path, "routing:\n  confidence_threshold: 0.9\n", "b.yaml"))

    r1 = _record(classification_confidence=page_conf)
    r2 = _record(classification_confidence=page_conf)
    route(r1, lenient)
    route(r2, strict)

    assert r1.review_status is ReviewStatus.AUTO_APPROVED
    assert r2.review_status is ReviewStatus.NEEDS_REVIEW


# --------------------------------------------------------------------------- #
# D-3 — ALWAYS_REVIEW_TYPES loaded from YAML drives routing regardless of conf
# --------------------------------------------------------------------------- #
def test_always_review_types_from_yaml_drives_routing(tmp_path):
    cfg = _write_settings(
        tmp_path,
        "routing:\n"
        "  confidence_threshold: 0.5\n"
        "  always_review_types:\n"
        "    - QDRO\n"
        "    - Death Certificate\n",
    )
    settings = load_settings(cfg)

    # Very confident, but a listed always-review type -> still reviewed.
    qdro = _record(document_type="QDRO", classification_confidence=0.99)
    route(qdro, settings)
    assert qdro.review_status is ReviewStatus.NEEDS_REVIEW
    assert qdro.routing_reason is RoutingReason.ALWAYS_REVIEW_CATEGORY

    # A confident, non-listed type -> auto-approved.
    other = _record(document_type="Change of Address", classification_confidence=0.99)
    route(other, settings)
    assert other.review_status is ReviewStatus.AUTO_APPROVED


def test_always_review_families_and_exceptions_from_yaml(tmp_path):
    cfg = _write_settings(
        tmp_path,
        "routing:\n"
        "  confidence_threshold: 0.5\n"
        "  always_review_families:\n"
        "    - Beneficiary & Death Benefit\n"
        "  always_review_exceptions:\n"
        "    - unknown\n",
    )
    settings = load_settings(cfg)

    fam = _record(
        document_family="Beneficiary & Death Benefit",
        document_type="Life Insurance Beneficiary Form",
        classification_confidence=0.99,
    )
    exc = _record(
        document_type="unknown",
        document_family="Exception Classes",
        classification_confidence=0.99,
        exception_reason=ExceptionReason.UNKNOWN,
    )
    route(fam, settings)
    route(exc, settings)
    assert fam.routing_reason is RoutingReason.ALWAYS_REVIEW_CATEGORY
    assert exc.routing_reason is RoutingReason.ALWAYS_REVIEW_CATEGORY


# --------------------------------------------------------------------------- #
# D-4 — per-type overrides loaded from YAML drive routing; global fallback holds
# --------------------------------------------------------------------------- #
def test_per_type_override_and_fallback_from_yaml(tmp_path):
    cfg = _write_settings(
        tmp_path,
        "routing:\n"
        "  confidence_threshold: 0.7\n"
        "  per_type_thresholds:\n"
        '    "Death Benefit Claim": 0.95\n',
    )
    settings = load_settings(cfg)

    # Overridden type: 0.9 clears global 0.7 but not the 0.95 override.
    strict = _record(document_type="Death Benefit Claim", classification_confidence=0.9)
    route(strict, settings)
    assert strict.review_status is ReviewStatus.NEEDS_REVIEW
    assert strict.routing_reason is RoutingReason.LOW_CONFIDENCE

    # Non-overridden type at the same 0.9 -> uses global 0.7 -> auto-approved.
    fallback = _record(document_type="Change of Address", classification_confidence=0.9)
    route(fallback, settings)
    assert fallback.review_status is ReviewStatus.AUTO_APPROVED


# --------------------------------------------------------------------------- #
# Fail-fast is ATOMIC — an invalid file yields no half-loaded Settings
# --------------------------------------------------------------------------- #
def test_invalid_threshold_yields_no_settings_object(tmp_path):
    # A valid global but one bad per-type value must abort the whole load, not
    # return a Settings with the good parts applied (regression guard).
    cfg = _write_settings(
        tmp_path,
        "routing:\n"
        "  confidence_threshold: 0.8\n"
        "  always_review_types:\n"
        "    - QDRO\n"
        "  per_type_thresholds:\n"
        '    "Death Benefit Claim": 1.4\n',
    )
    with pytest.raises(SettingsConfigError):
        load_settings(cfg)


@pytest.mark.parametrize("bad", ["1.5", "-0.2", "2", "'high'", "true", "null"])
def test_out_of_range_or_nonnumeric_global_threshold_rejected(tmp_path, bad):
    cfg = _write_settings(tmp_path, f"routing:\n  confidence_threshold: {bad}\n")
    with pytest.raises(SettingsConfigError):
        load_settings(cfg)


# --------------------------------------------------------------------------- #
# End-to-end: loaded config -> route batch -> queue (100% qualifying reach queue)
# --------------------------------------------------------------------------- #
def test_loaded_config_routes_batch_and_fills_queue(tmp_path):
    cfg = _write_settings(
        tmp_path,
        "routing:\n"
        "  confidence_threshold: 0.7\n"
        "  always_review_types:\n"
        "    - QDRO\n"
        "  per_type_thresholds:\n"
        '    "Death Benefit Claim": 0.95\n',
    )
    settings = load_settings(cfg)
    records = [
        _record(source_page_number=1, document_type="Change of Address",
                classification_confidence=0.95),                              # auto (global)
        _record(source_page_number=2, document_type="Change of Address",
                classification_confidence=0.6),                               # low conf (global)
        _record(source_page_number=3, document_type="Death Benefit Claim",
                classification_confidence=0.9),                               # low conf (per-type 0.95)
        _record(source_page_number=4, document_type="QDRO",
                classification_confidence=0.99),                              # always-review type
    ]
    route_all(records, settings)

    expected = {2, 3, 4}
    got = {r.source_page_number for r in records
           if r.review_status is ReviewStatus.NEEDS_REVIEW}
    assert got == expected

    queue_path = tmp_path / "review_queue.jsonl"
    written = export_queue(records, queue_path)
    queued = {json.loads(line)["source_page_number"]
              for line in queue_path.read_text(encoding="utf-8").strip().splitlines()}
    assert written == len(expected)
    assert queued == expected


# --------------------------------------------------------------------------- #
# Regression — the SHIPPED config/settings.yaml routes as documented
# --------------------------------------------------------------------------- #
def test_shipped_config_routes_as_documented():
    settings = load_settings()  # config/settings.yaml
    # V11-M-3: provisional pilot default 0.40 (was 0.85 — auto-filed nothing), no
    # per-type overrides shipped, sensitive families always review.
    assert settings.routing.confidence_threshold == 0.40
    assert settings.routing.per_type_thresholds == {}

    confident = _record(
        document_family="Member Identity & Profile",
        document_type="Change of Address",
        classification_confidence=0.9,
    )
    low = _record(
        document_family="Member Identity & Profile",
        document_type="Change of Address",
        classification_confidence=0.3,  # below the 0.40 gate -> review
    )
    sensitive = _record(
        document_family="Legal / Compliance / Notary",
        document_type="Notarized Affidavit",
        classification_confidence=0.99,
    )
    route(confident, settings)
    route(low, settings)
    route(sensitive, settings)

    assert confident.review_status is ReviewStatus.AUTO_APPROVED
    assert low.routing_reason is RoutingReason.LOW_CONFIDENCE
    assert sensitive.routing_reason is RoutingReason.ALWAYS_REVIEW_CATEGORY
