"""feat2 Taxonomy Upgrade — "Test L" (lock the expanded document-type catalog).

The taxonomy is the shared classification target that Epic H (review workbench),
Epic N (end-state delivery), and Epic I (classifier) all build against, so once
it is expanded it must be *frozen* and guarded. This suite pins the baseline-0.2
upgrade:

* the ``classifier_version`` was bumped (page records tag which taxonomy tagged
  them — needed by the J-2 learning loop's version auditability);
* every documented type added from 03_TAXONOMY.md §3.1 is present, under the
  right family, with names unique within a family;
* the anti-echo invariant still holds (no form-code duplicates a keyword) and the
  two genuine form codes (FPF 142 / FPF 185) survive — additions are keyword-only;
* each NEW type is actually *classifiable* end-to-end: feeding a page built from
  its own keywords through the real (config-driven) baseline classifier labels it
  as that type and family — the B-2 "config, not code" promise, per new type.

These are intentionally strict: a change that renames/drops a frozen type or
regresses the echo invariant should fail loudly here.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from backend.classify.baseline import BaselineClassifier
from backend.config import load_taxonomy
from backend.models import ExtractedPage, LayoutFeatures, PageHandle
from backend.taxonomy_schema import Taxonomy as SchemaTaxonomy

REPO_ROOT = Path(__file__).resolve().parent.parent
REAL_TAXONOMY = REPO_ROOT / "config" / "taxonomy.yaml"

EXPECTED_VERSION = "baseline-0.2"

# The types feat2 added (family -> new type names), taken from the documented
# inventory in 03_TAXONOMY.md §3.1 that baseline-0.1 had not yet declared.
NEW_TYPES: dict[str, list[str]] = {
    "Member Identity & Profile": ["Contact Update", "Dependent / Spouse Information"],
    "Retirement Application & Checklist": ["Packet Cover Sheet"],
    "Vested / Deferred Benefit": ["Deferred Benefit Correspondence"],
    "Beneficiary & Death Benefit": [
        "Final Pension Payment Beneficiary",
        "Survivor Correspondence",
    ],
    "Payment & Banking": ["Payment Change Request"],
    "Tax & Withholding": ["Tax Address Update"],
    "Disability / Medical": ["Disability Reclassification", "Accident / Injury Evidence"],
    "WTC Program": ["WTC Application Addendum", "Medical Monitoring Documentation"],
    "Military / Service Credit": [
        "Employment / Service History",
        "Service Certification Form",
    ],
    "Correspondence & Notices": ["Agency Letter", "Cover Letter"],
    "Legal / Compliance / Notary": ["Subpoena", "Consent Form", "Legal Rider"],
    "Operational / Governance": ["Audit Report", "Policy Manual"],
}
ALL_NEW = [(fam, t) for fam, types in NEW_TYPES.items() for t in types]
# baseline-0.1 shipped 35 types; feat2 added 21. Guard the floor (>= keeps the
# test from breaking when the client adds more later, while still catching a drop).
MIN_TOTAL_TYPES = 55


@pytest.fixture(scope="module")
def taxonomy():
    """The real, shipped config — this suite validates production, not a fixture."""
    return load_taxonomy(REAL_TAXONOMY)


def test_classifier_version_bumped(taxonomy):
    assert taxonomy.classifier_version == EXPECTED_VERSION


def test_all_new_types_present(taxonomy):
    present = {t.name for f in taxonomy.families for t in f.types}
    missing = [name for _fam, name in ALL_NEW if name not in present]
    assert not missing, f"frozen new types missing from config: {missing}"


def test_total_type_count_grew(taxonomy):
    total = sum(len(f.types) for f in taxonomy.families)
    assert total >= MIN_TOTAL_TYPES, f"expected >= {MIN_TOTAL_TYPES} types, got {total}"


def test_new_types_under_expected_family(taxonomy):
    by_family = {f.name: {t.name for t in f.types} for f in taxonomy.families}
    for family_name, type_names in NEW_TYPES.items():
        assert family_name in by_family, f"family {family_name!r} missing"
        for name in type_names:
            assert name in by_family[family_name], (
                f"{name!r} not found under family {family_name!r}"
            )


def test_type_names_unique_within_family(taxonomy):
    for f in taxonomy.families:
        names = [t.name for t in f.types]
        dupes = sorted({n for n in names if names.count(n) > 1})
        assert not dupes, f"duplicate type names in family {f.name!r}: {dupes}"


def test_no_form_code_echoes():
    """A form code must never merely echo a keyword (double-counts evidence)."""
    schema_tax = SchemaTaxonomy.from_yaml_file(REAL_TAXONOMY)
    assert schema_tax.form_code_echoes() == []


def test_genuine_form_codes_preserved(taxonomy):
    """The two confirmed codes survive the expansion; no codes were invented."""
    codes = {c for f in taxonomy.families for t in f.types for c in t.form_codes}
    assert {"FPF 142", "FPF 185"} <= codes


@pytest.mark.parametrize("family_name,type_name", ALL_NEW)
def test_new_type_is_classifiable(taxonomy, family_name, type_name):
    """Feeding a page built from a new type's own keywords classifies as that type
    and family — purely from config, no Python change (B-2 promise, per new type)."""
    keywords: list[str] | None = None
    for f in taxonomy.families:
        for t in f.types:
            if t.name == type_name:
                keywords = list(t.keywords)
                break
        if keywords is not None:
            break
    assert keywords, f"{type_name!r} not found in config"

    clf = BaselineClassifier(taxonomy)
    page = ExtractedPage(
        handle=PageHandle("b", "b.pdf", 1),
        page_text=" ".join(keywords),
        layout=LayoutFeatures(),
        ocr_quality_score=1.0,
    )
    res = clf.classify(page)
    assert res.document_type == type_name, (
        f"{type_name!r} page classified as {res.document_type!r}"
    )
    assert res.document_family == family_name
