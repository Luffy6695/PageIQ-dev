"""E-2 — Store and Reuse Reviewer Corrections (CorrectionsStore).

Covers the E-2 acceptance criteria and test cases:
  * TC-E2-01 — a correction is stored durably in corrections.db;
  * TC-E2-02 — upsert replaces a previous correction for the same page_id
    (last write wins; AC3);
  * TC-E2-03 — export produces corrections.csv with the labelled-dataset schema;
  * TC-E2-04 — exporting an empty store yields a headers-only CSV, no error;
  * Integration — corrections applied by the E-1 ReviewImporter flow into the store.
"""
from __future__ import annotations

import csv
import sqlite3
from datetime import datetime, timezone

import pytest

from backend.config import DocType, Family, Taxonomy
from backend.corrections import EXPORT_COLUMNS, CorrectionsStore
from backend.models import PageRecord, ReviewStatus
from backend.review import import_corrections, page_id_of

_TS = datetime(2026, 7, 16, 9, 0, tzinfo=timezone.utc)


# --------------------------------------------------------------------------- #
# Fixtures / builders
# --------------------------------------------------------------------------- #
def _taxonomy() -> Taxonomy:
    return Taxonomy(
        classifier_version="baseline-0.1",
        families=[
            Family(name="Member Identity & Profile", types=[DocType(name="Change of Address")]),
            Family(name="Beneficiary & Death Benefit", types=[DocType(name="Death Certificate")]),
        ],
        exception_classes=["unknown"],
    )


def _record(page: int, *, document_type="unknown", status=ReviewStatus.NEEDS_REVIEW) -> PageRecord:
    return PageRecord(
        source_file_id="blobA",
        source_file_name="a.pdf",
        source_page_number=page,
        document_instance_id="blobA__doc_01",
        page_of_document="1/1",
        document_family="Exception Classes",
        document_type=document_type,
        classification_confidence=0.3,
        review_status=status,
        classified_at=datetime(2026, 7, 15, 10, 32),
        classifier_version="baseline-0.1",
    )


def _write_corrections(path, rows):
    header = ["page_id", "action", "corrected_type", "reviewer_id"]
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=header)
        w.writeheader()
        w.writerows(rows)


@pytest.fixture
def store(tmp_path):
    s = CorrectionsStore(tmp_path / "corrections.db")
    yield s
    s.close()


# --------------------------------------------------------------------------- #
# Initialization
# --------------------------------------------------------------------------- #
def test_database_initializes_with_schema(tmp_path):
    db = tmp_path / "corrections.db"
    CorrectionsStore(db).close()
    assert db.exists()
    conn = sqlite3.connect(str(db))
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    conn.close()
    assert "corrections" in tables


# --------------------------------------------------------------------------- #
# TC-E2-01 — store a correction
# --------------------------------------------------------------------------- #
def test_store_a_correction(store):
    rec = store.persist(
        "blobA#p1", corrected_type="Change of Address", reviewer_id="r1",
        original_type="unknown", timestamp=_TS,
    )
    assert rec.page_id == "blobA#p1"
    assert rec.corrected_type == "Change of Address"

    fetched = store.get("blobA#p1")
    assert fetched is not None
    assert fetched.original_type == "unknown"
    assert fetched.corrected_type == "Change of Address"
    assert fetched.reviewer_id == "r1"
    assert fetched.timestamp == _TS.isoformat()
    assert store.count() == 1


def test_get_missing_page_returns_none(store):
    assert store.get("nope#p9") is None


def test_timestamp_defaults_when_omitted(store):
    rec = store.persist("blobA#p1", corrected_type="Death Certificate", reviewer_id="r1")
    # A well-formed ISO-8601 timestamp is stamped automatically.
    assert datetime.fromisoformat(rec.timestamp)


# --------------------------------------------------------------------------- #
# TC-E2-02 — upsert replaces previous (last write wins, AC3)
# --------------------------------------------------------------------------- #
def test_upsert_replaces_previous_correction(store):
    store.persist("blobA#p1", corrected_type="Change of Address", reviewer_id="r1",
                  original_type="unknown", timestamp=_TS)
    # Second correction for the SAME page_id, different type + reviewer.
    later = datetime(2026, 7, 17, 9, 0, tzinfo=timezone.utc)
    store.persist("blobA#p1", corrected_type="Death Certificate", reviewer_id="r2",
                  original_type="Change of Address", timestamp=later)

    assert store.count() == 1  # exactly one row for the page_id
    fetched = store.get("blobA#p1")
    assert fetched.corrected_type == "Death Certificate"  # second write wins
    assert fetched.reviewer_id == "r2"
    assert fetched.timestamp == later.isoformat()


def test_distinct_pages_coexist(store):
    store.persist("blobA#p1", corrected_type="Change of Address", reviewer_id="r1")
    store.persist("blobA#p2", corrected_type="Death Certificate", reviewer_id="r1")
    assert store.count() == 2
    assert {c.page_id for c in store.all_corrections()} == {"blobA#p1", "blobA#p2"}


def test_repeated_upsert_never_accumulates_duplicates(store):
    # Duplicate corrections handling: many writes to the SAME page_id collapse to
    # exactly one row (page_id PRIMARY KEY), with the final value winning.
    for i in range(5):
        store.persist(
            "blobA#p1",
            corrected_type=f"Type{i}",
            reviewer_id=f"r{i}",
            timestamp=datetime(2026, 7, 16, 9, i, tzinfo=timezone.utc),
        )
    assert store.count() == 1
    fetched = store.get("blobA#p1")
    assert fetched.corrected_type == "Type4"  # last write wins
    assert fetched.reviewer_id == "r4"
    # all_corrections() is deduped too — a single row for the page.
    assert [c.page_id for c in store.all_corrections()] == ["blobA#p1"]


def test_identical_correction_reapplied_is_still_one_row(store):
    # Re-applying the exact same correction (idempotent replay) is a no-op on the
    # row count — no duplicate is created.
    for _ in range(3):
        store.persist("blobA#p1", corrected_type="Change of Address", reviewer_id="r1",
                      original_type="unknown", timestamp=_TS)
    assert store.count() == 1
    assert store.get("blobA#p1").corrected_type == "Change of Address"


# --------------------------------------------------------------------------- #
# Persistence — the store is durable across reopen (SQLite on disk)
# --------------------------------------------------------------------------- #
def test_corrections_persist_across_reopen(tmp_path):
    db = tmp_path / "corrections.db"
    s1 = CorrectionsStore(db)
    s1.persist("blobA#p1", corrected_type="Change of Address", reviewer_id="r1",
               original_type="unknown", timestamp=_TS)
    s1.persist("blobA#p2", corrected_type="Death Certificate", reviewer_id="r2")
    s1.close()

    # A fresh instance opening the same file sees the committed corrections.
    s2 = CorrectionsStore(db)
    try:
        assert s2.count() == 2
        p1 = s2.get("blobA#p1")
        assert p1 is not None
        assert p1.corrected_type == "Change of Address"
        assert p1.reviewer_id == "r1"
        assert p1.timestamp == _TS.isoformat()
    finally:
        s2.close()


def test_upsert_persists_last_write_across_reopen(tmp_path):
    # Last-write-wins survives a close/reopen: only the latest label is on disk.
    db = tmp_path / "corrections.db"
    s1 = CorrectionsStore(db)
    s1.persist("blobA#p1", corrected_type="Change of Address", reviewer_id="r1", timestamp=_TS)
    later = datetime(2026, 7, 17, 9, 0, tzinfo=timezone.utc)
    s1.persist("blobA#p1", corrected_type="Death Certificate", reviewer_id="r2", timestamp=later)
    s1.close()

    s2 = CorrectionsStore(db)
    try:
        assert s2.count() == 1
        assert s2.get("blobA#p1").corrected_type == "Death Certificate"
        assert s2.get("blobA#p1").timestamp == later.isoformat()
    finally:
        s2.close()


# --------------------------------------------------------------------------- #
# TC-E2-03 — export produces the labelled-dataset schema
# --------------------------------------------------------------------------- #
def test_export_produces_correct_schema(store, tmp_path):
    store.persist("blobA#p1", corrected_type="Change of Address", reviewer_id="r1")
    store.persist("blobA#p2", corrected_type="Death Certificate", reviewer_id="r2")

    out = tmp_path / "corrections.csv"
    n = store.export_csv(out)
    assert n == 2

    with out.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        assert tuple(reader.fieldnames) == EXPORT_COLUMNS
        rows = list(reader)
    # Ordered by page_id; true_type is the corrected type.
    assert [r["page_id"] for r in rows] == ["blobA#p1", "blobA#p2"]
    assert [r["true_type"] for r in rows] == ["Change of Address", "Death Certificate"]
    assert all("text_snippet" in r for r in rows)


# --------------------------------------------------------------------------- #
# TC-E2-04 — empty-store export: headers only, no error
# --------------------------------------------------------------------------- #
def test_empty_store_export_writes_headers_only(store, tmp_path):
    out = tmp_path / "corrections.csv"
    n = store.export_csv(out)
    assert n == 0

    lines = out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1  # header row only
    assert lines[0].split(",") == list(EXPORT_COLUMNS)


# --------------------------------------------------------------------------- #
# Integration — E-1 corrections flow into the E-2 store
# --------------------------------------------------------------------------- #
def test_e1_corrections_flow_into_store(tmp_path):
    records = [_record(1, document_type="unknown"), _record(2, document_type="unknown")]
    corrections = tmp_path / "corrections.csv"
    _write_corrections(corrections, [
        dict(page_id="blobA#p1", action="confirm", corrected_type="", reviewer_id="r1"),
        dict(page_id="blobA#p2", action="correct",
             corrected_type="Death Certificate", reviewer_id="r2"),
    ])
    store = CorrectionsStore(tmp_path / "corrections.db")
    import_corrections(
        records, corrections, taxonomy=_taxonomy(),
        corrections_store=store, review_timestamp=_TS,
    )

    # Both a confirm and a correct persist a labelled row (the post-review type).
    assert store.count() == 2
    p1 = store.get("blobA#p1")
    assert p1.corrected_type == "unknown"  # confirm keeps the prediction as the label
    assert p1.original_type == "unknown"
    p2 = store.get("blobA#p2")
    assert p2.corrected_type == "Death Certificate"  # correct records the new type
    assert p2.original_type == "unknown"
    assert p2.reviewer_id == "r2"
    store.close()


def test_re_reviewing_same_page_overwrites_store_row(tmp_path):
    # A reviewer corrects p1, then a later pass re-corrects it: the store keeps
    # only the latest label (last write wins end-to-end through E-1 -> E-2).
    record = _record(1, document_type="unknown")
    store = CorrectionsStore(tmp_path / "corrections.db")

    first = tmp_path / "first.csv"
    _write_corrections(first, [
        dict(page_id="blobA#p1", action="correct",
             corrected_type="Change of Address", reviewer_id="r1"),
    ])
    import_corrections([record], first, taxonomy=_taxonomy(),
                       corrections_store=store, review_timestamp=_TS)

    second = tmp_path / "second.csv"
    _write_corrections(second, [
        dict(page_id="blobA#p1", action="correct",
             corrected_type="Death Certificate", reviewer_id="r2"),
    ])
    later = datetime(2026, 7, 18, 9, 0, tzinfo=timezone.utc)
    import_corrections([record], second, taxonomy=_taxonomy(),
                       corrections_store=store, review_timestamp=later)

    assert store.count() == 1
    assert store.get("blobA#p1").corrected_type == "Death Certificate"
    store.close()


# --------------------------------------------------------------------------- #
# E-2 — text_snippet (page-text excerpt for classifier feedback)
# --------------------------------------------------------------------------- #
def test_snippet_is_stored_and_exported(store, tmp_path):
    store.persist(
        "blobA#p1", corrected_type="Change of Address", reviewer_id="r1",
        text_snippet="Change of Address form — new residence 123 Main St.",
    )
    assert store.get("blobA#p1").text_snippet.startswith("Change of Address form")

    out = tmp_path / "corrections.csv"
    store.export_csv(out)
    with out.open(encoding="utf-8", newline="") as fh:
        row = next(csv.DictReader(fh))
    assert row["text_snippet"].startswith("Change of Address form")
    assert row["true_type"] == "Change of Address"


def test_snippet_defaults_empty_when_omitted(store):
    store.persist("blobA#p1", corrected_type="Death Certificate", reviewer_id="r1")
    assert store.get("blobA#p1").text_snippet == ""


def test_snippet_is_whitespace_collapsed_and_truncated(store):
    from backend.corrections import SNIPPET_MAX_CHARS

    noisy = "word  \n\t  " * 400  # long, whitespace-heavy
    store.persist("blobA#p1", corrected_type="Death Certificate", reviewer_id="r1",
                  text_snippet=noisy)
    stored = store.get("blobA#p1").text_snippet
    assert len(stored) <= SNIPPET_MAX_CHARS
    assert "  " not in stored  # runs of whitespace collapsed to single spaces


def test_store_migrates_pre_snippet_database(tmp_path):
    # A corrections.db created by the earlier schema (no text_snippet column) is
    # transparently migrated on open, so an upgrade never breaks an existing run.
    db = tmp_path / "corrections.db"
    conn = sqlite3.connect(str(db))
    conn.executescript(
        "CREATE TABLE corrections ("
        " page_id TEXT PRIMARY KEY, original_type TEXT, corrected_type TEXT NOT NULL,"
        " reviewer_id TEXT NOT NULL, timestamp TEXT NOT NULL);"
    )
    conn.execute(
        "INSERT INTO corrections VALUES ('blobA#p1','unknown','Death Certificate','r1','2026-07-16T09:00:00+00:00')"
    )
    conn.commit()
    conn.close()

    store = CorrectionsStore(db)
    try:
        cols = {r["name"] for r in store._conn.execute("PRAGMA table_info(corrections)")}
        assert "text_snippet" in cols  # migration added the column
        rec = store.get("blobA#p1")
        assert rec.corrected_type == "Death Certificate"
        assert rec.text_snippet == ""  # legacy row backfilled with the default
        # And new writes carry a snippet.
        store.persist("blobA#p2", corrected_type="Change of Address", reviewer_id="r2",
                      text_snippet="new address request")
        assert store.get("blobA#p2").text_snippet == "new address request"
    finally:
        store.close()


def test_review_flow_persists_snippet_from_map(tmp_path):
    # End-to-end E-1 -> E-2: import_corrections threads a page_id -> text map into
    # the store so the exported label carries a feature snippet.
    record = _record(1, document_type="unknown")
    corrections = tmp_path / "corrections.csv"
    _write_corrections(corrections, [
        dict(page_id="blobA#p1", action="correct",
             corrected_type="Death Certificate", reviewer_id="r1"),
    ])
    store = CorrectionsStore(tmp_path / "corrections.db")
    import_corrections(
        records=[record], corrections_path=corrections, taxonomy=_taxonomy(),
        corrections_store=store, snippets={"blobA#p1": "Certificate of Death — decedent ..."},
        review_timestamp=_TS,
    )
    assert store.get("blobA#p1").text_snippet.startswith("Certificate of Death")
    store.close()


def test_page_id_matches_review_scheme(tmp_path):
    # The store is keyed by the same page_id the E-1/E-3 layers use, so a row can
    # be joined back to the audit log / review queue.
    record = _record(1)
    assert page_id_of(record) == "blobA#p1"
