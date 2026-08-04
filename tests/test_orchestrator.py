"""G-1 / C10 — end-to-end pipeline integration tests.

Runs the REAL wired pipeline (C1 ingest -> C2 extract -> C3 classify -> C4
segment -> C5 tag -> C6 route -> D-1 validate -> C8 export + C7 queue + C9
audit) over a generated folder of PDF blobs, per the plan's G-1 row:
"PipelineOrchestrator wires all stages. Exit codes 0/1. Progress to stdout.
End-to-end integration test."

Fixtures are generated text-layer PDFs (built in a tmp dir, no checked-in
binaries), so the run is fully native-text deterministic — no OCR binary
required.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from pypdf import PdfReader, PdfWriter

from backend.audit import AuditWriter
from backend.cli import main as cli_main
from backend.config import ExtractionConfig, ExtractionTypeConfig, load_settings
from backend.export import SPEC_04_FIELDNAMES
from backend.models import ExceptionReason, ReviewStatus, RoutingReason
from backend.orchestrator import (
    AUDIT_DB,
    INGEST_ERRORS_JSON,
    PAGE_RECORDS_CSV,
    PAGE_RECORDS_JSONL,
    REVIEW_QUEUE_JSONL,
    Pipeline,
)

from tests.test_extract_documents import _valid_text_pdf


def _multi_page_text_pdf(path: Path, texts: list[str], tmp_path: Path) -> Path:
    """A multi-page PDF with a real text layer on every page."""
    writer = PdfWriter()
    for i, text in enumerate(texts):
        single = _valid_text_pdf(tmp_path / f".page-{path.stem}-{i}.pdf", text)
        writer.append(PdfReader(str(single)))
    with open(path, "wb") as fh:
        writer.write(fh)
    return path


@pytest.fixture()
def batch_dir(tmp_path: Path) -> Path:
    """A folder of PDF blobs exercising every pipeline behavior at once."""
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    # 3-page retirement application with page markers -> ONE instance (C-1).
    _multi_page_text_pdf(
        input_dir / "a_retirement.pdf",
        [
            f"Application for Service Retirement - Page {n} of 3 - service retirement"
            for n in (1, 2, 3)
        ],
        tmp_path,
    )
    # Single-page beneficiary form -> sensitive family, ALWAYS reviewed (D-3).
    _valid_text_pdf(
        input_dir / "b_beneficiary.pdf",
        "Designation of Beneficiary for life insurance - form FPF 142",
    )
    # Corrupt PDF -> error manifest, batch continues (C1).
    (input_dir / "c_broken.pdf").write_bytes(b"%PDF-1.7 not a real pdf")
    # Unrecognizable page -> unknown -> review (B-1 / D-3).
    _valid_text_pdf(input_dir / "d_gibberish.pdf", "xqzt vvwp qqle zzron mmtak")
    return input_dir


# --------------------------------------------------------------------------- #
# The one-command batch run (05 C10 acceptance)
# --------------------------------------------------------------------------- #
def test_pipeline_runs_end_to_end_and_writes_all_outputs(batch_dir, tmp_path):
    out_dir = tmp_path / "out"
    result = Pipeline().run(batch_dir, out_dir)

    # Every readable page got a record; the corrupt file is reported, not lost.
    assert result.pages_processed == 5  # 3 + 1 + 1
    assert len(result.errors) == 1
    assert result.errors.errors[0].path.endswith("c_broken.pdf")

    # All outputs written (02 §2.2 stage 6: auto-approved AND review queue).
    for name in (PAGE_RECORDS_CSV, PAGE_RECORDS_JSONL, REVIEW_QUEUE_JSONL,
                 INGEST_ERRORS_JSON, AUDIT_DB):
        assert (out_dir / name).is_file(), f"missing output: {name}"

    # CSV headers are exactly the spec-04 field names in order (F-1).
    header = (out_dir / PAGE_RECORDS_CSV).read_text(encoding="utf-8").splitlines()[0]
    assert header.split(",") == SPEC_04_FIELDNAMES

    # Error manifest round-trips as JSON.
    manifest = json.loads((out_dir / INGEST_ERRORS_JSON).read_text(encoding="utf-8"))
    assert manifest[0]["path"].endswith("c_broken.pdf")


def test_multi_page_document_grouped_and_classified(batch_dir, tmp_path):
    result = Pipeline().run(batch_dir, tmp_path / "out", write_outputs=False)
    retirement = [r for r in result.records if r.source_file_name == "a_retirement.pdf"]

    # C-1: the 3-page form is ONE instance with 1/3..3/3 positions.
    assert len(retirement) == 3
    assert len({r.document_instance_id for r in retirement}) == 1
    assert [r.page_of_document for r in retirement] == ["1/3", "2/3", "3/3"]
    # C3: classified to the right family from the real shipped taxonomy.
    assert all(r.document_family == "Retirement Application & Checklist" for r in retirement)
    assert all(r.document_type == "Service Retirement Application" for r in retirement)


def test_key_field_extraction_flows_into_export(batch_dir, tmp_path):
    """L-3: with a type configured, extracted_fields is produced and exported (F-1).

    Discovers the beneficiary page's predicted type from a default run (so the test
    never hardcodes a taxonomy type name), then enables key-field extraction for
    exactly that type and asserts the form code (from the page's 'form FPF 142'
    text) lands in the exported page record with its own confidence — while other
    documents get no extracted_fields.
    """
    baseline = Pipeline().run(batch_dir, tmp_path / "probe", write_outputs=False)
    beneficiary = next(r for r in baseline.records if r.source_file_name == "b_beneficiary.pdf")
    dtype = beneficiary.document_type

    settings = load_settings()
    settings.extraction = ExtractionConfig(
        per_type={dtype.casefold(): ExtractionTypeConfig(enabled=True, fields=("form_code",))}
    )

    out_dir = tmp_path / "out"
    Pipeline(settings=settings).run(batch_dir, out_dir)

    exported = {
        r["source_file_name"]: r
        for r in (
            json.loads(line)
            for line in (out_dir / PAGE_RECORDS_JSONL)
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        )
    }
    ben = exported["b_beneficiary.pdf"]
    assert ben["extracted_fields"]["form_code"]["value"] == "FPF 142"
    conf = ben["extracted_fields"]["form_code"]["confidence"]
    assert 0.0 < conf <= 1.0
    # Independent of the page's classification confidence (L-3 constraint).
    assert conf != ben["classification_confidence"]

    # A document of a different (unconfigured) type carries no extracted fields.
    assert exported["a_retirement.pdf"]["extracted_fields"] == {}


def test_routing_decisions_recorded_per_page(batch_dir, tmp_path):
    result = Pipeline().run(batch_dir, tmp_path / "out", write_outputs=False)
    by_file = {}
    for r in result.records:
        by_file.setdefault(r.source_file_name, []).append(r)

    # Sensitive family -> ALWAYS review, even at full confidence (D-3).
    beneficiary = by_file["b_beneficiary.pdf"][0]
    assert beneficiary.document_family == "Beneficiary & Death Benefit"
    assert beneficiary.review_status is ReviewStatus.NEEDS_REVIEW
    assert beneficiary.routing_reason is RoutingReason.ALWAYS_REVIEW_CATEGORY

    # Unknown page -> exception recorded + review (B-1 unknown fallback + D-3).
    gibberish = by_file["d_gibberish.pdf"][0]
    assert gibberish.document_type == "unknown"
    assert gibberish.exception_reason is ExceptionReason.UNKNOWN
    assert gibberish.review_status is ReviewStatus.NEEDS_REVIEW

    # PII stays off by default (D-2): never populated in a batch run.
    assert all(r.member_identifier is None and r.member_name is None for r in result.records)


def test_review_queue_contains_exactly_the_needs_review_pages(batch_dir, tmp_path):
    out_dir = tmp_path / "out"
    result = Pipeline().run(batch_dir, out_dir)

    queue_lines = (out_dir / REVIEW_QUEUE_JSONL).read_text(encoding="utf-8").splitlines()
    assert len(queue_lines) == result.needs_review  # D-3: 100%, none dropped
    queued_files = {json.loads(line)["source_file_name"] for line in queue_lines}
    assert "b_beneficiary.pdf" in queued_files
    assert "d_gibberish.pdf" in queued_files


def test_audit_log_has_one_classified_event_per_page_and_verifies(batch_dir, tmp_path):
    out_dir = tmp_path / "out"
    result = Pipeline().run(batch_dir, out_dir)

    assert result.audit_chain_verified is True  # E-3 hash chain intact
    writer = AuditWriter(out_dir / AUDIT_DB)
    try:
        entries = writer.all_entries()
        assert len(entries) == result.pages_processed  # 04 §4.5: every classification
        assert all(e.action == "classified" for e in entries)
        assert all(e.actor_id == result.records[0].classifier_version for e in entries)
        assert writer.verify_chain() is True
    finally:
        writer.close()


def test_rerun_with_frozen_timestamp_is_deterministic(batch_dir, tmp_path):
    """F-3 forward-compat: same input + same run_timestamp -> identical output bytes."""
    from datetime import datetime, timezone

    ts = datetime(2026, 7, 3, 12, 0, 0, tzinfo=timezone.utc)
    out_a, out_b = tmp_path / "out_a", tmp_path / "out_b"
    Pipeline().run(batch_dir, out_a, run_timestamp=ts)
    Pipeline().run(batch_dir, out_b, run_timestamp=ts)

    for name in (PAGE_RECORDS_CSV, PAGE_RECORDS_JSONL, REVIEW_QUEUE_JSONL):
        assert (out_a / name).read_bytes() == (out_b / name).read_bytes(), name


def test_blank_separator_page_recorded_as_blank_exception(tmp_path):
    """A blank page inside a blob splits instances and is recorded BLANK (03 §3.4)."""
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    # [text, blank, text] in one blob.
    single_a = _valid_text_pdf(tmp_path / "p1.pdf", "Designation of Beneficiary life insurance")
    single_b = _valid_text_pdf(tmp_path / "p3.pdf", "Power of Attorney - attorney-in-fact")
    writer = PdfWriter()
    writer.append(PdfReader(str(single_a)))
    writer.add_blank_page(width=612, height=792)
    writer.append(PdfReader(str(single_b)))
    with open(input_dir / "blob.pdf", "wb") as fh:
        writer.write(fh)

    result = Pipeline().run(input_dir, tmp_path / "out", write_outputs=False)

    assert result.pages_processed == 3
    assert len(result.instances) == 3  # doc / blank / doc — never merged across
    blank = result.records[1]
    assert blank.exception_reason is ExceptionReason.BLANK
    ids = [r.document_instance_id for r in result.records]
    assert len(set(ids)) == 3


def test_missing_input_dir_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        Pipeline().run(tmp_path / "does_not_exist", tmp_path / "out")


# --------------------------------------------------------------------------- #
# CLI (plan G-1: exit codes 0/1, progress + summary to stdout)
# --------------------------------------------------------------------------- #
def test_cli_run_happy_path_exit_zero(batch_dir, tmp_path, capsys):
    code = cli_main(["run", "--input", str(batch_dir), "--output", str(tmp_path / "out")])
    assert code == 0
    out = capsys.readouterr().out
    assert "page(s)" in out and "review" in out  # summary line
    assert PAGE_RECORDS_CSV in out or "csv" in out  # output paths listed


def test_cli_run_missing_input_exit_one(tmp_path, capsys):
    code = cli_main(["run", "--input", str(tmp_path / "nope"), "--output", str(tmp_path / "out")])
    assert code == 1
    assert "error:" in capsys.readouterr().err


# --------------------------------------------------------------------------- #
# F-2 rollup wired into the batch run
# --------------------------------------------------------------------------- #
def test_run_writes_instance_rollup(batch_dir, tmp_path):
    out_dir = tmp_path / "out"
    result = Pipeline().run(batch_dir, out_dir)

    assert "rollup_csv" in result.outputs and "rollup_jsonl" in result.outputs
    rows = (out_dir / "rollup.csv").read_text(encoding="utf-8").splitlines()
    assert rows[0].split(",")[0] == "document_instance_id"
    assert len(rows) - 1 == len(result.instances)  # one row per instance
    # The 3-page retirement doc rolls up as one unit spanning pages 1-3 (04 §4.4).
    retirement = [r for r in rows[1:] if "Service Retirement Application" in r]
    assert len(retirement) == 1
    assert ",1-3,3," in retirement[0]


# --------------------------------------------------------------------------- #
# E-1 corrections wired end-to-end (apply_corrections + CLI review)
# --------------------------------------------------------------------------- #
def _corrections_csv(path, rows):
    lines = ["page_id,action,corrected_type,reviewer_id"]
    lines += [",".join(r) for r in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_apply_corrections_closes_the_review_loop(batch_dir, tmp_path):
    from backend.orchestrator import apply_corrections
    from backend.review import page_id_of

    out_dir = tmp_path / "out"
    run = Pipeline().run(batch_dir, out_dir)
    by_file = {r.source_file_name: r for r in run.records}
    beneficiary = by_file["b_beneficiary.pdf"]
    gibberish = by_file["d_gibberish.pdf"]

    _corrections_csv(
        tmp_path / "corrections.csv",
        [
            (page_id_of(beneficiary), "confirm", "", "rev.alice"),
            (page_id_of(gibberish), "correct", "Member Inquiry", "rev.alice"),
        ],
    )
    result = apply_corrections(out_dir, tmp_path / "corrections.csv")

    assert result.reviewed == 1 and result.corrected == 1
    assert result.audit_chain_verified is True
    # Both pages left the queue; the queue FILE was refreshed to match.
    queue_lines = (out_dir / REVIEW_QUEUE_JSONL).read_text(encoding="utf-8").splitlines()
    assert len(queue_lines) == result.needs_review_remaining
    queued = {json.loads(line)["source_file_name"] for line in queue_lines}
    assert "b_beneficiary.pdf" not in queued and "d_gibberish.pdf" not in queued
    # The corrected type round-tripped into the refreshed records file.
    refreshed = {
        json.loads(line)["source_file_name"]: json.loads(line)
        for line in (out_dir / PAGE_RECORDS_JSONL).read_text(encoding="utf-8").splitlines()
    }
    assert refreshed["d_gibberish.pdf"]["document_type"] == "Member Inquiry"
    assert refreshed["d_gibberish.pdf"]["review_status"] == "reviewed"
    assert refreshed["d_gibberish.pdf"]["reviewer_id"] == "rev.alice"
    # Audit trail: reviewed + corrected events appended after the classify events.
    writer = AuditWriter(out_dir / AUDIT_DB)
    try:
        actions = [e.action for e in writer.all_entries()]
        assert actions.count("reviewed") == 1 and actions.count("corrected") == 1
        assert writer.verify_chain() is True
    finally:
        writer.close()


def test_apply_corrections_rejects_page_and_audits(batch_dir, tmp_path):
    # E-3 end-to-end: rejecting a page marks it rejected, keeps it out of the
    # refreshed queue, logs a 'rejected' audit event, and counts on the result.
    from backend.orchestrator import apply_corrections
    from backend.review import page_id_of

    out_dir = tmp_path / "out"
    run = Pipeline().run(batch_dir, out_dir)
    gibberish = {r.source_file_name: r for r in run.records}["d_gibberish.pdf"]

    _corrections_csv(
        tmp_path / "corrections.csv",
        [(page_id_of(gibberish), "reject", "", "rev.bob")],
    )
    result = apply_corrections(out_dir, tmp_path / "corrections.csv")

    assert result.rejected == 1 and result.reviewed == 0 and result.corrected == 0
    assert result.audit_chain_verified is True
    refreshed = {
        json.loads(line)["source_file_name"]: json.loads(line)
        for line in (out_dir / PAGE_RECORDS_JSONL).read_text(encoding="utf-8").splitlines()
    }
    row = refreshed["d_gibberish.pdf"]
    assert row["review_status"] == "rejected"
    assert row["reviewer_id"] == "rev.bob"
    # A rejected page is a final decision -> not in the refreshed review queue.
    queued = {
        json.loads(line)["source_file_name"]
        for line in (out_dir / REVIEW_QUEUE_JSONL).read_text(encoding="utf-8").splitlines()
    }
    assert "d_gibberish.pdf" not in queued
    writer = AuditWriter(out_dir / AUDIT_DB)
    try:
        assert [e.action for e in writer.all_entries()].count("rejected") == 1
        assert writer.verify_chain() is True
    finally:
        writer.close()


def test_reset_review_undoes_a_correction(batch_dir, tmp_path):
    # E-1 reset: undoing a correction restores the page's ORIGINAL type/family
    # (from the run's immutable snapshot), returns it to the review queue, drops
    # the E-2 label so it can't teach the undone change, and audits the undo.
    from backend.corrections import CorrectionsStore
    from backend.orchestrator import CORRECTIONS_DB, apply_corrections, reset_review
    from backend.review import page_id_of

    out_dir = tmp_path / "out"
    run = Pipeline().run(batch_dir, out_dir)
    gibberish = {r.source_file_name: r for r in run.records}["d_gibberish.pdf"]
    pid = page_id_of(gibberish)
    orig_type, orig_family = gibberish.document_type, gibberish.document_family

    _corrections_csv(
        tmp_path / "corrections.csv",
        [(pid, "correct", "Member Inquiry", "rev.alice")],
    )
    corrected = apply_corrections(out_dir, tmp_path / "corrections.csv")
    row = next(r for r in corrected.records if page_id_of(r) == pid)
    assert row.review_status is ReviewStatus.REVIEWED and row.document_type == "Member Inquiry"
    store = CorrectionsStore(out_dir / CORRECTIONS_DB)
    try:
        assert store.get(pid) is not None  # the correction was stored (E-2)
    finally:
        store.close()

    result = reset_review(out_dir, pid, reviewer_id="rev.carol")

    back = next(r for r in result.records if page_id_of(r) == pid)
    assert back.review_status is ReviewStatus.NEEDS_REVIEW
    assert back.document_type == orig_type
    assert back.document_family == orig_family  # exception-class family restored too
    assert back.reviewer_id is None and back.review_timestamp is None
    assert result.audit_chain_verified is True

    store = CorrectionsStore(out_dir / CORRECTIONS_DB)
    try:
        assert store.get(pid) is None  # undone label dropped from the E-2 dataset
    finally:
        store.close()

    queued = {
        json.loads(line)["source_file_name"]
        for line in (out_dir / REVIEW_QUEUE_JSONL).read_text(encoding="utf-8").splitlines()
    }
    assert "d_gibberish.pdf" in queued  # back in the refreshed queue

    writer = AuditWriter(out_dir / AUDIT_DB)
    try:
        actions = [e.action for e in writer.all_entries()]
        # Append-only: the correction event remains; the reset is a NEW event.
        assert actions.count("reset") == 1 and actions.count("corrected") == 1
        assert writer.verify_chain() is True
    finally:
        writer.close()


def test_reset_review_undoes_a_rejection(batch_dir, tmp_path):
    # E-1 reset over an E-3 reject: the page returns to needs_review, type intact.
    from backend.orchestrator import apply_corrections, reset_review
    from backend.review import page_id_of

    out_dir = tmp_path / "out"
    run = Pipeline().run(batch_dir, out_dir)
    gibberish = {r.source_file_name: r for r in run.records}["d_gibberish.pdf"]
    pid = page_id_of(gibberish)
    orig_type = gibberish.document_type

    _corrections_csv(tmp_path / "corrections.csv", [(pid, "reject", "", "rev.bob")])
    rejected = apply_corrections(out_dir, tmp_path / "corrections.csv")
    assert next(r for r in rejected.records if page_id_of(r) == pid).review_status is ReviewStatus.REJECTED

    result = reset_review(out_dir, pid, reviewer_id="rev.carol")
    back = next(r for r in result.records if page_id_of(r) == pid)
    assert back.review_status is ReviewStatus.NEEDS_REVIEW
    assert back.document_type == orig_type
    assert result.audit_chain_verified is True
    writer = AuditWriter(out_dir / AUDIT_DB)
    try:
        assert [e.action for e in writer.all_entries()].count("reset") == 1
    finally:
        writer.close()


def test_reset_review_rejects_an_unreviewed_page(batch_dir, tmp_path):
    # Nothing to undo on a page still awaiting review -> a clear error, no change.
    from backend.errors import CorrectionsError
    from backend.orchestrator import reset_review
    from backend.review import page_id_of

    out_dir = tmp_path / "out"
    run = Pipeline().run(batch_dir, out_dir)
    needs = next(r for r in run.records if r.review_status is ReviewStatus.NEEDS_REVIEW)
    with pytest.raises(CorrectionsError, match="nothing to reset"):
        reset_review(out_dir, page_id_of(needs), reviewer_id="rev.carol")


def test_run_writes_page_text_sidecar_and_feeds_correction_snippet(batch_dir, tmp_path):
    # E-2 end-to-end: the run writes page_text.jsonl, and a later correction over
    # that run carries the page text into the exported corrections dataset.
    from backend.orchestrator import (
        PAGE_TEXT_JSONL,
        apply_corrections,
        export_corrections,
        load_page_texts,
    )
    from backend.review import page_id_of

    out_dir = tmp_path / "out"
    run = Pipeline().run(batch_dir, out_dir)
    sidecar = out_dir / PAGE_TEXT_JSONL
    assert sidecar.is_file()
    texts = load_page_texts(sidecar)
    gibberish = {r.source_file_name: r for r in run.records}["d_gibberish.pdf"]
    gid = page_id_of(gibberish)
    assert gid in texts and texts[gid]  # the page's extracted text is captured

    _corrections_csv(
        tmp_path / "corrections.csv",
        [(gid, "correct", "Member Inquiry", "rev.alice")],
    )
    apply_corrections(out_dir, tmp_path / "corrections.csv")

    dest, n = export_corrections(out_dir)
    assert n == 1
    import csv as _csv

    row = next(_csv.DictReader(dest.open(encoding="utf-8", newline="")))
    assert row["true_type"] == "Member Inquiry"
    assert row["text_snippet"]  # non-empty: the feedback dataset now has features
    assert "xqzt" in row["text_snippet"]  # the actual page text


def test_correction_updates_document_family_to_match_new_type(batch_dir, tmp_path):
    """Correcting a page's type moves it to that type's family (E-1). The family
    label the UI shows and the always_review_families routing check must follow
    the corrected type, not stay on the pre-correction family."""
    from backend.orchestrator import apply_corrections
    from backend.review import page_id_of

    out_dir = tmp_path / "out"
    run = Pipeline().run(batch_dir, out_dir)
    gibberish = {r.source_file_name: r for r in run.records}["d_gibberish.pdf"]

    _corrections_csv(
        tmp_path / "corrections.csv",
        [(page_id_of(gibberish), "correct", "Member Inquiry", "rev.alice")],
    )
    apply_corrections(out_dir, tmp_path / "corrections.csv")

    refreshed = {
        json.loads(line)["source_file_name"]: json.loads(line)
        for line in (out_dir / PAGE_RECORDS_JSONL).read_text(encoding="utf-8").splitlines()
    }
    row = refreshed["d_gibberish.pdf"]
    assert row["document_type"] == "Member Inquiry"
    # Member Inquiry lives in "Correspondence & Notices" (config/taxonomy.yaml).
    assert row["document_family"] == "Correspondence & Notices"


def test_apply_corrections_is_atomic_on_invalid_rows(batch_dir, tmp_path):
    from backend.errors import CorrectionsError
    from backend.orchestrator import apply_corrections
    from backend.review import page_id_of

    out_dir = tmp_path / "out"
    run = Pipeline().run(batch_dir, out_dir)
    good = page_id_of(run.records[0])
    _corrections_csv(
        tmp_path / "bad.csv",
        [(good, "confirm", "", "rev.a"), ("nope#p9", "correct", "NotAType", "rev.a")],
    )
    with pytest.raises(CorrectionsError):
        apply_corrections(out_dir, tmp_path / "bad.csv")
    # Nothing applied: queue file unchanged (still holds every needs_review page).
    queue_lines = (out_dir / REVIEW_QUEUE_JSONL).read_text(encoding="utf-8").splitlines()
    assert len(queue_lines) == run.needs_review


def test_cli_review_happy_and_error_paths(batch_dir, tmp_path, capsys, monkeypatch):
    from backend.auth.store import UserStore
    from backend.review import page_id_of

    out_dir = tmp_path / "out"
    run = Pipeline().run(batch_dir, out_dir)
    corr = _corrections_csv(
        tmp_path / "corrections.csv",
        [(page_id_of(run.records[0]), "confirm", "", "rev.bob")],
    )
    # M/T6: `docsort review` requires a validated --actor local account.
    user_db = tmp_path / "users.db"
    monkeypatch.setenv("DOCSORT_USER_DB", str(user_db))
    seed = UserStore(user_db)
    seed.create_user("rev.bob", "seed-pass-123", "reviewer")
    seed.close()

    assert cli_main([
        "review", "--output", str(out_dir), "--corrections", str(corr), "--actor", "rev.bob",
    ]) == 0
    assert "correction(s) applied" in capsys.readouterr().out

    assert cli_main([
        "review", "--output", str(out_dir),
        "--corrections", str(tmp_path / "missing.csv"), "--actor", "rev.bob",
    ]) == 1
    assert "error:" in capsys.readouterr().err


def test_custom_separator_marker_splits_through_pipeline(tmp_path):
    """G-4/C-2: a client-named divider phrase (config, not code) works through the
    FULL pipeline — the sheet forms its own instance and is recorded SEPARATOR."""
    from backend.config import load_settings

    input_dir = tmp_path / "input"
    input_dir.mkdir()
    single_a = _valid_text_pdf(tmp_path / "a.pdf", "Power of Attorney - attorney-in-fact")
    # Long enough to not read as blank (>= 20 chars), <= 6 words, carries the marker.
    single_sep = _valid_text_pdf(tmp_path / "s.pdf", "DOCUMENT BARCODE SEPARATOR-SHEET 00998877")
    single_b = _valid_text_pdf(tmp_path / "b.pdf", "W-4P withholding certificate for pension")
    writer = PdfWriter()
    for p in (single_a, single_sep, single_b):
        writer.append(PdfReader(str(p)))
    with open(input_dir / "blob.pdf", "wb") as fh:
        writer.write(fh)

    settings = load_settings()
    settings.segment.separator_markers = ["barcode"]  # client-specific divider word
    result = Pipeline(settings=settings).run(input_dir, tmp_path / "out", write_outputs=False)

    assert len(result.instances) == 3  # doc / divider / doc — never merged across
    assert result.records[1].exception_reason is ExceptionReason.SEPARATOR
    assert result.records[0].document_instance_id != result.records[2].document_instance_id
