"""G-1 / F-3 — Integration test: end-to-end CLI execution.

Drives the REAL product entry point — ``docsort run`` (the ``pageiq`` console
script, ``backend.cli.main``) — over folders of PDF blobs and asserts the
end-to-end contract, covering:

G-1 (one-command batch run):
  * exit 0 on success; all expected output files generated;
  * outputs conform to the spec (04 §4.1/4.3/4.4/4.5): CSV headers, JSONL
    re-validates, rollup per instance, review queue = needs_review pages, audit
    chain verifies, corrupt files recorded in the error manifest;
  * progress + summary to stdout;
  * missing / invalid input -> exit 1 with a clear error; no partial output.

F-3 (re-runnable & idempotent):
  * same input + pinned run timestamp -> byte-identical outputs (every file);
  * a default re-run is deterministic except for the intended volatile field
    (classified_at), proving the ONLY nondeterminism is the run timestamp.

Most fixtures are generated text-layer PDFs (native-text deterministic — no OCR
binary required). The shipped ``test.docs/`` fixture (four real synthetic blobs)
is exercised directly as the "canonical fixture classifies real pages" case; a
separate ``tmp_path`` empty dir covers the empty-input case.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from pypdf import PdfReader, PdfWriter

from backend.audit import AuditWriter
from backend.cli import main as cli_main
from backend.export import ROLLUP_CSV, ROLLUP_JSONL, SPEC_04_FIELDNAMES
from backend.models import PageRecord
from backend.orchestrator import (
    AUDIT_DB,
    INGEST_ERRORS_JSON,
    PAGE_RECORDS_CSV,
    PAGE_RECORDS_JSONL,
    REVIEW_QUEUE_JSONL,
)

from tests.test_extract_documents import _valid_text_pdf

REPO_ROOT = Path(__file__).resolve().parent.parent
# The canonical smoke-test fixture: four synthetic blobs + answer key + a
# ready-to-score ground_truth.csv. Also the default input_dir (V11-M-1).
SHIPPED_FIXTURE = REPO_ROOT / "test.docs"

# A fixed run timestamp so re-runs are byte-identical (F-3). ISO-8601.
FROZEN_TS = "2026-07-03T12:00:00+00:00"

# Every file a successful batch run must produce (G-1: "writes ALL outputs").
EXPECTED_OUTPUTS = (
    PAGE_RECORDS_CSV,
    PAGE_RECORDS_JSONL,
    ROLLUP_CSV,
    ROLLUP_JSONL,
    REVIEW_QUEUE_JSONL,
    INGEST_ERRORS_JSON,
    AUDIT_DB,
)


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
def _multi_page_text_pdf(path: Path, texts: list[str], scratch: Path) -> Path:
    """A multi-page PDF with a real text layer on every page."""
    writer = PdfWriter()
    for i, text in enumerate(texts):
        single = _valid_text_pdf(scratch / f".pg-{path.stem}-{i}.pdf", text)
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
    # Corrupt PDF -> error manifest, batch continues (C1 regression).
    (input_dir / "c_broken.pdf").write_bytes(b"%PDF-1.7 not a real pdf")
    # Unrecognizable page -> unknown -> review (B-1 / D-3 regression).
    _valid_text_pdf(input_dir / "d_gibberish.pdf", "xqzt vvwp qqle zzron mmtak")
    return input_dir


def _run_cli(input_dir: Path, out_dir: Path, *, timestamp: str | None = FROZEN_TS) -> int:
    argv = ["run", "--input", str(input_dir), "--output", str(out_dir), "--log-level", "ERROR"]
    if timestamp is not None:
        argv += ["--run-timestamp", timestamp]
    return cli_main(argv)


# --------------------------------------------------------------------------- #
# G-1 — the one-command batch run: exit 0 + all outputs + progress
# --------------------------------------------------------------------------- #
def test_cli_run_exits_zero_and_writes_all_outputs(batch_dir, tmp_path):
    out_dir = tmp_path / "out"
    assert _run_cli(batch_dir, out_dir) == 0
    for name in EXPECTED_OUTPUTS:
        assert (out_dir / name).is_file(), f"missing expected output: {name}"


def test_cli_run_reports_progress_and_summary_to_stdout(batch_dir, tmp_path, capsys, caplog):
    # G-1: "Progress to stdout." The stage lines are emitted via logging (the CLI
    # streams them to stdout); the final summary + output paths are printed.
    #
    # S-1 changed the FORM of those stage lines — the "[1-2/6]"…"[6/6]" counters
    # became named structured events (pipeline.start … pipeline.done), so a log
    # aggregator can filter on a stable event name instead of parsing prose. The
    # G-1 requirement is unchanged and still asserted here: the run reports its
    # progress stage by stage.
    import logging

    with caplog.at_level(logging.INFO):
        code = cli_main(["run", "--input", str(batch_dir), "--output", str(tmp_path / "out")])
    assert code == 0
    for event in (
        "pipeline.start",
        "pipeline.extracted",
        "pipeline.classified",
        "pipeline.segmented",
        "pipeline.tagged",
        "pipeline.routed",
        "pipeline.done",
    ):
        assert event in caplog.text, f"missing stage progress event {event!r}"

    out = capsys.readouterr().out
    assert "page(s)" in out and "review" in out          # summary line
    assert PAGE_RECORDS_CSV in out                        # output paths listed


# --------------------------------------------------------------------------- #
# G-1 — output contents conform to the spec (04)
# --------------------------------------------------------------------------- #
def test_cli_outputs_conform_to_spec(batch_dir, tmp_path):
    out_dir = tmp_path / "out"
    assert _run_cli(batch_dir, out_dir) == 0

    # CSV header is exactly the spec-04 field names in order (F-1).
    csv_lines = (out_dir / PAGE_RECORDS_CSV).read_text(encoding="utf-8").splitlines()
    assert csv_lines[0].split(",") == SPEC_04_FIELDNAMES

    # Every JSONL line re-validates against the D-1 PageRecord schema.
    jsonl_lines = (out_dir / PAGE_RECORDS_JSONL).read_text(encoding="utf-8").splitlines()
    records = [PageRecord.model_validate_json(line) for line in jsonl_lines]
    assert len(records) == 5  # 3 (retirement) + 1 (beneficiary) + 1 (gibberish)
    assert len(records) == len(csv_lines) - 1  # CSV rows match record count

    # Rollup: one row per document instance, header starts with the instance id (04 §4.4).
    rollup_lines = (out_dir / ROLLUP_CSV).read_text(encoding="utf-8").splitlines()
    assert rollup_lines[0].split(",")[0] == "document_instance_id"
    assert len({r.document_instance_id for r in records}) == len(rollup_lines) - 1

    # Review queue holds EXACTLY the needs_review pages, none dropped (D-3).
    queue_lines = (out_dir / REVIEW_QUEUE_JSONL).read_text(encoding="utf-8").splitlines()
    needs_review = [r for r in records if r.review_status.value == "needs_review"]
    assert len(queue_lines) == len(needs_review)
    # Each queue row carries a ready-to-use page_id = <source_file_id>#p<page>
    # (V11-M-1) so a reviewer can copy it straight into corrections.csv.
    for line in queue_lines:
        row = json.loads(line)
        assert row["page_id"] == f"{row['source_file_id']}#p{row['source_page_number']}"

    # Error manifest records the corrupt file; batch still produced the rest (C1).
    manifest = json.loads((out_dir / INGEST_ERRORS_JSON).read_text(encoding="utf-8"))
    assert any(e["path"].endswith("c_broken.pdf") for e in manifest)

    # Audit log: one classify event per page, hash chain intact (E-3 / 04 §4.5).
    writer = AuditWriter(out_dir / AUDIT_DB)
    try:
        entries = writer.all_entries()
        assert len(entries) == len(records)
        assert all(e.action == "classified" for e in entries)
        assert writer.verify_chain() is True
    finally:
        writer.close()

    # PII stays off by default in a batch run (D-2).
    assert all(r.member_identifier is None and r.member_name is None for r in records)


# --------------------------------------------------------------------------- #
# F-3 — idempotency: same input + pinned timestamp -> byte-identical outputs
# --------------------------------------------------------------------------- #
def test_cli_rerun_is_byte_identical_with_pinned_timestamp(batch_dir, tmp_path):
    out_a, out_b = tmp_path / "a", tmp_path / "b"
    assert _run_cli(batch_dir, out_a) == 0
    assert _run_cli(batch_dir, out_b) == 0
    for name in EXPECTED_OUTPUTS:
        assert (out_a / name).read_bytes() == (out_b / name).read_bytes(), (
            f"{name} not byte-identical across re-runs"
        )


def test_cli_default_rerun_is_deterministic_except_timestamp(batch_dir, tmp_path):
    """Without a pinned timestamp the only difference is classified_at — proving
    the run has no other nondeterminism (ids, ordering, content all stable)."""
    out_a, out_b = tmp_path / "a", tmp_path / "b"
    assert _run_cli(batch_dir, out_a, timestamp=None) == 0
    assert _run_cli(batch_dir, out_b, timestamp=None) == 0

    def _records_without_ts(out_dir: Path) -> list[dict]:
        rows = []
        for line in (out_dir / PAGE_RECORDS_JSONL).read_text(encoding="utf-8").splitlines():
            obj = json.loads(line)
            obj.pop("classified_at", None)
            rows.append(obj)
        return rows

    assert _records_without_ts(out_a) == _records_without_ts(out_b)
    # Rollup + error manifest carry no timestamp -> byte-identical even unpinned.
    for name in (ROLLUP_CSV, ROLLUP_JSONL, INGEST_ERRORS_JSON):
        assert (out_a / name).read_bytes() == (out_b / name).read_bytes(), name


def test_cli_rerun_overwrites_not_appends(batch_dir, tmp_path):
    out_dir = tmp_path / "out"
    _run_cli(batch_dir, out_dir)
    first = (out_dir / PAGE_RECORDS_JSONL).read_text(encoding="utf-8")
    _run_cli(batch_dir, out_dir)  # same path, same input
    second = (out_dir / PAGE_RECORDS_JSONL).read_text(encoding="utf-8")
    assert second == first
    assert second.count("\n") == 5  # 5 records, not doubled to 10


# --------------------------------------------------------------------------- #
# G-1 — missing / invalid input exits 1 with a clear error; no partial output
# --------------------------------------------------------------------------- #
def test_cli_missing_input_exits_one_and_reports_error(tmp_path, capsys):
    code = cli_main(["run", "--input", str(tmp_path / "nope"), "--output", str(tmp_path / "out")])
    assert code == 1
    err = capsys.readouterr().err
    assert "error:" in err
    assert "not found" in err.lower()


def test_cli_input_that_is_a_file_exits_one(tmp_path, capsys):
    bogus = tmp_path / "a_file.pdf"
    bogus.write_bytes(b"%PDF-1.4 not a directory")
    code = cli_main(["run", "--input", str(bogus), "--output", str(tmp_path / "out")])
    assert code == 1
    assert "error:" in capsys.readouterr().err


def test_cli_failure_leaves_no_partial_output(tmp_path):
    out_dir = tmp_path / "out"
    code = cli_main(["run", "--input", str(tmp_path / "missing"), "--output", str(out_dir)])
    assert code == 1
    # The run aborts before any write, so the output dir is never created.
    assert not out_dir.exists()


def test_cli_invalid_run_timestamp_is_rejected(batch_dir, tmp_path):
    with pytest.raises(SystemExit):  # argparse rejects a non-ISO timestamp
        cli_main([
            "run", "--input", str(batch_dir), "--output", str(tmp_path / "out"),
            "--run-timestamp", "not-a-timestamp",
        ])


# --------------------------------------------------------------------------- #
# Regression — corrupt file, empty input, and the shipped fixture
# --------------------------------------------------------------------------- #
def test_cli_corrupt_pdf_recorded_and_batch_continues(batch_dir, tmp_path):
    out_dir = tmp_path / "out"
    assert _run_cli(batch_dir, out_dir) == 0
    # The corrupt file is reported...
    manifest = json.loads((out_dir / INGEST_ERRORS_JSON).read_text(encoding="utf-8"))
    assert [e["path"].split("\\")[-1].split("/")[-1] for e in manifest] == ["c_broken.pdf"]
    # ...and the readable pages still produced records (batch not aborted).
    records = (out_dir / PAGE_RECORDS_JSONL).read_text(encoding="utf-8").splitlines()
    assert len(records) == 5


def test_cli_empty_input_dir_exits_zero_and_is_idempotent(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    out_a, out_b = tmp_path / "a", tmp_path / "b"
    assert _run_cli(empty, out_a) == 0
    assert _run_cli(empty, out_b) == 0
    for name in EXPECTED_OUTPUTS:
        assert (out_a / name).is_file()
        assert (out_a / name).read_bytes() == (out_b / name).read_bytes(), name


def test_cli_run_against_shipped_fixture_classifies_real_pages(tmp_path):
    """Execute `pageiq run` against the shipped canonical fixture (test.docs/).
    It ships four real synthetic blobs (37 pages total), so the run completes
    (exit 0), writes a full set of outputs, and produces one record per page with
    no ingest errors (V11-M-1: the default fixture classifies real pages)."""
    out_dir = tmp_path / "out"
    assert SHIPPED_FIXTURE.is_dir()
    assert _run_cli(SHIPPED_FIXTURE, out_dir) == 0
    for name in EXPECTED_OUTPUTS:
        assert (out_dir / name).is_file(), f"missing expected output: {name}"
    # Four valid blobs -> 37 page records (answer_key.csv has 37 page rows), no errors.
    records = (out_dir / PAGE_RECORDS_JSONL).read_text(encoding="utf-8").splitlines()
    assert len(records) == 37
    assert json.loads((out_dir / INGEST_ERRORS_JSON).read_text(encoding="utf-8")) == []


def test_shipped_fixture_scores_in_one_command(tmp_path):
    """V11-M-1 (FR-1): run the shipped fixture then score it against the shipped
    ground_truth.csv in one `pageiq score` call — no conversion pre-step."""
    out_dir = tmp_path / "out"
    assert _run_cli(SHIPPED_FIXTURE, out_dir) == 0

    code = cli_main([
        "score",
        "--predictions", str(out_dir / PAGE_RECORDS_JSONL),
        "--ground-truth", str(SHIPPED_FIXTURE / "ground_truth.csv"),
        "--output", str(out_dir),
    ])
    assert code == 0
    report = json.loads((out_dir / "score_report.json").read_text(encoding="utf-8"))
    # 35 of 37 pages are labelled (2 blank_separator rows are skipped by the
    # ground-truth generator); the join must produce a real, non-empty score.
    assert report["labelled_pages"] == 35
    assert report["overall_accuracy"] > 0.0


def test_shipped_ground_truth_is_reproducible_from_answer_key(tmp_path):
    """V11-M-1 (FR-1 / IT-2): the committed ground_truth.csv is exactly the
    output of scripts/make_ground_truth.py against the shipped blobs+answer key."""
    import subprocess

    regenerated = tmp_path / "ground_truth.csv"
    result = subprocess.run(
        [
            sys.executable, str(REPO_ROOT / "scripts" / "make_ground_truth.py"),
            "--blobs", str(SHIPPED_FIXTURE),
            "--answer-key", str(SHIPPED_FIXTURE / "answer_key.csv"),
            "--out", str(regenerated),
        ],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    committed = (SHIPPED_FIXTURE / "ground_truth.csv").read_text(encoding="utf-8")
    # Compare field-wise (ignore line-ending differences between the committed
    # file and a freshly written one).
    assert regenerated.read_text(encoding="utf-8").splitlines() == committed.splitlines()


def test_physician_medical_ambiguity_is_known_and_tracked(tmp_path):
    """V11-M-2 Stage 1 (RT-1): pin the CURRENT known state of the Physician
    Statement vs Medical Evidence taxonomy ambiguity so the eventual Phase-1
    resolution is visible.

    This is a taxonomy decision awaiting the client, NOT a classifier bug:
      * all four fixture Physician Statement pages classify as Medical Evidence,
        so that type is below target with a Physician->Medical confusion entry;
      * BUT every one of those pages is routed to needs_review (low confidence),
        proving the human-in-the-loop safety net catches them — nothing is
        silently auto-filed wrong.
    When the ambiguity is resolved (docs/context/07 §7.6 D-1), update this test.
    """
    out_dir = tmp_path / "out"
    assert _run_cli(SHIPPED_FIXTURE, out_dir) == 0
    assert cli_main([
        "score",
        "--predictions", str(out_dir / PAGE_RECORDS_JSONL),
        "--ground-truth", str(SHIPPED_FIXTURE / "ground_truth.csv"),
        "--output", str(out_dir),
    ]) == 0
    report = json.loads((out_dir / "score_report.json").read_text(encoding="utf-8"))

    # Known confusion: the Physician Statement true type is entirely predicted as
    # Medical Evidence (×4), so it is flagged below target at 0% accuracy.
    assert report["confusion_matrix"].get("Physician Statement") == {"Medical Evidence": 4}
    assert report["per_type_accuracy"]["Physician Statement"] == 0.0
    assert "Physician Statement" in report["below_target"]

    # Safety net intact: those four pages are all needs_review, never auto-approved.
    records = [
        json.loads(line)
        for line in (out_dir / PAGE_RECORDS_JSONL).read_text(encoding="utf-8").splitlines()
    ]
    medical = [r for r in records if r["document_type"] == "Medical Evidence"]
    assert len(medical) == 4
    assert all(r["review_status"] == "needs_review" for r in medical)
