"""INT (#38) — full end-to-end system validation.

One continuous operator workflow across EVERY subsystem, via the real CLI:

    run (batch -> all artifacts) -> re-run (idempotent) -> review (corrections)
    -> corrections store/dataset (E-2) -> score (G-3, with below-target flags)

Each stage asserts on the actual files a deployment produces, so this suite
validates the system as the client will operate it — not just the modules.
(The Docker leg of #38 lives in tests/test_g2_offline.py, gated on a daemon.)
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from pypdf import PdfReader, PdfWriter

from backend.cli import main as cli_main
from backend.corrections import CorrectionsStore
from backend.orchestrator import (
    AUDIT_DB,
    PAGE_RECORDS_CSV,
    PAGE_RECORDS_JSONL,
    REVIEW_QUEUE_JSONL,
)
from tests.test_extract_documents import _valid_text_pdf

FROZEN_TS = "2026-07-04T12:00:00+00:00"


@pytest.fixture()
def batch(tmp_path: Path) -> dict:
    """A mixed operator batch: multi-page doc, sensitive form, junk, corrupt file."""
    input_dir = tmp_path / "input"
    input_dir.mkdir()

    writer = PdfWriter()
    for n in (1, 2):
        page = _valid_text_pdf(
            tmp_path / f".r{n}.pdf",
            f"Application for Service Retirement - Page {n} of 2 - service retirement",
        )
        writer.append(PdfReader(str(page)))
    with open(input_dir / "retirement.pdf", "wb") as fh:
        writer.write(fh)

    _valid_text_pdf(input_dir / "poa.pdf", "Power of Attorney - attorney-in-fact")
    _valid_text_pdf(input_dir / "junk.pdf", "zzqqx wvvt unclassifiable content")
    (input_dir / "broken.pdf").write_bytes(b"%PDF-1.7 nope")

    return {"input": input_dir, "out": tmp_path / "out", "tmp": tmp_path}


def test_full_system_workflow(batch, capsys, monkeypatch):
    input_dir, out_dir, tmp = batch["input"], batch["out"], batch["tmp"]

    # M/T6: `docsort review` requires a validated local actor; the corrections.csv
    # reviewer_id column is no longer trusted. Seed the account and pass --actor.
    from backend.auth.store import UserStore

    user_db = tmp / "users.db"
    monkeypatch.setenv("DOCSORT_USER_DB", str(user_db))
    _seed = UserStore(user_db)
    _seed.create_user("rev.int", "seed-pass-123", "reviewer")
    _seed.close()

    # ---- 1) Batch run: every artifact written, exit 0 -----------------------
    assert cli_main([
        "run", "--input", str(input_dir), "--output", str(out_dir),
        "--run-timestamp", FROZEN_TS,
    ]) == 0
    capsys.readouterr()
    for artifact in (
        PAGE_RECORDS_CSV, PAGE_RECORDS_JSONL, REVIEW_QUEUE_JSONL,
        "rollup.csv", "rollup.jsonl", "ingest_errors.json", AUDIT_DB,
    ):
        assert (out_dir / artifact).is_file(), f"missing {artifact}"

    records = [
        json.loads(line)
        for line in (out_dir / PAGE_RECORDS_JSONL).read_text(encoding="utf-8").splitlines()
    ]
    assert len(records) == 4  # 2 + 1 + 1; broken.pdf -> error manifest
    errors = json.loads((out_dir / "ingest_errors.json").read_text(encoding="utf-8"))
    assert errors[0]["path"].endswith("broken.pdf")

    # The 2-page retirement form is ONE instance in the rollup (F-2 / 04 §4.4).
    rollup_rows = (out_dir / "rollup.csv").read_text(encoding="utf-8").splitlines()
    retirement_rollup = [r for r in rollup_rows if "Service Retirement Application" in r]
    assert len(retirement_rollup) == 1 and ",1-2,2," in retirement_rollup[0]

    # ---- 2) Re-run with the same frozen timestamp: byte-identical (F-3) -----
    out_b = tmp / "out_b"
    assert cli_main([
        "run", "--input", str(input_dir), "--output", str(out_b),
        "--run-timestamp", FROZEN_TS,
    ]) == 0
    capsys.readouterr()
    for artifact in (PAGE_RECORDS_CSV, PAGE_RECORDS_JSONL, REVIEW_QUEUE_JSONL, "rollup.csv"):
        assert (out_dir / artifact).read_bytes() == (out_b / artifact).read_bytes(), artifact

    # ---- 3) Review: correct the junk page, confirm the PoA (E-1) ------------
    junk = next(r for r in records if r["source_file_name"] == "junk.pdf")
    poa = next(r for r in records if r["source_file_name"] == "poa.pdf")
    corrections = tmp / "corrections.csv"
    corrections.write_text(
        "page_id,action,corrected_type,reviewer_id\n"
        f"{junk['source_file_id']}#p{junk['source_page_number']},correct,Member Inquiry,rev.int\n"
        f"{poa['source_file_id']}#p{poa['source_page_number']},confirm,,rev.int\n",
        encoding="utf-8",
    )
    assert cli_main([
        "review", "--output", str(out_dir), "--corrections", str(corrections), "--actor", "rev.int",
    ]) == 0
    out_text = capsys.readouterr().out
    assert "2 correction(s) applied" in out_text

    refreshed = {
        json.loads(line)["source_file_name"]: json.loads(line)
        for line in (out_dir / PAGE_RECORDS_JSONL).read_text(encoding="utf-8").splitlines()
    }
    assert refreshed["junk.pdf"]["document_type"] == "Member Inquiry"
    assert refreshed["junk.pdf"]["review_status"] == "reviewed"
    assert refreshed["poa.pdf"]["review_status"] == "reviewed"

    # ---- 4) Corrections store (E-2): persisted + dataset export -------------
    store = CorrectionsStore(out_dir / "corrections.db")
    try:
        assert store.count() == 2  # one row per corrected page (upsert semantics)
    finally:
        store.close()
    assert cli_main(["corrections", "--output", str(out_dir)]) == 0
    capsys.readouterr()
    dataset = (out_dir / "corrections.csv").read_text(encoding="utf-8").splitlines()
    assert dataset[0] == "page_id,text_snippet,true_type"
    assert any("Member Inquiry" in row for row in dataset[1:])

    # ---- 5) Score (G-3): joins on page_id, flags below-target types ---------
    truth = tmp / "ground_truth.csv"
    lines = ["page_id,true_type,true_family"]
    for r in records:
        expected = {
            "retirement.pdf": "Service Retirement Application",
            "poa.pdf": "Power of Attorney",
            "junk.pdf": "Member Inquiry",  # matches the reviewer's correction
        }[r["source_file_name"]]
        lines.append(f"{r['source_file_id']}#p{r['source_page_number']},{expected},")
    truth.write_text("\n".join(lines) + "\n", encoding="utf-8")

    score_dir = tmp / "score"
    assert cli_main([
        "score",
        "--predictions", str(out_dir / PAGE_RECORDS_JSONL),
        "--ground-truth", str(truth),
        "--output", str(score_dir),
    ]) == 0
    capsys.readouterr()

    report = json.loads((score_dir / "score_report.json").read_text(encoding="utf-8"))
    assert report["labelled_pages"] == 4
    assert report["overall_accuracy"] == 1.0  # post-correction predictions all match
    assert report["below_target"] == []  # 1.0 everywhere -> nothing flagged
    assert "targets" in report
    assert (score_dir / "score_report.txt").is_file()


def test_duplicates_mixed_scan_and_double_correction(tmp_path, monkeypatch, capsys):
    """Fresh-eyes scenario (#38): duplicate copies of one form, a mixed
    native+scan blob, and the SAME page corrected twice — then assert records,
    rollup, corrections.db (last-write-wins), audit chain, and score report are
    all mutually consistent.

    OCR is deterministically absent (ocr_available forced False), so the scan
    page degrades to empty text -> flagged unreadable -> review, per A-2/G-2
    rules — no Tesseract or Docker needed.
    """
    import backend.extract as extract_mod
    from backend.audit import AuditWriter

    monkeypatch.setattr(extract_mod, "ocr_available", lambda cfg=None: False)

    input_dir = tmp_path / "in"
    input_dir.mkdir()
    # Duplicate copies of the same form (near-identical content, two files).
    _valid_text_pdf(input_dir / "w4p_copy1.pdf", "W-4P withholding certificate copy one")
    _valid_text_pdf(input_dir / "w4p_copy2.pdf", "W-4P withholding certificate copy two")
    # Mixed blob: native text page + image-only (scan) page.
    writer = PdfWriter()
    writer.append(PdfReader(str(_valid_text_pdf(
        tmp_path / ".poa.pdf", "Power of Attorney - attorney-in-fact"))))
    writer.add_blank_page(width=612, height=792)
    with open(input_dir / "mixed.pdf", "wb") as fh:
        writer.write(fh)

    out_dir = tmp_path / "out"
    assert cli_main([
        "run", "--input", str(input_dir), "--output", str(out_dir),
        "--run-timestamp", FROZEN_TS,
    ]) == 0
    capsys.readouterr()

    records = {
        (r["source_file_name"], r["source_page_number"]): r
        for r in map(json.loads,
                     (out_dir / PAGE_RECORDS_JSONL).read_text(encoding="utf-8").splitlines())
    }
    assert len(records) == 4

    # Duplicates: same predicted type, but never merged into one instance.
    c1, c2 = records[("w4p_copy1.pdf", 1)], records[("w4p_copy2.pdf", 1)]
    assert c1["document_type"] == c2["document_type"] == "W-4P"
    assert c1["document_instance_id"] != c2["document_instance_id"]

    # Scan page degrades deterministically to empty text; the segmenter's
    # STRUCTURAL signal wins the exception slot (designed precedence: a page
    # with no text at all is recorded BLANK, not unreadable) and it still
    # lands in review (zero confidence -> low_confidence).
    scan = records[("mixed.pdf", 2)]
    assert scan["exception_reason"] == "blank"
    assert scan["review_status"] == "needs_review"
    assert scan["ocr_quality_score"] is None

    # ---- Correct the SAME page twice (two corrections files) ----------------
    target = records[("w4p_copy1.pdf", 1)]
    page_id = f"{target['source_file_id']}#p{target['source_page_number']}"
    first = tmp_path / "c1.csv"
    first.write_text(
        "page_id,action,corrected_type,reviewer_id\n"
        f"{page_id},correct,Tax Withholding Change,rev.a\n", encoding="utf-8")
    second = tmp_path / "c2.csv"
    second.write_text(
        "page_id,action,corrected_type,reviewer_id\n"
        f"{page_id},correct,Court Order,rev.b\n", encoding="utf-8")
    # M/T6: identity comes from the validated --actor account, not the CSV column.
    # The actors are named to match the file so the downstream assertions still hold.
    from backend.auth.store import UserStore

    user_db = tmp_path / "users.db"
    monkeypatch.setenv("DOCSORT_USER_DB", str(user_db))
    _seed = UserStore(user_db)
    _seed.create_user("rev.a", "seed-pass-123", "reviewer")
    _seed.create_user("rev.b", "seed-pass-123", "reviewer")
    _seed.close()
    assert cli_main([
        "review", "--output", str(out_dir), "--corrections", str(first), "--actor", "rev.a",
    ]) == 0
    assert cli_main([
        "review", "--output", str(out_dir), "--corrections", str(second), "--actor", "rev.b",
    ]) == 0
    capsys.readouterr()

    # Records reflect the LAST correction.
    final = {
        (r["source_file_name"], r["source_page_number"]): r
        for r in map(json.loads,
                     (out_dir / PAGE_RECORDS_JSONL).read_text(encoding="utf-8").splitlines())
    }
    corrected = final[("w4p_copy1.pdf", 1)]
    assert corrected["document_type"] == "Court Order"
    assert corrected["reviewer_id"] == "rev.b"

    # corrections.db: ONE row for the page (upsert last-write-wins), final type.
    store = CorrectionsStore(out_dir / "corrections.db")
    try:
        row = store.get(page_id)
        assert store.count() == 1
        assert row is not None and row.corrected_type == "Court Order"
        assert row.reviewer_id == "rev.b"
    finally:
        store.close()

    # Audit: BOTH corrections retained (append-only), in order, chain intact.
    audit = AuditWriter(out_dir / "audit.db")
    try:
        corrections_trail = audit.query(page_id=page_id, action="corrected")
        assert [e.after_value for e in corrections_trail] == [
            "Tax Withholding Change", "Court Order",
        ]
        # Second correction's before_value chains from the first's after_value.
        assert corrections_trail[1].before_value == "Tax Withholding Change"
        assert audit.verify_chain() is True
    finally:
        audit.close()

    # Rollup instance ids == record instance ids (refresh stayed consistent).
    rollup_ids = {
        row.split(",")[0]
        for row in (out_dir / "rollup.csv").read_text(encoding="utf-8").splitlines()[1:]
    }
    assert rollup_ids == {r["document_instance_id"] for r in final.values()}

    # Score against the FINAL truth: labelled subset fully correct.
    truth = tmp_path / "truth.csv"
    truth.write_text(
        "page_id,true_type,true_family\n"
        f"{page_id},Court Order,\n"
        f"{c2['source_file_id']}#p1,W-4P,\n"
        f"{final[('mixed.pdf', 1)]['source_file_id']}#p1,Power of Attorney,\n",
        encoding="utf-8",
    )
    score_dir = tmp_path / "score"
    assert cli_main([
        "score", "--predictions", str(out_dir / PAGE_RECORDS_JSONL),
        "--ground-truth", str(truth), "--output", str(score_dir),
    ]) == 0
    capsys.readouterr()
    report = json.loads((score_dir / "score_report.json").read_text(encoding="utf-8"))
    assert report["labelled_pages"] == 3
    assert report["overall_accuracy"] == 1.0
    assert report["below_target"] == []
