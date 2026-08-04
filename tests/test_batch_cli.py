"""K-1 CLI tests — the ``docsort-batch`` start/resume/status/interrupt commands.

Drives the argparse entry point (:func:`backend.batch.runner.main`) against a
per-test SQLite state DB and generated text-layer PDFs, asserting exit codes and
the status output shape (AC5). Uses a small real batch so no OCR binary is needed.
"""
from __future__ import annotations

from pathlib import Path

import pytest
from pypdf import PdfReader, PdfWriter

from backend.batch.runner import main
from tests.test_extract_documents import _valid_text_pdf


@pytest.fixture()
def input_dir(tmp_path: Path) -> Path:
    d = tmp_path / "input"
    d.mkdir()
    writer = PdfWriter()
    for i in range(3):
        single = _valid_text_pdf(tmp_path / f".p{i}.pdf", f"service retirement page {i}")
        writer.append(PdfReader(str(single)))
    with open(d / "a.pdf", "wb") as fh:
        writer.write(fh)
    return d


def _common(tmp_path: Path) -> list[str]:
    return ["--state-db", str(tmp_path / "state.db")]


def test_start_then_status(tmp_path, input_dir, monkeypatch, capsys):
    monkeypatch.setenv("BATCH_WORKER_COUNT", "2")
    monkeypatch.setenv("BATCH_RUN_DIR", str(tmp_path / "runs"))

    rc = main(["start", "--input", str(input_dir), "--run-id", "cli1", *_common(tmp_path)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "3/3 done" in out
    assert "pages/hour" in out

    rc = main(["status", "--run-id", "cli1", *_common(tmp_path)])
    assert rc == 0
    status_out = capsys.readouterr().out
    # AC5: total, done, pending, quarantined, worker_count, elapsed all present.
    for field in (
        "total pages", "done", "pending", "quarantined", "worker_count", "elapsed",
        "pages/hour",
    ):
        assert field in status_out
    assert "[completed]" in status_out


def test_resume_completed_run_is_rejected(tmp_path, input_dir, monkeypatch, capsys):
    """O-2 supersedes the K-1 behavior this test used to pin.

    Under K-1, resuming a completed run exited 0 as a silent no-op. O-2 (Task 3 /
    TC-O2-06) rejects it instead: an operator who resumes the wrong run id must be
    told, not handed a success that did nothing. Full coverage of the invalid-target
    rules lives in tests/test_o2_checkpoint_resume.py.
    """
    monkeypatch.setenv("BATCH_RUN_DIR", str(tmp_path / "runs"))
    assert main(["start", "--input", str(input_dir), "--run-id", "cli2", *_common(tmp_path)]) == 0
    capsys.readouterr()
    assert main(["resume", "--run-id", "cli2", *_common(tmp_path)]) == 1
    assert "already completed" in capsys.readouterr().err


def test_interrupt_then_resume(tmp_path, input_dir, monkeypatch):
    monkeypatch.setenv("BATCH_RUN_DIR", str(tmp_path / "runs"))
    assert main(["start", "--input", str(input_dir), "--run-id", "cli3", *_common(tmp_path)]) == 0
    assert main(["interrupt", "--run-id", "cli3", *_common(tmp_path)]) == 0
    assert main(["resume", "--run-id", "cli3", *_common(tmp_path)]) == 0


def test_status_unknown_run_errors(tmp_path):
    assert main(["status", "--run-id", "nope", *_common(tmp_path)]) == 1


def test_invalid_worker_count_exits_2(tmp_path, input_dir, monkeypatch):
    monkeypatch.setenv("BATCH_WORKER_COUNT", "0")
    rc = main(["start", "--input", str(input_dir), "--run-id", "bad", *_common(tmp_path)])
    assert rc == 2
