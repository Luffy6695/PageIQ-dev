"""G-2 — offline execution + container packaging tests.

Two layers of the "no document leaves the environment" guarantee (00 §1, 02 §2.5):

* **Network-blocked execution** — runs the REAL pipeline with every socket
  connection forcibly disabled at the Python layer. Proves the pipeline makes no
  network call of any kind. Runs everywhere (no Docker needed) — this is the
  in-process equivalent of ``docker run --network=none``.
* **Container run** — builds the image and runs the pipeline inside it with
  ``--network=none``. Skipped automatically when Docker is unavailable, and
  gated behind ``RUN_DOCKER_TESTS=1`` because an image build takes minutes —
  run explicitly before a release: ``RUN_DOCKER_TESTS=1 pytest tests/test_g2_offline.py``.
"""
from __future__ import annotations

import os
import shutil
import socket
import subprocess
from pathlib import Path

import pytest

from backend.orchestrator import PAGE_RECORDS_CSV, REVIEW_QUEUE_JSONL, Pipeline
from tests.test_extract_documents import _valid_text_pdf

REPO_ROOT = Path(__file__).resolve().parent.parent


# --------------------------------------------------------------------------- #
# Offline: the pipeline must complete with networking disabled entirely
# --------------------------------------------------------------------------- #
@pytest.fixture()
def no_network(monkeypatch):
    """Forcibly fail ANY socket connection attempt for the duration of a test."""

    def _blocked(*_args, **_kwargs):  # pragma: no cover - hit only on a violation
        raise AssertionError(
            "network access attempted during an offline pipeline run (G-2 violation)"
        )

    monkeypatch.setattr(socket.socket, "connect", _blocked)
    monkeypatch.setattr(socket, "create_connection", _blocked)


def test_pipeline_runs_fully_offline(no_network, tmp_path):
    """G-2 AC: the whole batch (C1..C9) completes with zero network access."""
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    _valid_text_pdf(input_dir / "poa.pdf", "Power of Attorney - attorney-in-fact")
    _valid_text_pdf(input_dir / "w4p.pdf", "W-4P withholding certificate")

    out_dir = tmp_path / "out"
    result = Pipeline().run(input_dir, out_dir)

    assert result.pages_processed == 2
    assert result.audit_chain_verified is True
    assert (out_dir / PAGE_RECORDS_CSV).is_file()
    assert (out_dir / REVIEW_QUEUE_JSONL).is_file()


def test_scoring_runs_fully_offline(no_network, tmp_path):
    """The G-3 harness is equally offline (it is part of the operator workflow)."""
    from backend.scoring import Prediction, score

    report = score(
        [Prediction(page_id="f#p1", document_type="W-4P", review_status="auto_approved")],
        {"f#p1": "W-4P"},
    )
    assert report.overall_accuracy == 1.0


# --------------------------------------------------------------------------- #
# Container: build the image, run the pipeline inside it with --network=none
# --------------------------------------------------------------------------- #
def _docker_ready() -> bool:
    if shutil.which("docker") is None:
        return False
    try:
        probe = subprocess.run(
            ["docker", "info"], capture_output=True, timeout=20
        )
        return probe.returncode == 0
    except Exception:  # noqa: BLE001 - any daemon problem -> not ready
        return False


docker_test = pytest.mark.skipif(
    os.environ.get("RUN_DOCKER_TESTS") != "1" or not _docker_ready(),
    reason="set RUN_DOCKER_TESTS=1 with a running Docker daemon (image build takes minutes)",
)


@docker_test
def test_container_runs_pipeline_with_network_none(tmp_path):
    """G-2 acceptance: containerized batch completes offline and writes outputs."""
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    input_dir.mkdir()
    output_dir.mkdir()
    _valid_text_pdf(input_dir / "poa.pdf", "Power of Attorney - attorney-in-fact")

    build = subprocess.run(
        ["docker", "build", "-t", "pageiq-test", str(REPO_ROOT)],
        capture_output=True, text=True, timeout=900,
    )
    assert build.returncode == 0, f"docker build failed:\n{build.stderr[-2000:]}"

    run = subprocess.run(
        [
            "docker", "run", "--rm", "--network=none",
            "-v", f"{input_dir}:/data/input",
            "-v", f"{output_dir}:/data/output",
            "pageiq-test", "run", "--input", "/data/input", "--output", "/data/output",
        ],
        capture_output=True, text=True, timeout=300,
    )
    assert run.returncode == 0, f"container run failed:\n{run.stderr[-2000:]}"
    assert (output_dir / PAGE_RECORDS_CSV).is_file()
    assert (output_dir / "audit.db").is_file()
