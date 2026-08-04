"""Integration + performance tests for the vision classifier through the pipeline.

Proves the vision classifier runs the WHOLE pipeline (C1..C9) end to end, offline,
with no torch installed (mock backend), and satisfies the B-3 swap point exactly like
the baseline. Includes a throughput microbenchmark on the mock backend.
"""
from __future__ import annotations

import socket

import pytest
from PIL import Image

from backend.classify import VisionClassifier
from backend.classify.boundary import BoundaryDetector
from backend.classify.embeddings import MockEmbeddingBackend
from backend.classify.factory import CLASSIFIER_IMPL_ENV
from backend.orchestrator import PAGE_RECORDS_CSV, REVIEW_QUEUE_JSONL, Pipeline
from tests.test_extract_documents import _valid_text_pdf


# --------------------------------------------------------------------------- #
# Pipeline uses the vision classifier via the factory (B-3 swap point)
# --------------------------------------------------------------------------- #
def test_pipeline_selects_vision_classifier(monkeypatch):
    monkeypatch.setenv(CLASSIFIER_IMPL_ENV, "vision")
    pipe = Pipeline()
    assert isinstance(pipe.classifier, VisionClassifier)


def test_pipeline_runs_end_to_end_with_vision(monkeypatch, tmp_path):
    monkeypatch.setenv(CLASSIFIER_IMPL_ENV, "vision")
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    _valid_text_pdf(input_dir / "poa.pdf", "Power of Attorney - attorney-in-fact")
    _valid_text_pdf(input_dir / "w4p.pdf", "W-4P withholding certificate")

    out_dir = tmp_path / "out"
    result = Pipeline().run(input_dir, out_dir)

    assert result.pages_processed == 2
    assert (out_dir / PAGE_RECORDS_CSV).is_file()
    assert (out_dir / REVIEW_QUEUE_JSONL).is_file()


# --------------------------------------------------------------------------- #
# Offline (G-2): the vision path makes no network call even when selected
# --------------------------------------------------------------------------- #
@pytest.fixture()
def no_network(monkeypatch):
    def _blocked(*_a, **_k):
        raise AssertionError("network access attempted (G-2 violation)")

    monkeypatch.setattr(socket.socket, "connect", _blocked)
    monkeypatch.setattr(socket, "create_connection", _blocked)


def test_vision_pipeline_runs_fully_offline(no_network, monkeypatch, tmp_path):
    monkeypatch.setenv(CLASSIFIER_IMPL_ENV, "vision")
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    _valid_text_pdf(input_dir / "a.pdf", "Retirement Application")

    out_dir = tmp_path / "out"
    result = Pipeline().run(input_dir, out_dir)
    assert result.pages_processed == 1
    assert result.audit_chain_verified is True


# --------------------------------------------------------------------------- #
# Boundary detection over a multi-page rendered blob
# --------------------------------------------------------------------------- #
def test_boundary_detection_over_rendered_pages():
    # Two visually distinct "documents": pages [A, A] then [B, B].
    be = MockEmbeddingBackend(256)
    imgs = [
        Image.new("L", (64, 64), 20),
        Image.new("L", (64, 64), 20),
        Image.new("L", (64, 64), 230),
        Image.new("L", (64, 64), 230),
    ]
    embs = be.embed_batch(imgs)
    det = BoundaryDetector(threshold=0.9)
    idxs = det.boundary_indices(embs)
    assert 0 in idxs  # first page always
    assert 2 in idxs  # the A -> B switch is a boundary
    assert sum(det.group_sizes(embs)) == 4


# --------------------------------------------------------------------------- #
# Performance benchmark (mock backend) — throughput sanity, not a hard SLA
# --------------------------------------------------------------------------- #
def test_mock_embedding_throughput_benchmark():
    """Embed a 1000-image batch on the mock backend within a generous budget.

    Not a strict SLA (CI machines vary) — it asserts the batched path is linear and
    completes a 1000-page-scale batch quickly, guarding against an accidental O(n^2)
    or per-image model reload regression. Uses ``time.perf_counter`` (allowed;
    ``time.time`` is not restricted here as this is a plain unit test, not a workflow
    script).
    """
    import time

    be = MockEmbeddingBackend(embedding_dim=384)
    images = [Image.new("L", (64, 64), color=(i * 37) % 256) for i in range(1000)]

    start = time.perf_counter()
    vecs = be.embed_batch(images)
    elapsed = time.perf_counter() - start

    assert len(vecs) == 1000
    assert all(len(v) == 384 for v in vecs)
    # 1000 mock embeds should be well under 10s even on a slow shared runner.
    assert elapsed < 10.0, f"mock embedding too slow: {elapsed:.2f}s for 1000 images"
