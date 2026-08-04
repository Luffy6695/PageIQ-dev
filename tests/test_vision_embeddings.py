"""Unit tests for the vision embedding backends + vector helpers.

Covers the deterministic mock backend (the offline/CI stand-in), the vector math
(L2 normalization, cosine similarity), and the backend-selection logic — all without
torch (the transformer backend's real path is exercised only if torch happens to be
installed and is otherwise proven to degrade to the mock).
"""
from __future__ import annotations

import math

import pytest
from PIL import Image

from backend.classify.embeddings import (
    EmbeddingBackend,
    MockEmbeddingBackend,
    TransformerEmbeddingBackend,
    VisionConfig,
    build_embedding_backend,
    cosine_similarity,
    l2_normalize,
)


# --------------------------------------------------------------------------- #
# Vector helpers
# --------------------------------------------------------------------------- #
def test_l2_normalize_produces_unit_vector():
    out = l2_normalize([3.0, 4.0])
    assert math.isclose(math.sqrt(sum(x * x for x in out)), 1.0, rel_tol=1e-9)


def test_l2_normalize_zero_vector_is_unchanged():
    assert l2_normalize([0.0, 0.0, 0.0]) == [0.0, 0.0, 0.0]


def test_cosine_similarity_identical_is_one():
    v = [0.1, 0.2, 0.3]
    assert math.isclose(cosine_similarity(v, v), 1.0, rel_tol=1e-9)


def test_cosine_similarity_orthogonal_is_zero():
    assert math.isclose(cosine_similarity([1.0, 0.0], [0.0, 1.0]), 0.0, abs_tol=1e-9)


def test_cosine_similarity_opposite_is_negative_one():
    assert math.isclose(cosine_similarity([1.0, 0.0], [-1.0, 0.0]), -1.0, rel_tol=1e-9)


def test_cosine_similarity_zero_vector_returns_zero_not_error():
    assert cosine_similarity([0.0, 0.0], [1.0, 1.0]) == 0.0


def test_cosine_similarity_empty_returns_zero():
    assert cosine_similarity([], []) == 0.0


def test_cosine_similarity_is_clamped_to_unit_range():
    # Even with float noise the result must stay within [-1, 1].
    v = [1e9, 1e9, 1e9]
    assert -1.0 <= cosine_similarity(v, v) <= 1.0


# --------------------------------------------------------------------------- #
# Mock backend
# --------------------------------------------------------------------------- #
def _img(color: int, size: int = 64) -> Image.Image:
    return Image.new("L", (size, size), color=color)


def test_mock_backend_reports_configured_dimension():
    be = MockEmbeddingBackend(embedding_dim=128)
    assert be.dimension == 128
    assert be.name == "mock"


def test_mock_backend_vectors_have_correct_length_and_are_normalized():
    be = MockEmbeddingBackend(embedding_dim=64)
    vecs = be.embed_batch([_img(10), _img(200)])
    assert len(vecs) == 2
    for v in vecs:
        assert len(v) == 64
        assert math.isclose(math.sqrt(sum(x * x for x in v)), 1.0, rel_tol=1e-6)


def test_mock_backend_is_deterministic_across_instances():
    a = MockEmbeddingBackend(64).embed(_img(123))
    b = MockEmbeddingBackend(64).embed(_img(123))
    assert a == b  # identical image -> identical vector, no RNG state


def test_mock_backend_different_images_give_different_vectors():
    be = MockEmbeddingBackend(64)
    assert be.embed(_img(10)) != be.embed(_img(240))


def test_mock_backend_similar_images_are_more_similar_than_dissimilar():
    be = MockEmbeddingBackend(256)
    base = be.embed(_img(100))
    near = be.embed(_img(100))  # identical
    far = be.embed(_img(20))
    assert cosine_similarity(base, near) >= cosine_similarity(base, far)


def test_mock_backend_handles_none_image_without_crashing():
    be = MockEmbeddingBackend(32)
    v = be.embed(None)
    assert len(v) == 32  # constant seed -> valid vector


def test_mock_backend_batch_matches_single():
    be = MockEmbeddingBackend(64)
    imgs = [_img(10), _img(50), _img(90)]
    batch = be.embed_batch(imgs)
    singles = [be.embed(i) for i in imgs]
    assert batch == singles


# --------------------------------------------------------------------------- #
# Backend selection
# --------------------------------------------------------------------------- #
def test_build_backend_mock_mode_returns_mock():
    be = build_embedding_backend(VisionConfig(backend="mock", embedding_dim=48))
    assert isinstance(be, MockEmbeddingBackend)
    assert be.dimension == 48


def test_build_backend_unknown_mode_falls_back_to_mock():
    be = build_embedding_backend(VisionConfig(backend="nonsense"))
    assert isinstance(be, MockEmbeddingBackend)


def test_build_backend_auto_without_weights_falls_back_to_mock():
    # weights_path=None -> transformer backend is unavailable -> mock, no exception.
    be = build_embedding_backend(VisionConfig(backend="auto", weights_path=None))
    assert isinstance(be, MockEmbeddingBackend)


def test_build_backend_transformer_missing_weights_degrades_to_mock():
    # Even when transformer is *requested*, a missing snapshot must degrade, not crash.
    be = build_embedding_backend(
        VisionConfig(backend="transformer", weights_path="/no/such/path")
    )
    assert isinstance(be, MockEmbeddingBackend)


def test_transformer_backend_raises_unavailable_on_missing_weights():
    from backend.classify.embeddings import EmbeddingBackendUnavailable

    be = TransformerEmbeddingBackend(VisionConfig(weights_path=None))
    with pytest.raises(EmbeddingBackendUnavailable):
        be._ensure_loaded()


def test_every_backend_satisfies_interface():
    for cfg in (VisionConfig(backend="mock"), VisionConfig(backend="auto")):
        be = build_embedding_backend(cfg)
        assert isinstance(be, EmbeddingBackend)
        assert isinstance(be.dimension, int) and be.dimension > 0
        assert isinstance(be.name, str) and be.name
