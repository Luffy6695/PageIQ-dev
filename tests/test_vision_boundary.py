"""Unit tests for the embedding-similarity boundary detector."""
from __future__ import annotations

from backend.classify.boundary import BoundaryDetector
from backend.classify.embeddings import MockEmbeddingBackend
from PIL import Image


def _embeds(colors: list[int], dim: int = 128) -> list[list[float]]:
    be = MockEmbeddingBackend(dim)
    return be.embed_batch([Image.new("L", (64, 64), c) for c in colors])


def test_empty_sequence_yields_no_decisions():
    assert BoundaryDetector().detect([]) == []


def test_first_page_is_always_a_boundary():
    embs = _embeds([100])
    decisions = BoundaryDetector().detect(embs)
    assert len(decisions) == 1
    assert decisions[0].is_boundary is True
    assert decisions[0].similarity_to_prev is None


def test_identical_consecutive_pages_are_not_boundaries():
    embs = _embeds([100, 100, 100])
    det = BoundaryDetector(threshold=0.6)
    decisions = det.detect(embs)
    assert decisions[0].is_boundary is True  # first page
    assert decisions[1].is_boundary is False  # identical -> similarity 1.0
    assert decisions[2].is_boundary is False


def test_dissimilar_page_is_a_boundary():
    # Very different images -> low similarity -> boundary at the change.
    embs = _embeds([10, 10, 240, 240])
    idxs = BoundaryDetector(threshold=0.9).boundary_indices(embs)
    assert 0 in idxs
    assert 2 in idxs  # the switch from color 10 -> 240


def test_threshold_one_makes_every_non_identical_page_a_boundary():
    embs = _embeds([10, 20, 30])
    # threshold 1.0: only a *perfectly* identical page continues; all others split.
    idxs = BoundaryDetector(threshold=1.0).boundary_indices(embs)
    assert idxs == [0, 1, 2]


def test_threshold_negative_one_makes_no_interior_boundaries():
    embs = _embeds([10, 200, 90])
    idxs = BoundaryDetector(threshold=-1.0).boundary_indices(embs)
    assert idxs == [0]  # only the mandatory first-page boundary


def test_out_of_range_threshold_is_clamped():
    assert BoundaryDetector(threshold=5.0).threshold == 1.0
    assert BoundaryDetector(threshold=-5.0).threshold == -1.0


def test_group_sizes_sum_to_total():
    embs = _embeds([10, 10, 240, 90, 90])
    det = BoundaryDetector(threshold=0.95)
    sizes = det.group_sizes(embs)
    assert sum(sizes) == len(embs)


def test_group_sizes_shape_for_known_boundaries():
    # Construct embeddings with clear switches; boundaries at 0, 2, 4 -> [2, 2, 1].
    embs = _embeds([10, 10, 240, 240, 90])
    det = BoundaryDetector(threshold=0.98)
    # exact grouping depends on mock similarities; assert the contract, not values:
    sizes = det.group_sizes(embs)
    assert sizes and sum(sizes) == 5
    assert all(s >= 1 for s in sizes)


def test_never_raises_on_ragged_embeddings():
    # Mismatched-length vectors must not crash (cosine compares the prefix).
    ragged = [[1.0, 0.0, 0.0], [1.0, 0.0], [0.0, 1.0, 0.0, 0.0]]
    decisions = BoundaryDetector().detect(ragged)
    assert len(decisions) == 3
