"""Embedding-similarity document-boundary detector (C4 support, vision impl).

There are NO separator pages in a source blob — documents run back-to-back. The
existing segmenter (:mod:`backend.segment`) decides boundaries from *type changes* +
page-number continuity + header/form-code repetition. This module adds an
**independent visual signal**: consecutive pages that belong to the same physical
document tend to look alike (same letterhead, margins, form grid), so a sharp drop in
cosine similarity between adjacent page embeddings marks a likely new document.

It is deliberately a small, pure, reusable component — it does not change the
segmenter's public contract. Callers embed a sequence of pages once (batched) and ask
this detector where the boundaries are; the segmenter can consume the result as one
more continuity signal, and the vision classifier uses it to corroborate confidence.
The detector never raises: mismatched/empty inputs yield a conservative "every page is
a boundary" answer (over-splitting, consistent with C-2's conservative bias) rather
than an error.
"""
from __future__ import annotations

from dataclasses import dataclass

from backend.classify.embeddings import cosine_similarity


@dataclass(frozen=True)
class BoundaryDecision:
    """Per-page boundary verdict within a rendered page sequence.

    * ``index`` — 0-based position in the sequence handed to the detector.
    * ``is_boundary`` — True if this page starts a new document (always True for the
      first page).
    * ``similarity_to_prev`` — cosine similarity to the previous page's embedding
      (``None`` for the first page). The lower it is, the stronger the boundary.
    """

    index: int
    is_boundary: bool
    similarity_to_prev: float | None


class BoundaryDetector:
    """Marks document boundaries from consecutive page-embedding similarity.

    A page is a boundary when its cosine similarity to the previous page falls below
    ``threshold`` (default 0.6). Higher threshold -> more boundaries (more
    conservative over-splitting); lower -> fewer. The first page is always a boundary
    (it starts the first document).
    """

    def __init__(self, threshold: float = 0.6) -> None:
        # Clamp defensively: a threshold outside [-1, 1] would make every page (or no
        # page) a boundary, which is a config mistake, not a crash.
        self.threshold = -1.0 if threshold < -1.0 else 1.0 if threshold > 1.0 else threshold

    def detect(self, embeddings: list[list[float]]) -> list[BoundaryDecision]:
        """Return one :class:`BoundaryDecision` per embedding, in order.

        An empty input yields an empty list. Every page whose similarity to its
        predecessor is below ``threshold`` (or whose embedding is malformed) is a
        boundary; the first page always is.
        """
        decisions: list[BoundaryDecision] = []
        prev: list[float] | None = None
        for i, emb in enumerate(embeddings):
            if prev is None:
                decisions.append(BoundaryDecision(index=i, is_boundary=True, similarity_to_prev=None))
            else:
                sim = cosine_similarity(prev, emb)
                decisions.append(
                    BoundaryDecision(
                        index=i,
                        is_boundary=sim < self.threshold,
                        similarity_to_prev=sim,
                    )
                )
            prev = emb
        return decisions

    def boundary_indices(self, embeddings: list[list[float]]) -> list[int]:
        """0-based indices of pages that start a new document (convenience view)."""
        return [d.index for d in self.detect(embeddings) if d.is_boundary]

    def group_sizes(self, embeddings: list[list[float]]) -> list[int]:
        """Page counts of each detected document run, in order.

        E.g. boundaries at pages [0, 3, 5] over 7 pages -> groups of sizes
        [3, 2, 2]. Useful for turning boundary decisions into ``page_of_document``
        assignments without importing the segmenter.
        """
        idxs = self.boundary_indices(embeddings)
        if not idxs:
            return []
        total = len(embeddings)
        sizes: list[int] = []
        for j, start in enumerate(idxs):
            end = idxs[j + 1] if j + 1 < len(idxs) else total
            sizes.append(end - start)
        return sizes
