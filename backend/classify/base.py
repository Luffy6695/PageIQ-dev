"""The classifier interface — the swap point (B-3).

Any implementation (baseline rules, trained model, LLM with structured output)
implements ``classify(page) -> ClassificationResult``. Every downstream module
(orchestrator, router, tagger — C1/C2/C4/C5/C6) depends ONLY on this abstraction
and never imports a concrete classifier; the active implementation is chosen at
startup by :func:`backend.classify.factory.build_classifier`.

Input / output contract (B-3 Task 1):
  * **Input**  — :class:`backend.models.ExtractedPage`: the C2 Extract output
    (``page_text`` + ``layout`` features + ``ocr_quality_score``). This is the
    established stage-3 input; the user story's ``PageRecord`` wording predates
    the split of the read-side (:class:`ExtractedPage`) from the final record.
  * **Output** — :class:`backend.models.ClassificationResult`: ``document_type``,
    ``document_family``, ``classification_confidence`` (0..1), ``alternatives``,
    and an optional ``exception_reason`` (e.g. ``unknown``).

``DocumentClassifier`` is the name the spec uses; ``Classifier`` is kept as an
alias for the existing call sites (backward compatibility).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable

from backend.models import ClassificationResult, ExtractedPage


class DocumentClassifier(ABC):
    """Abstract base every classifier implements. The sole C3 contact point."""

    @abstractmethod
    def classify(self, page: ExtractedPage) -> ClassificationResult:
        """Predict document_type + family + confidence + alternatives for a page."""
        raise NotImplementedError


# Backward-compatible alias: existing modules import `Classifier`.
Classifier = DocumentClassifier


def make_ocr_selector(
    classifier: DocumentClassifier,
) -> Callable[[list[ExtractedPage]], ExtractedPage]:
    """Build the F-6/F-7 OCR-candidate selector backed by ``classifier``.

    Extract hands several OCR variants (render-scale × PSM × preprocess, plus any
    handwriting-engine read) for a handwritten/mixed page; the returned callable
    classifies each and keeps the one yielding the strongest REAL (non-``unknown``)
    result, ranked lexicographically:

      1. highest classification confidence — the primary signal; then
      2. least ambiguity — fewest alternative types tied at that same top
         confidence. Noisy handwritten OCR routinely ties several types at a low
         confidence; a cleaner read landing on ONE type at the same confidence is
         better evidence, so it wins the tie.

    If none classify, the first candidate (the standard single-pass OCR) is kept, so
    a page that cannot be recognised is unchanged from the non-boosted path (and is
    handled downstream by the low-evidence / unreadable gate). This is the single
    definition of the selector, shared by the batch orchestrator AND the single-blob
    splitter so handwritten pages get the same boost on either entry point.
    """

    def select(candidates: list[ExtractedPage]) -> ExtractedPage:
        if not candidates:
            raise ValueError("no OCR candidates to select from")
        best = candidates[0]
        # Rank key: (confidence, -tied_alternatives). Start below any real candidate
        # so the first real one is taken.
        best_key = (-1.0, 0)
        for cand in candidates:
            result = classifier.classify(cand)
            if result.exception_reason is not None:
                continue  # only a real (non-unknown) type competes
            conf = result.classification_confidence
            tied = sum(
                1
                for alt in (result.alternatives or [])
                if abs(alt.confidence - conf) < 1e-9
            )
            key = (conf, -tied)
            if key > best_key:
                best_key = key
                best = cand
        return best

    return select
