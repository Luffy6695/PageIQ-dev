"""Baseline classifier — weighted keyword + form-code + layout rule engine (B-1, 03 §3.2).

Transparent, fast to stand up, runs everywhere. Its job in the scaffold is to let
the WHOLE PIPELINE run end to end on day one (05 C3 acceptance). Accuracy is not
the point yet — it is measured and improved against real pilot data, at which
point a target ML/LLM classifier is dropped in behind :class:`Classifier` with no
changes elsewhere.

Scoring model (B-1 spec) — three signals, each normalized to [0, 1] then weighted:

    score = 0.6 * keyword + 0.3 * form_code + 0.1 * layout

  * **keyword** (0.6) — fraction of the type's keywords found in the page text.
  * **form_code** (0.3) — 1.0 if any of the type's form codes appears in the page
    text or the extracted form-code candidates, else 0.0 (form codes are the
    strong, discriminative signal — presence is binary).
  * **layout** (0.1) — 1.0 if the page's *structural* layout corroborates the
    type: an extracted form-code candidate matches one of the type's codes, or
    one of the type's keywords appears in the extracted header/title band
    (03 §3.2). This is positional evidence, independent of the full-text scan.

Because each component is in [0, 1] and the weights sum to 1.0, the combined
score is already the normalized confidence (max possible score = 1.0); it is
clamped to [0, 1] defensively. A type that matches no signal scores 0. The
winner is Unknown when nothing scores > 0 **or** the top score is below the
configured confidence floor — those pages are logged for taxonomy review.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from difflib import SequenceMatcher

from backend.classify.base import Classifier
from backend.config import Taxonomy
from backend.models import (
    Alternative,
    ClassificationResult,
    ExceptionReason,
    ExtractedPage,
    PageModality,
)

logger = logging.getLogger(__name__)

# B-1 signal weights (sum to 1.0 so the weighted sum is already normalized).
_KEYWORD_WEIGHT = 0.6
_FORM_CODE_WEIGHT = 0.3
_LAYOUT_WEIGHT = 0.1

_UNKNOWN_TYPE = "unknown"
_UNKNOWN_FAMILY = "Exception Classes"

# The result surfaces the runner-up types for the review UI (04 §4.1: "at least
# the top 2"). We return up to this many so a reviewer sees the near-misses;
# when fewer types scored, we return however many are available (>= 0).
_MAX_ALTERNATIVES = 3

# Fuzzy keyword matching (OFF by default). Recovers noisy-OCR keyword hits on
# handwritten/scanned pages by comparing each keyword phrase against sliding word
# windows of the page text via difflib's ratio, instead of requiring an exact
# substring. Defaults mirror settings.classify.fuzzy_* .
_FUZZY_ENABLED = False
_FUZZY_THRESHOLD = 0.72
# A phrase of N words is compared against windows of N-1..N+1 words, so a single
# OCR split ("ppicaion fos" for "application for") or merge still aligns.
_FUZZY_WINDOW_SLACK = 1
# Fuzzy matching only applies to keywords at least this many characters long
# (excluding spaces). Short keywords ("dear", "re:") are not discriminative under
# fuzzy comparison — a one-letter OCR slip turns "wear"/"year" into a "dear" hit —
# so they stay EXACT-match-only. Multi-word phrases easily clear this; it is the
# short single-word keywords that must not fuzzy-match noise.
_FUZZY_MIN_CHARS = 8


@dataclass(slots=True)
class _TypeRule:
    """A document type with its match strings lower-cased once at construction.

    Built by :func:`_compile_rules` from the immutable taxonomy so per-page
    scoring never re-lowercases the same config strings. ``order`` is the
    taxonomy declaration index, used for stable tie-breaking.
    """

    doc_type: str
    family: str
    order: int
    keywords: list[str]  # lower-cased
    form_codes: list[str]  # lower-cased


@dataclass(slots=True, order=True)
class _Scored:
    """One type's normalized score for ranking. ``order=True`` + field ordering
    (negated score first, then declaration order) gives the exact stable sort we
    want from the default tuple comparison — no custom sort key needed."""

    neg_score: float  # -score, so ascending sort puts the highest score first
    order: int  # taxonomy declaration order -> stable tie-breaking
    doc_type: str = field(compare=False)
    family: str = field(compare=False)

    @property
    def score(self) -> float:
        return -self.neg_score


def _compile_rules(taxonomy: Taxonomy) -> list[_TypeRule]:
    """Lower-case every type's keywords and form codes once (immutable config)."""
    rules: list[_TypeRule] = []
    order = 0
    for family in taxonomy.families:
        for doctype in family.types:
            rules.append(
                _TypeRule(
                    doc_type=doctype.name,
                    family=family.name,
                    order=order,
                    keywords=[kw.lower() for kw in doctype.keywords],
                    form_codes=[code.lower() for code in doctype.form_codes],
                )
            )
            order += 1
    return rules


class BaselineClassifier(Classifier):
    """Config-driven weighted rule engine. No document types are hardcoded — the
    entire rule set comes from the taxonomy (loaded from ``taxonomy.yaml``).

    ``confidence_floor`` is the minimum normalized confidence a match must reach
    to escape the Unknown fallback; it is injected from the LOW C3
    ``settings.classify.min_confidence`` by the orchestrator (config, not code) —
    distinct from the higher C6 auto-approve threshold. Default 0.0 keeps the
    classifier usable standalone (any signal wins).

    The taxonomy is immutable config, so each type's keywords and form codes are
    lower-cased **once** at construction into :class:`_TypeRule` — per-page
    scoring is then pure membership tests, not repeated string lowering.
    """

    def __init__(
        self,
        taxonomy: Taxonomy,
        confidence_floor: float = 0.0,
        *,
        weights: tuple[float, float, float] | None = None,
        max_alternatives: int | None = None,
        fuzzy_keywords: bool | None = None,
        fuzzy_threshold: float | None = None,
    ) -> None:
        self.taxonomy = taxonomy
        self.confidence_floor = confidence_floor
        # G-4: signal weights + alternatives count are config (settings.classify),
        # injected by the factory. Defaults preserve the B-1 0.6/0.3/0.1 model so a
        # bare BaselineClassifier(taxonomy) behaves exactly as before.
        self.keyword_weight, self.form_code_weight, self.layout_weight = (
            weights if weights is not None else (_KEYWORD_WEIGHT, _FORM_CODE_WEIGHT, _LAYOUT_WEIGHT)
        )
        self.max_alternatives = (
            max_alternatives if max_alternatives is not None else _MAX_ALTERNATIVES
        )
        # Fuzzy keyword matching for noisy OCR (handwritten/scanned). OFF by default
        # so exact-substring behaviour — and every existing test — is unchanged;
        # the orchestrator turns it on from settings.classify.fuzzy_keywords.
        self.fuzzy_keywords = _FUZZY_ENABLED if fuzzy_keywords is None else fuzzy_keywords
        self.fuzzy_threshold = _FUZZY_THRESHOLD if fuzzy_threshold is None else fuzzy_threshold
        self._rules = _compile_rules(taxonomy)

    def classify(self, page: ExtractedPage) -> ClassificationResult:
        haystack = self._haystack(page)
        candidates = self._layout_candidates(page)
        header = (page.layout.header_text or "").lower()
        # F-5: fuzzy keyword matching engages when the operator enabled it globally
        # OR the page is handwritten/mixed (noisy OCR needs it to recover keywords).
        # Printed pages with the flag off stay exact-match — printed precision is
        # unchanged. Tokens are computed ONCE per page and reused for every type.
        use_fuzzy = self._use_fuzzy_for(page)
        tokens = _tokenize(haystack) if use_fuzzy else []

        scored = [
            _Scored(neg_score=-score, order=rule.order, doc_type=rule.doc_type, family=rule.family)
            for rule in self._rules
            if (score := self._score_type(rule, haystack, tokens, candidates, header, use_fuzzy)) > 0
        ]
        # Default dataclass ordering (neg_score asc, then declaration order) puts
        # the highest score first with stable tie-breaking.
        scored.sort()

        if not scored or scored[0].score < self.confidence_floor:
            return self._unknown(page, scored)

        best = scored[0]
        return ClassificationResult(
            document_type=best.doc_type,
            document_family=best.family,
            classification_confidence=round(_clamp(best.score), 4),
            alternatives=_alternatives(scored[1 : 1 + self.max_alternatives]),
            exception_reason=None,
        )

    def _use_fuzzy_for(self, page: ExtractedPage) -> bool:
        """Whether to fuzzy-match keywords for this page (F-5).

        True when fuzzy was enabled globally (``fuzzy_keywords``) OR the page is
        handwritten/mixed — those pages have noisy OCR that exact matching misses.
        Printed / unknown-modality pages follow the global flag only, so printed
        classification precision is unchanged when the flag is off (the default).
        """
        if self.fuzzy_keywords:
            return True
        return page.modality in (PageModality.HANDWRITTEN, PageModality.MIXED)

    # ------------------------------------------------------------------ #
    # Scoring
    # ------------------------------------------------------------------ #
    def _score_type(
        self,
        rule: _TypeRule,
        haystack: str,
        tokens: list[str],
        candidates: set[str],
        header: str,
        use_fuzzy: bool,
    ) -> float:
        """Weighted, normalized score for one document type in [0, 1]."""
        score = (
            self.keyword_weight * self._keyword_signal(rule, haystack, tokens, use_fuzzy)
            + self.form_code_weight * self._form_code_signal(rule, haystack, candidates)
            + self.layout_weight * self._layout_signal(rule, candidates, header)
        )
        return _clamp(score)

    def _keyword_signal(
        self, rule: _TypeRule, haystack: str, tokens: list[str], use_fuzzy: bool
    ) -> float:
        """Fraction of the type's keywords present in the page text (0..1).

        Exact-substring by default. When ``use_fuzzy`` is set (operator enabled fuzzy
        globally, or the page is handwritten/mixed), a keyword phrase counts as a hit
        if its best sliding-window difflib ratio against the page tokens reaches
        ``fuzzy_threshold`` — recovering keywords from noisy OCR of handwritten pages
        (e.g. 'ppicaion fos disdoly' ≈ 'application for disability') without matching
        unrelated text. An exact substring still wins for free (ratio 1.0 on the
        aligned window), so fuzzy never loses a hit the exact matcher would have found.
        """
        if not rule.keywords:
            return 0.0
        if not use_fuzzy:
            hits = sum(1 for kw in rule.keywords if kw in haystack)
            return hits / len(rule.keywords)
        hits = sum(
            1
            for kw in rule.keywords
            if kw in haystack or _fuzzy_phrase_hit(kw, tokens, self.fuzzy_threshold)
        )
        return hits / len(rule.keywords)

    @staticmethod
    def _form_code_signal(rule: _TypeRule, haystack: str, candidates: set[str]) -> float:
        """1.0 if any of the type's form codes appears in text or candidates."""
        return 1.0 if any(c in haystack or c in candidates for c in rule.form_codes) else 0.0

    @staticmethod
    def _layout_signal(rule: _TypeRule, candidates: set[str], header: str) -> float:
        """1.0 if the page's *structural* layout corroborates this type.

        This is a genuinely independent signal from keyword/form-code (03 §3.2:
        "Page headers / title bands — form titles are usually printed at top";
        "Form codes ... often in headers/footers"). C2 extracts the header band
        and form-code candidates separately from the page body, so a match here is
        positional evidence, not just another full-text hit. It fires when either:

          * an extracted form-code candidate matches one of the type's codes, or
          * one of the type's keywords appears in the header/title band.

        (Per-type ``layout_signals`` in the taxonomy schema is a future extension;
        until then this uses the positional layout data C2 already produces.)
        """
        if candidates and any(code in candidates for code in rule.form_codes):
            return 1.0
        if header and any(kw in header for kw in rule.keywords):
            return 1.0
        return 0.0

    def _unknown(self, page: ExtractedPage, scored: list[_Scored]) -> ClassificationResult:
        """Unknown fallback: no match, or best below the confidence floor. Logged
        for taxonomy review (B-1 Task 3). Any runner-ups are still surfaced as
        alternatives so a human reviewer sees the near-misses."""
        best_conf = scored[0].score if scored else 0.0
        logger.info(
            "Unknown page: source=%s p%s best_confidence=%.4f floor=%.4f "
            "(logged for taxonomy review)",
            page.handle.source_file_name,
            page.handle.source_page_number,
            best_conf,
            self.confidence_floor,
        )
        return ClassificationResult(
            document_type=_UNKNOWN_TYPE,
            document_family=_UNKNOWN_FAMILY,
            classification_confidence=round(_clamp(best_conf), 4),
            alternatives=_alternatives(scored[: self.max_alternatives]),
            exception_reason=ExceptionReason.UNKNOWN,
        )

    # ------------------------------------------------------------------ #
    # Input assembly
    # ------------------------------------------------------------------ #
    @staticmethod
    def _haystack(page: ExtractedPage) -> str:
        """Lower-cased text the matchers scan: page text + header + candidates."""
        parts = [page.page_text or "", page.layout.header_text or ""]
        parts += page.layout.form_code_candidates
        return " ".join(parts).lower()

    @staticmethod
    def _layout_candidates(page: ExtractedPage) -> set[str]:
        """Lower-cased set of extracted form-code candidates (the layout signal)."""
        return {c.lower() for c in page.layout.form_code_candidates}


def _alternatives(items: list[_Scored]) -> list[Alternative]:
    """Build runner-up Alternatives from a ranked slice (shared by both paths)."""
    return [
        Alternative(document_type=s.doc_type, confidence=round(s.score, 4))
        for s in items
    ]


def _clamp(x: float) -> float:
    return 0.0 if x < 0.0 else 1.0 if x > 1.0 else x


def _tokenize(text: str) -> list[str]:
    """Lower-cased alphanumeric word tokens of ``text`` (for fuzzy windowing).

    Splits on any non-alphanumeric run, so OCR punctuation noise ('.', ':', '*')
    does not fuse or fracture words differently than the keyword phrases do.
    """
    word: list[str] = []
    out: list[str] = []
    for ch in text.lower():
        if ch.isalnum():
            word.append(ch)
        elif word:
            out.append("".join(word))
            word = []
    if word:
        out.append("".join(word))
    return out


def _fuzzy_phrase_hit(keyword: str, tokens: list[str], threshold: float) -> bool:
    """True if ``keyword`` fuzzy-matches some window of ``tokens`` at >= threshold.

    Compares the keyword phrase against every sliding window of the page tokens
    whose length is within :data:`_FUZZY_WINDOW_SLACK` words of the phrase's own
    word count, using :class:`difflib.SequenceMatcher`'s character ratio. The slack
    absorbs a single OCR split/merge (a phrase of N words can align to N-1..N+1
    OCR tokens). Returns as soon as any window clears the threshold.
    """
    phrase_words = keyword.split()
    n = len(phrase_words)
    if n == 0 or not tokens:
        return False
    # Short keywords are not discriminative fuzzily (a 1-letter OCR slip matches
    # too much) — they must appear exactly. len without spaces so a two-word short
    # phrase is judged on its real character content.
    if len(keyword.replace(" ", "")) < _FUZZY_MIN_CHARS:
        return False
    matcher = SequenceMatcher(None, keyword, "")
    lengths = {max(1, n + d) for d in range(-_FUZZY_WINDOW_SLACK, _FUZZY_WINDOW_SLACK + 1)}
    for wlen in sorted(lengths):
        if wlen > len(tokens):
            continue
        for i in range(len(tokens) - wlen + 1):
            window = " ".join(tokens[i : i + wlen])
            matcher.set_seq2(window)
            # quick_ratio is a cheap upper bound; only pay for ratio() when it can pass.
            if matcher.quick_ratio() >= threshold and matcher.ratio() >= threshold:
                return True
    return False
