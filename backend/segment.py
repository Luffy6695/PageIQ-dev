"""C4 — Segmentation (C-1 grouping + C-2 conservative over-splitting).

Group consecutive pages of the same document into one *instance*; assign each
page a ``document_instance_id`` (shared by every page of the instance) and a
``page_of_document`` position string (e.g. ``"2/3"``). See
docs/context/05_COMPONENTS.md (C4) and the C-1 / C-2 user stories.

Grouping (stateful stream over pages in source order). A page CONTINUES the open
instance only when it is the *same* ``document_type`` **and** the segmenter is
confident it continues; otherwise a NEW instance starts. Boundary reasons:

    first_page          the first page of the batch
    blank_separator     a blank page (low text) — its own instance
    separator_page      an explicit divider/separator sheet — its own instance
    after_separator     content resuming after a blank/separator break
    type_change         document_type differs from the open instance
    page_one_restart    the page states "Page 1 of N" mid-instance (new copy)
    total_mismatch      the page states an "of N" total unlike the instance's
    ambiguous_boundary  same type, but continuity could not be confirmed (C-2)

C-1 vs C-2 — the conservative bias
----------------------------------
C-1 groups same-type runs; C-2 makes that grouping *conservative*: it prefers
over-splitting to ever merging two different members' documents (05 C4). So a
same-type page merges only when :meth:`Segmenter._grouping_confidence` reaches
``SegmentConfig.split_confidence_threshold`` (default 0.5) — in practice, genuine
"Page X of Y" continuity. A same-type page with **no** continuity signal is split
off and both sides of the boundary are flagged ``boundary_ambiguous`` for review
(TC-C2-02). A genuine multi-page document carries a continuity signal, so it still
groups as one instance (C-1 TC-C1-01); a bare same-type run does not.

Review routing (C-2 AC4): ``boundary_ambiguous`` pages must reach the review
queue. The actual queue file is written downstream by Route (C6) / Review (C7),
which are not built yet; this module (a) records the flag on each
:class:`SegmentedPage`, (b) exposes :func:`review_items` — the projection those
stages consume — and (c) uses :data:`ReviewReason` = ``ExceptionReason.BOUNDARY_
AMBIGUOUS``, which ships in ``settings.routing.always_review_exceptions`` so the
future Router routes these with no extra wiring.

Instance-id note (C-1 vs F-3): ids default to a **deterministic UUID5** derived
from the instance's first page's stable identity (``source_file_id`` + first
``source_page_number``) — a valid, unique UUID that is also idempotent, satisfying
C-1 and the F-3 export story at once. The generator is injectable
(``instance_id_factory``).
"""
from __future__ import annotations

import logging
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Protocol

from backend.config import SegmentConfig, Settings, load_settings
from backend.models import ClassificationResult, ExceptionReason, ExtractedPage

logger = logging.getLogger(__name__)


class PageRecordProto(Protocol):
    """The subset of a :class:`~backend.models.PageRecord` that record-level
    re-segmentation reads and writes (see :func:`resegment_records`). A Protocol
    so the helper is testable with a light stand-in and carries no import cycle."""

    source_file_id: str
    source_page_number: int
    document_type: str
    document_instance_id: str
    page_of_document: str

# One page as it arrives from Classify (C3): the extracted page + its result.
PageInput = tuple[ExtractedPage, ClassificationResult]

# The review reason a conservatively-split boundary carries. Kept identical to the
# routing vocabulary so the Router (C6) routes these via always_review_exceptions.
ReviewReason = ExceptionReason.BOUNDARY_AMBIGUOUS.value  # "boundary_ambiguous"

# Stable namespace for deterministic instance ids (computed once at import, so
# ids are reproducible across processes and runs -> F-3 idempotency).
_INSTANCE_ID_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_URL, "urn:pageiq:document-instance")

# The separator word-count limit and the grouping-confidence contributions are
# now config (SegmentConfig.separator_max_words / .continuity_weights, G-4), so an
# admin can tune them without a code edit; see config/settings.yaml `segment:`.


# --------------------------------------------------------------------------- #
# Result shapes
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class SegmentedPage:
    """One input page's segmentation result (aligned 1:1 with the input order)."""

    instance_id: str
    page_of_document: str  # "position/total", filled in the second pass, e.g. "2/3"
    position: int  # 1-based position of this page within its instance
    instance_total: int  # total pages in this page's instance
    starts_instance: bool  # True if this page opens a new instance
    boundary_reason: str | None = None  # why a new instance started here (None if continuing)
    # C-2: True when this page sits on a boundary the segmenter split without
    # confirming continuity. Both sides of such a boundary are flagged so a human
    # confirms rather than the system silently merging/splitting (routed to review).
    boundary_ambiguous: bool = False


@dataclass
class DocumentInstance:
    """One grouped document instance (a run of consecutive pages).

    Carries what the F-2 rollup export will need (id, type/family, page span,
    count) so that stage can aggregate without re-deriving the grouping.
    """

    instance_id: str
    document_type: str
    document_family: str
    page_indices: list[int] = field(default_factory=list)  # indices into the input
    boundary_reason: str | None = None

    @property
    def page_count(self) -> int:
        return len(self.page_indices)


@dataclass
class SegmentationResult:
    """Full segmentation output: per-page results plus the grouped instances."""

    pages: list[SegmentedPage]
    instances: list[DocumentInstance]


@dataclass(frozen=True)
class ReviewItem:
    """A page the segmenter sends to review (C-2 AC4). Consumed by Route/Review.

    Deliberately lightweight and self-locating (source ids + instance id + reason)
    so it can be written to the review queue before the full PageRecord exists.
    """

    source_file_id: str
    source_file_name: str
    source_page_number: int
    instance_id: str
    reason: str = ReviewReason


# --------------------------------------------------------------------------- #
# Small helpers (pure)
# --------------------------------------------------------------------------- #
def _significant_chars(text: str | None) -> int:
    """Count non-whitespace characters (0 for None/empty)."""
    if not text:
        return 0
    return sum(1 for ch in text if not ch.isspace())


def _parse_page_x_of_y(page_x_of_y: str | None) -> tuple[int | None, int | None]:
    """Parse the ``"X/Y"`` layout marker into ``(x, y)`` ints; ``(None, None)`` if absent/bad."""
    if not page_x_of_y or "/" not in page_x_of_y:
        return None, None
    left, _, right = page_x_of_y.partition("/")
    try:
        return int(left.strip()), int(right.strip())
    except ValueError:
        return None, None


def _is_separator(text: str | None, cfg: SegmentConfig) -> bool:
    """True if the page looks like an explicit divider/separator sheet.

    A separator is *short* (few words) and contains one of the configured marker
    phrases — so a real document that merely mentions "separator" in a paragraph
    is not misread as a divider. Blank pages are handled separately by low-text
    detection; this catches printed divider sheets.
    """
    if not text:
        return False
    lowered = text.strip().lower()
    if not lowered or len(lowered.split()) > cfg.separator_max_words:
        return False
    return any(marker in lowered for marker in cfg.separator_markers)


def _deterministic_instance_id(handle) -> str:
    """Stable UUID5 for an instance, seeded on its first page's identity (F-3-safe)."""
    seed = f"{handle.source_file_id}:{handle.source_page_number}"
    return str(uuid.uuid5(_INSTANCE_ID_NAMESPACE, seed))


# --------------------------------------------------------------------------- #
# Internal boundary decision
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class _Boundary:
    """The decision for one page: continue the instance, or start a new one."""

    starts_new: bool
    reason: str | None = None
    ambiguous: bool = False  # C-2: split without confirmed continuity


class _OpenInstance:
    """Mutable bookkeeping for the instance currently being built (first pass)."""

    __slots__ = (
        "id", "doc_type", "doc_family", "indices", "boundary_reason",
        "stated_total", "last_x", "last_total", "header", "form_codes",
    )

    def __init__(self, instance_id: str, doc_type: str, doc_family: str, boundary_reason: str) -> None:
        self.id = instance_id
        self.doc_type = doc_type
        self.doc_family = doc_family
        self.indices: list[int] = []
        self.boundary_reason = boundary_reason
        self.stated_total: int | None = None  # first observed "of N"
        self.last_x: int | None = None  # previous page's stated page number
        self.last_total: int | None = None  # previous page's stated total
        self.header: str | None = None  # first page's header band (lower/stripped)
        self.form_codes: set[str] = set()  # first page's form-code candidates (lower)


# --------------------------------------------------------------------------- #
# Segmenter
# --------------------------------------------------------------------------- #
class Segmenter:
    """Stateful stream processor that groups pages into document instances.

    Construct with a :class:`SegmentConfig`. The optional ``instance_id_factory``
    overrides how instance ids are minted (receives the instance's first
    ``PageHandle``); it defaults to a deterministic UUID5.
    """

    def __init__(
        self,
        config: SegmentConfig | None = None,
        *,
        instance_id_factory: Callable[[object], str] | None = None,
    ) -> None:
        self.config = config or SegmentConfig()
        self._make_id = instance_id_factory or _deterministic_instance_id

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def run(self, pages: Sequence[PageInput]) -> SegmentationResult:
        """Segment ``pages`` (in the given order) into instances.

        Two passes: pass 1 assigns each page to an instance and records which
        boundaries were ambiguous; pass 2 fills ``page_of_document`` and the
        ``boundary_ambiguous`` flags now that instance totals are known. The
        returned ``pages`` list is aligned 1:1 with the input.
        """
        instances, ambiguous_indices = self._first_pass(pages)
        return self._second_pass(instances, ambiguous_indices)

    # ------------------------------------------------------------------ #
    # Pass 1 — assign each page to an instance
    # ------------------------------------------------------------------ #
    def _first_pass(self, pages: Sequence[PageInput]) -> tuple[list[_OpenInstance], set[int]]:
        instances: list[_OpenInstance] = []
        current: _OpenInstance | None = None
        prev_break = False  # previous page was a blank/separator
        prev_handle = None
        ambiguous: set[int] = set()

        for idx, (extracted, result) in enumerate(pages):
            handle = extracted.handle
            blank = _significant_chars(extracted.page_text) < self.config.blank_text_threshold
            separator = _is_separator(extracted.page_text, self.config)
            self._warn_if_out_of_order(prev_handle, handle)

            decision = self._boundary(current, extracted, result, blank, separator, prev_break)
            if decision.starts_new:
                if decision.ambiguous and current is not None and current.indices:
                    # Flag BOTH sides of the uncertain boundary (TC-C2-02: "both
                    # flagged"): the last page of the prior instance and this one.
                    ambiguous.add(current.indices[-1])
                    ambiguous.add(idx)
                current = _OpenInstance(
                    instance_id=self._make_id(handle),
                    doc_type=result.document_type,
                    doc_family=result.document_family,
                    boundary_reason=decision.reason or "first_page",
                )
                instances.append(current)

            self._absorb(current, idx, extracted)
            prev_break = blank or separator
            prev_handle = handle

        return instances, ambiguous

    @staticmethod
    def _absorb(instance: _OpenInstance, idx: int, extracted: ExtractedPage) -> None:
        """Add a page to the open instance and update its continuity bookkeeping."""
        instance.indices.append(idx)
        x, y = _parse_page_x_of_y(extracted.layout.page_x_of_y)
        if y is not None and instance.stated_total is None:
            instance.stated_total = y
        instance.last_x, instance.last_total = x, y
        if instance.header is None:  # first page seeds the header/form-code signals
            header = (extracted.layout.header_text or "").strip().lower()
            instance.header = header  # "" if no header, so later compares are False
            instance.form_codes = {c.lower() for c in extracted.layout.form_code_candidates}

    def _boundary(
        self,
        current: _OpenInstance | None,
        extracted: ExtractedPage,
        result: ClassificationResult,
        blank: bool,
        separator: bool,
        prev_break: bool,
    ) -> _Boundary:
        """Decide whether this page starts a new instance, and why.

        Ordered by precedence: the *definite* boundaries (structural / type /
        page-numbering) come first; only a same-type page with no definite
        boundary reaches the C-2 confidence check.
        """
        if current is None:
            return _Boundary(True, "first_page")
        if blank:
            return _Boundary(True, "blank_separator")  # its own instance
        if separator:
            return _Boundary(True, "separator_page")  # its own instance
        if prev_break:
            return _Boundary(True, "after_separator")
        if result.document_type != current.doc_type:
            return _Boundary(True, "type_change")

        x, y = _parse_page_x_of_y(extracted.layout.page_x_of_y)
        if x == 1 and current.indices:
            return _Boundary(True, "page_one_restart")  # a fresh copy of the same type
        if y is not None and current.stated_total is not None and y != current.stated_total:
            return _Boundary(True, "total_mismatch")

        # Same type, no definite boundary -> C-2 conservative bias.
        confidence = self._grouping_confidence(current, extracted, x, y)
        if confidence < self.config.split_confidence_threshold:
            return _Boundary(True, "ambiguous_boundary", ambiguous=True)
        return _Boundary(False)  # confident continuation -> merge

    def _grouping_confidence(
        self, instance: _OpenInstance, extracted: ExtractedPage, x: int | None, y: int | None
    ) -> float:
        """Confidence in [0,1] that this same-type page CONTINUES the instance.

        Page-number continuity ("X of Y" following "X-1 of Y") is the strong
        signal; a repeated header band or shared form-code corroborate weakly.
        Bare same-type adjacency scores 0 — below the default threshold — so it
        is split and flagged (C-2's "prefer over-splitting").
        """
        weights = self.config.continuity_weights
        if (
            x is not None
            and instance.last_x is not None
            and x == instance.last_x + 1
            and (y is None or instance.last_total is None or y == instance.last_total)
        ):
            return weights.page_number

        header = (extracted.layout.header_text or "").strip().lower()
        if header and instance.header and header == instance.header:
            return weights.repeated_header

        candidates = {c.lower() for c in extracted.layout.form_code_candidates}
        if instance.form_codes and (candidates & instance.form_codes):
            return weights.shared_form_code
        return 0.0

    @staticmethod
    def _warn_if_out_of_order(prev_handle, handle) -> None:
        """Log (don't fix) when pages of one file arrive out of source order (TC-C1-05)."""
        if (
            prev_handle is not None
            and prev_handle.source_file_id == handle.source_file_id
            and handle.source_page_number <= prev_handle.source_page_number
        ):
            logger.warning(
                "Pages out of source order for %s: page %s presented after page %s; "
                "segmenting by presented order.",
                handle.source_file_name,
                handle.source_page_number,
                prev_handle.source_page_number,
            )

    # ------------------------------------------------------------------ #
    # Pass 2 — fill page_of_document + ambiguity flags now that totals are known
    # ------------------------------------------------------------------ #
    def _second_pass(
        self, open_instances: list[_OpenInstance], ambiguous_indices: set[int]
    ) -> SegmentationResult:
        total_pages = sum(len(inst.indices) for inst in open_instances)
        segmented: list[SegmentedPage | None] = [None] * total_pages
        instances: list[DocumentInstance] = []

        for inst in open_instances:
            total = len(inst.indices)
            instances.append(
                DocumentInstance(
                    instance_id=inst.id,
                    document_type=inst.doc_type,
                    document_family=inst.doc_family,
                    page_indices=list(inst.indices),
                    boundary_reason=inst.boundary_reason,
                )
            )
            for position, idx in enumerate(inst.indices, start=1):
                segmented[idx] = SegmentedPage(
                    instance_id=inst.id,
                    page_of_document=f"{position}/{total}",
                    position=position,
                    instance_total=total,
                    starts_instance=(position == 1),
                    boundary_reason=inst.boundary_reason if position == 1 else None,
                    boundary_ambiguous=idx in ambiguous_indices,
                )

        return SegmentationResult(pages=[p for p in segmented if p is not None], instances=instances)


# --------------------------------------------------------------------------- #
# Module entry points
# --------------------------------------------------------------------------- #
def segment(
    pages: Sequence[PageInput],
    *,
    settings: Settings | None = None,
) -> list[tuple[str, str]]:
    """Return, per input page, its ``(document_instance_id, page_of_document)``.

    e.g. ``[(id_a, "1/2"), (id_a, "2/2"), (id_b, "1/1"), ...]`` — output length and
    order match the input. This is the stable hand-off C5 (Tag) consumes. For the
    richer grouped view (F-2 rollup) or the ``boundary_ambiguous`` flags (C-2),
    call :meth:`Segmenter.run` directly.
    """
    cfg = (settings or load_settings()).segment
    result = Segmenter(cfg).run(pages)
    return [(p.instance_id, p.page_of_document) for p in result.pages]


def resegment_records(records: Sequence["PageRecordProto"]) -> None:
    """Re-derive instance grouping in place after a reviewer correction (E-1).

    A reviewer who corrects a page's ``document_type`` can turn what was one
    document instance into two (the corrected page no longer matches its
    instance-mates). The original ``ExtractedPage``/layout signals that the full
    :class:`Segmenter` needs are not carried on a :class:`PageRecord`, so this is
    a deliberately *conservative*, record-only re-derivation over the pages in
    presented order:

      * A page STARTS a new instance when its ``document_type`` differs from the
        previous page's, or when the previous page belonged to a different
        original instance (``document_instance_id``). The second rule preserves
        the boundaries the original run already found (C-2's over-splitting bias)
        — this never *merges* two originally-separate instances, it only *splits*
        one where a correction introduced a type change.
      * Each resulting instance gets a fresh deterministic UUID5 (seeded on its
        first page's source identity, exactly like the pipeline) and every page's
        ``page_of_document`` is renumbered to ``position/total``.

    Mutates ``document_instance_id`` and ``page_of_document`` on each record;
    leaves ``document_type``/review fields untouched. Callers re-route afterwards
    (see :func:`backend.orchestrator.apply_corrections`).
    """
    groups: list[list["PageRecordProto"]] = []
    prev_type: str | None = None
    prev_orig_instance: str | None = None
    for rec in records:
        same_type = rec.document_type == prev_type
        same_origin = rec.document_instance_id == prev_orig_instance
        if groups and same_type and same_origin:
            groups[-1].append(rec)
        else:
            groups.append([rec])
        prev_type = rec.document_type
        prev_orig_instance = rec.document_instance_id

    for group in groups:
        first = group[0]

        class _Seed:  # minimal shape _deterministic_instance_id needs
            source_file_id = first.source_file_id
            source_page_number = first.source_page_number

        new_id = _deterministic_instance_id(_Seed())
        total = len(group)
        for position, rec in enumerate(group, start=1):
            rec.document_instance_id = new_id
            rec.page_of_document = f"{position}/{total}"


def review_items(pages: Sequence[PageInput], result: SegmentationResult) -> list[ReviewItem]:
    """Project the pages the segmenter sends to review (C-2 AC4).

    Every page flagged ``boundary_ambiguous`` becomes a :class:`ReviewItem` with
    ``reason="boundary_ambiguous"``. This is the seam Route (C6) / Review (C7)
    consume to seed the review queue; ``pages`` supplies the source identity that
    :class:`SegmentedPage` (aligned 1:1 with it) does not carry.
    """
    items: list[ReviewItem] = []
    for (extracted, _result), seg in zip(pages, result.pages):
        if seg.boundary_ambiguous:
            h = extracted.handle
            items.append(
                ReviewItem(
                    source_file_id=h.source_file_id,
                    source_file_name=h.source_file_name,
                    source_page_number=h.source_page_number,
                    instance_id=seg.instance_id,
                )
            )
    return items
