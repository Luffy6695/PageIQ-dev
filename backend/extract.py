"""C2 — Extract.

Get text + layout features per page; OCR scanned pages; score quality.
See docs/context/05_COMPONENTS.md (C2).

Acceptance criteria to meet when implemented:
  - Use the embedded text layer when present; fall back to OCR (Tesseract via
    pytesseract) for image-only pages.
  - Return a usable ocr_quality_score; flag very poor scans.
  - Extract layout features sufficient for C3 (classify) and C4 (segment):
    header band text, form-code candidates (e.g. "FPF 185"), revision codes,
    signature/notary block presence, and "Page X of Y" markers.
"""
from __future__ import annotations

import logging
import os
import re
import shutil
import statistics
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING

import pdfplumber

from backend.config import ExtractConfig, Settings, load_settings
from backend.ingest import ErrorManifest, iter_blob_dir
from backend.models import (
    ExceptionReason,
    ExtractedPage,
    LayoutFeatures,
    PageModality,
    PageHandle,
)
from backend.observability import log_event
from backend.ocr import build_handwriting_engine, build_ocr_engine
from backend.ocr.preprocess import prepare_for_ocr

if TYPE_CHECKING:
    from backend.ocr import OcrEngine

logger = logging.getLogger(__name__)

# D-1: month name -> number, for the long-form date pattern ("March 9, 2024").
# Full names and 3-letter abbreviations both map here; lookup is casefolded.
_MONTHS: dict[str, int] = {
    m: i
    for i, full in enumerate(
        [
            "january", "february", "march", "april", "may", "june",
            "july", "august", "september", "october", "november", "december",
        ],
        start=1,
    )
    for m in (full, full[:3])
}
# Plausible document-date window: reject a parse outside it (e.g. a form code or
# amount that a loose pattern happened to match). Years are pension-record-plausible.
_MIN_DOC_YEAR = 1900
_MAX_DOC_YEAR = 2100


def _build_date(year: int, month: int, day: int) -> date | None:
    """Return a valid ``date`` for (year, month, day), or None if implausible.

    A calendar-invalid date (month 13, Feb 30, ...) or a year outside
    ``[_MIN_DOC_YEAR, _MAX_DOC_YEAR]`` yields None so a spurious regex hit never
    produces a bogus document_date.
    """
    if not (_MIN_DOC_YEAR <= year <= _MAX_DOC_YEAR):
        return None
    try:
        return date(year, month, day)
    except ValueError:
        return None


def _parse_date_match(match: re.Match) -> date | None:
    """Turn one document-date regex match into a ``date`` (or None if unparseable).

    Handles the three shipped default shapes by inspecting the captured groups:
      * 3 numeric groups, first is 4 digits  -> ISO ``YYYY-MM-DD``
      * 3 numeric groups, last is 4 digits   -> US ``MM/DD/YYYY``
      * a month-name group + day + year       -> long form ``March 9, 2024``
    A custom pattern that does not fit these shapes contributes no date (None);
    it can still serve as a match without breaking extraction.
    """
    groups = match.groups()
    if len(groups) != 3:
        return None
    g1, g2, g3 = groups

    # Long form: first group is an alphabetic month name.
    if g1 and g1[0].isalpha():
        month = _MONTHS.get(g1.casefold())
        if month is None:
            return None
        try:
            return _build_date(int(g3), month, int(g2))
        except ValueError:
            return None

    try:
        a, b, c = int(g1), int(g2), int(g3)
    except ValueError:
        return None
    # ISO first (unambiguous 4-digit leading year), else US month/day/year.
    if len(g1) == 4:
        return _build_date(a, b, c)
    return _build_date(c, a, b)


def _first_document_date(text: str, cfg: ExtractConfig) -> date | None:
    """First successfully-parsed document date in ``text`` (D-1), else None.

    Scans the config-driven ``document_date`` patterns in order and returns the
    first match that parses to a plausible calendar date. Patterns that match but
    fail to parse are skipped, so a false-positive shape never blocks a later,
    genuine date on the page.
    """
    for pat in cfg.document_date:
        for m in pat.finditer(text):
            parsed = _parse_date_match(m)
            if parsed is not None:
                return parsed
    return None

# Common Tesseract install locations checked when it is not on PATH, so OCR
# "just works" after a standard install (e.g. Windows winget user-scope) without
# the operator editing PATH or config. See ocr_available().
_COMMON_TESSERACT_PATHS = [
    os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe"),
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    "/usr/bin/tesseract",
    "/usr/local/bin/tesseract",
    "/opt/homebrew/bin/tesseract",
]

# Extraction-method labels recorded on ExtractedPage.extraction_method (audit:
# how a page's text was obtained). "native" = read straight from the PDF's
# embedded text layer; "ocr" = produced by OCR of a scanned image.
EXTRACTION_METHOD_NATIVE = "native"
EXTRACTION_METHOD_OCR = "ocr"

# Library-level fallback threshold for detect_text_layer() when no min_chars is
# passed: any non-whitespace character counts as a text layer. This is only the
# bare-function default (used by unit tests); the PIPELINE always passes the
# tunable cfg.native_min_chars (default 10 — see ExtractConfig / settings.yaml),
# which is the real, operator-tunable "does this page have a text layer?" bar.
# The two intentionally differ: this keeps the pure function permissive by
# default, while production applies the calibrated config value.
_MIN_NATIVE_CHARS = 1

# An OCR first-pass yielding fewer than this many significant characters is treated
# as "barely read" — on an image-only page that triggers the OCR boost (extra
# scales/PSM + ink binarization + HTR) even if modality looked printed, because a
# near-empty read usually means preprocessing erased low-luminance ink rather than the
# page being blank. Small so a genuinely near-blank page still boosts cheaply.
_MIN_BOOST_CHARS = 8


def _significant_char_count(text: str | None) -> int:
    """Count of non-whitespace characters in ``text`` (0 for None/empty).

    Whitespace-only text layers (a common artefact of image-only PDFs that carry
    an empty text object) contribute nothing, so they never look "native".
    """
    if not text:
        return 0
    return sum(1 for ch in text if not ch.isspace())


def detect_text_layer(text: str | None, *, min_chars: int = _MIN_NATIVE_CHARS) -> bool:
    """Return True if ``text`` looks like a genuine embedded text layer.

    The heuristic is a character count: a page whose extracted text has at least
    ``min_chars`` non-whitespace characters is considered to have a native text
    layer (``extraction_method="native"``); otherwise the page is image-only and
    should fall back to OCR. Pure and side-effect-free so it is trivially
    testable and reusable by the OCR-fallback branch.
    """
    return _significant_char_count(text) >= min_chars


def _read_page_text(pdf_path: Path, page_index: int, page_number: int) -> str | None:
    """Open ``pdf_path`` and return the embedded text of one page (0-based index).

    Opens the document only long enough to read the requested page, then closes
    it. (Per-call opening is fine for the scaffold; if profiling shows it hurts on
    huge blobs, cache an open handle per source file in the orchestrator — that is
    an optimization, not a contract change.)
    """
    with pdfplumber.open(str(pdf_path)) as pdf:
        n = len(pdf.pages)
        if not 0 <= page_index < n:
            raise ValueError(
                f"page {page_number} out of range for {pdf_path.name} ({n} pages)"
            )
        return pdf.pages[page_index].extract_text()


def _find_all(patterns: list, text: str) -> list[str]:
    """Ordered, de-duplicated full-match strings across a list of compiled patterns."""
    out: list[str] = []
    for pat in patterns:
        for m in pat.finditer(text):
            s = m.group(0).strip()
            if s and s not in out:
                out.append(s)
    return out


def extract_layout_features(text: str, cfg: ExtractConfig) -> LayoutFeatures:
    """Derive layout signals from page text using the config-driven patterns.

    Pure and side-effect-free (no PDF/OCR here) so it is reused by both the
    native and OCR paths and is trivial to unit-test. All patterns come from
    ``ExtractConfig`` — there are no regex literals in this module.
    """
    text = text or ""

    page_xy: str | None = None
    for pat in cfg.page_x_of_y:
        m = pat.search(text)
        if m:
            page_xy = f"{m.group(1)}/{m.group(2)}" if m.groups() else m.group(0)
            break

    header: str | None = None
    for line in text.splitlines():
        if line.strip():
            header = line.strip()[:200]
            break

    return LayoutFeatures(
        header_text=header,
        form_code_candidates=_find_all(cfg.form_code, text),
        revision_candidates=_find_all(cfg.revision, text),
        signature_block_present=any(pat.search(text) for pat in cfg.signature),
        notary_block_present=any(pat.search(text) for pat in cfg.notary),
        page_x_of_y=page_xy,
        document_date=_first_document_date(text, cfg),  # D-1
    )


def extract_page(
    handle: PageHandle,
    cfg: ExtractConfig | None = None,
    *,
    ocr_select: "OcrCandidateSelector | None" = None,
    ocr_engine: "OcrEngine | None" = None,
    handwriting_engine: "OcrEngine | None" = None,
) -> ExtractedPage:
    """Produce the ExtractedPage (text + layout + ocr_quality_score) for a page.

    The returned object is exactly what the classifier (C3) consumes, so the
    classifier never touches the PDF directly.

    Reads the page using the handle's source locator: it opens
    ``handle.source_file_path`` and selects page ``source_page_number - 1``
    (see the PageHandle contract in backend/models.py). :func:`detect_text_layer`
    then decides whether the embedded text is native — native pages are tagged
    ``extraction_method="native"`` and skip OCR; image-only pages fall back to
    OCR (:func:`_ocr_page`). ``cfg`` supplies the layout patterns and OCR
    threshold; it is loaded from settings when omitted.

    ``ocr_select`` (F-6) is an optional callback that picks the best OCR candidate
    for a DETECTED handwritten/mixed page from several render-scale/PSM variants; the
    orchestrator supplies one backed by the classifier. When omitted, OCR is a single
    pass (printed behaviour, unchanged) — so every existing caller is unaffected.
    """
    if cfg is None:
        cfg = load_settings().extract
    if not handle.source_file_path:
        raise ValueError(
            "PageHandle.source_file_path is empty; C1 (ingest) must populate it so "
            "C2 can open the page (see PageHandle contract in backend/models.py)."
        )
    pdf_path = Path(handle.source_file_path)
    if not pdf_path.is_file():
        raise FileNotFoundError(f"Source PDF not found for page read: {pdf_path}")
    if handle.source_page_number < 1:
        raise ValueError(
            f"source_page_number must be >= 1, got {handle.source_page_number}"
        )

    page_index = handle.source_page_number - 1
    text = _read_page_text(pdf_path, page_index, handle.source_page_number)

    if detect_text_layer(text, min_chars=cfg.native_min_chars):
        return ExtractedPage(
            handle=handle,
            page_text=text or "",
            layout=extract_layout_features(text or "", cfg),
            ocr_quality_score=None,  # native text layer -> not OCR'd
            extraction_method=EXTRACTION_METHOD_NATIVE,
        )
    # F-7: build engines lazily when not injected. build_handwriting_engine returns
    # None (no specialised HTR) unless TrOCR is configured AND its local weights +
    # torch are present, so the default path is Tesseract-only and unchanged.
    base_engine = ocr_engine or build_ocr_engine(cfg)
    hw_engine = handwriting_engine
    if hw_engine is None and ocr_engine is None:
        hw_engine = build_handwriting_engine(cfg)
    return _ocr_page(
        handle, pdf_path, page_index, cfg,
        base_engine=base_engine, hw_engine=hw_engine, select=ocr_select,
    )


# --------------------------------------------------------------------------- #
# OCR fallback (image-only pages) — explicit, gated system dependency
# --------------------------------------------------------------------------- #
def ocr_available(cfg: ExtractConfig | None = None) -> bool:
    """Return True if a runnable Tesseract binary can be resolved.

    Resolution order: ``cfg.tesseract_cmd`` -> ``$TESSERACT_CMD`` -> ``PATH``
    (:func:`shutil.which`). An explicit path is validated and assigned to
    pytesseract so OCR uses it. Deliberately NOT cached: the check is cheap and
    it has a configuring side effect (a cached result could mask a just-installed
    binary or a test's monkeypatch).
    """
    import pytesseract  # local import: keep module import light / OCR-free

    explicit = (cfg.tesseract_cmd if cfg else None) or os.environ.get("TESSERACT_CMD")
    if explicit:
        if Path(explicit).is_file():
            pytesseract.pytesseract.tesseract_cmd = explicit
            return True
        logger.warning("Configured tesseract_cmd not found: %s", explicit)
        return False
    found = shutil.which("tesseract")
    if not found:
        # Not on PATH — probe common install locations so OCR works after a
        # standard install without the operator touching PATH or config.
        found = next((p for p in _COMMON_TESSERACT_PATHS if Path(p).is_file()), None)
    if found:
        pytesseract.pytesseract.tesseract_cmd = found
        return True
    return False


def _score_from_conf(conf_values) -> float | None:
    """OCR quality in 0-1 from Tesseract word confidences.

    Drops the ``-1`` sentinels (non-text / empty boxes), averages the rest, and
    normalizes by 100. Returns None when there are no valid confidences (a page
    with nothing OCR-able). The median is computed and logged too, as a second
    signal for tuning the threshold against real scans.
    """
    vals: list[float] = []
    for c in conf_values or []:
        try:
            f = float(c)
        except (TypeError, ValueError):
            continue
        if f >= 0:  # Tesseract uses -1 for non-text boxes
            vals.append(f)
    if not vals:
        return None
    mean = sum(vals) / len(vals)
    median = statistics.median(vals)
    logger.debug("OCR confidence: mean=%.1f median=%.1f n=%d", mean, median, len(vals))
    return round(mean / 100.0, 4)


# F-5: OCR word confidences separate printed from handwritten text cleanly.
# Printed text OCRs with high, tight confidences (mean ~90+, almost no low-conf
# words); handwriting OCRs low and spread out (mean ~25-45, most words below the
# low-confidence bar). Measured on real pilot scans: printed frac<60 ≈ 0.0,
# handwritten frac<60 ≈ 0.74-0.82. Defaults below sit well inside that gap; they
# are overridable via ExtractConfig so they can be tuned without a code change.
_HANDWRITING_LOW_CONF_BAR = 60.0  # a word scoring below this is "low confidence"


def _low_conf_fraction(conf_values) -> tuple[float, int]:
    """Fraction of valid OCR words scoring below the low-confidence bar, and count.

    Drops the ``-1`` non-text sentinels (same as :func:`_score_from_conf`).
    Returns ``(0.0, 0)`` when there are no valid confidences so a page with no
    OCR-able words is treated as "unknown modality" by the caller, not handwritten.
    """
    vals: list[float] = []
    for c in conf_values or []:
        try:
            f = float(c)
        except (TypeError, ValueError):
            continue
        if f >= 0:
            vals.append(f)
    if not vals:
        return 0.0, 0
    low = sum(1 for v in vals if v < _HANDWRITING_LOW_CONF_BAR)
    return low / len(vals), len(vals)


def detect_modality(conf_values, cfg: ExtractConfig) -> tuple[PageModality, float | None]:
    """Classify a page's modality from its OCR word-confidence distribution (F-5).

    Returns ``(modality, handwritten_word_fraction)``. The fraction is the share of
    valid OCR words below the low-confidence bar — the detector's raw signal, kept
    on the page for auditing/tuning.

      * fraction >= ``cfg.handwriting_fraction``          -> HANDWRITTEN
      * ``cfg.mixed_fraction`` <= fraction < handwriting  -> MIXED
      * fraction < ``cfg.mixed_fraction``                 -> PRINTED
      * no valid OCR words                                -> UNKNOWN (fraction None)

    Pure and side-effect-free (thresholds from config) so it is trivial to unit-test
    and reuse. Native (text-layer) pages never call this — they are printed.
    """
    fraction, n = _low_conf_fraction(conf_values)
    if n == 0:
        return PageModality.UNKNOWN, None
    if fraction >= cfg.handwriting_fraction:
        return PageModality.HANDWRITTEN, round(fraction, 4)
    if fraction >= cfg.mixed_fraction:
        return PageModality.MIXED, round(fraction, 4)
    return PageModality.PRINTED, round(fraction, 4)


def _degraded_ocr(handle: PageHandle, cfg: ExtractConfig, reason: str) -> ExtractedPage:
    """OCR unavailable/failed: keep the pipeline running with an empty, flaggable page."""
    logger.warning(
        "OCR skipped for %s p%d (%s); returning empty text — page will be flagged unreadable.",
        Path(handle.source_file_path).name,
        handle.source_page_number,
        reason,
    )
    return ExtractedPage(
        handle=handle,
        page_text="",
        layout=extract_layout_features("", cfg),
        ocr_quality_score=None,
        extraction_method=EXTRACTION_METHOD_OCR,
    )


def _render_page(pdf_path: Path, page_index: int, scale: float, *, doc=None):
    """Render one PDF page to a PIL image at ``scale``.

    ``doc`` is an optional already-open ``pypdfium2.PdfDocument`` (F-3): when supplied
    the document is NOT opened/closed here — the caller owns its lifetime, so a page
    boosted across several scales reuses one parse instead of re-parsing the whole file
    per scale. When ``doc`` is None the document is opened and closed for this one call
    (the original per-call behaviour, kept for standalone use / tests).

    The page handle is always closed in ``finally`` (F-8): a render that raises must not
    leak the native page handle. Never swallows the error — the caller degrades.
    """
    import pypdfium2 as pdfium

    own = doc is None
    pdf = pdfium.PdfDocument(str(pdf_path)) if own else doc
    try:
        page = pdf[page_index]
        try:
            return page.render(scale=scale).to_pil()
        finally:
            page.close()  # F-8: close even if render() raised
    finally:
        if own:
            pdf.close()


def _preprocess(pil):
    """Grayscale + autocontrast a rendered page for handwritten OCR (F-6).

    Light, dependency-free (Pillow only) enhancement that lifts faint handwriting
    off the page background without destroying strokes. Returns the input unchanged
    if PIL image ops are unavailable for any reason (never raises into OCR).
    """
    try:
        from PIL import ImageOps

        return ImageOps.autocontrast(ImageOps.grayscale(pil), cutoff=2)
    except Exception:  # noqa: BLE001 - preprocessing is best-effort
        return pil


# Default multiplier for the red-channel contrast-boost variant (F-9). Measured on a
# real faint blue-ink phone scan (all channels mean ~185): plain autocontrast and the
# Otsu ink threshold both left the ink too weak for Tesseract line detection AND for
# TrOCR (which reads only where Tesseract finds lines), so every page came back empty
# -> 'unknown'. Extracting the RED channel (blue/black ink is darkest there) and
# multiplying contrast by this factor pulled the strokes out: TrOCR then read
# "physician statement" at 0.97 fuzzy similarity where the raw read was a single char.
_CONTRAST_RED_FACTOR = 3.0


def _contrast_red(pil, cfg: ExtractConfig | None = None):
    """Red-channel + strong contrast boost for FAINT pen-on-paper scans (F-9).

    Naive grayscale weights blue heavily, so faint blue ink stays near paper luminance
    and both Tesseract's detector and TrOCR see a blank page. The red channel is where
    blue/black ink is darkest; multiplying its contrast (default ``_CONTRAST_RED_FACTOR``,
    overridable via ``cfg.contrast_red_factor``) separates faint strokes from a bright
    background where autocontrast alone cannot. Returns an ``RGB`` image (TrOCR expects
    3 channels; Tesseract is unaffected). Best-effort: returns the input unchanged on
    any failure, and is only ever ADDED as a boost candidate — the classifier-backed
    selector keeps it only if it reads better, so it can never regress a page.
    """
    try:
        from PIL import ImageEnhance

        factor = getattr(cfg, "contrast_red_factor", 0) if cfg is not None else 0
        if not factor or factor <= 0:
            factor = _CONTRAST_RED_FACTOR
        red = pil.convert("RGB").split()[0]
        boosted = ImageEnhance.Contrast(red).enhance(factor)
        # Back to RGB so a handwriting engine (TrOCR) that expects 3 channels accepts it.
        return boosted.convert("RGB")
    except Exception:  # noqa: BLE001 - preprocessing is best-effort
        return pil


# Fallback red-channel threshold for ink binarization when a data-driven threshold
# cannot be computed (degenerate histogram). Blue/black pen ink is DARK in the red
# channel while white paper is near 255, so a cut in this range separates ink from
# paper on typical phone photos of pen-on-paper.
_INK_RED_THRESHOLD = 150


def _otsu_threshold(histogram: list[int]) -> int | None:
    """Otsu's optimal threshold (0..255) for a 256-bin intensity histogram.

    Pure stdlib (no numpy): finds the threshold that maximises between-class variance,
    i.e. best separates a bimodal ink/paper distribution regardless of exposure. This
    adapts to lighting instead of a fixed cut (audit F-4). Returns None for a
    degenerate (single-value / empty) histogram so the caller uses the fixed fallback.
    """
    total = sum(histogram)
    if total == 0:
        return None
    sum_all = sum(i * h for i, h in enumerate(histogram))
    w_back = 0
    sum_back = 0.0
    best_var = -1.0
    threshold: int | None = None
    for t in range(256):
        w_back += histogram[t]
        if w_back == 0:
            continue
        w_fore = total - w_back
        if w_fore == 0:
            break
        sum_back += t * histogram[t]
        mean_back = sum_back / w_back
        mean_fore = (sum_all - sum_back) / w_fore
        between = w_back * w_fore * (mean_back - mean_fore) ** 2
        if between > best_var:
            best_var = between
            threshold = t
    return threshold


def _ink_binarize(pil, cfg: ExtractConfig | None = None):
    """Binarize a photo of pen-on-paper by thresholding the RED channel (F-7).

    Phone photos of **blue-ink** handwriting defeat naive luminance grayscale: the
    luminance formula weights blue heavily, so blue ink comes out nearly as light as
    the white paper and Tesseract sees a blank page (observed: neat blue block writing
    → empty OCR → page mis-tagged printed → ``unknown``). Blue (and black) ink is
    DARK in the red channel, so thresholding red isolates the strokes from the paper.

    The threshold is chosen ADAPTIVELY per image via Otsu's method (audit F-4), so an
    under- or over-exposed photo binarizes correctly instead of coming out all-ink or
    blank as a fixed cut would. ``cfg.ink_red_threshold`` (when > 0) forces a fixed
    threshold instead — an operator escape hatch for a deployment with unusual scans.
    The Otsu result is also clamped to a sane ink/paper band so a pathological
    histogram can't pick an absurd cut. Returns a 1-bit-style ``L`` image (ink=0,
    paper=255). Best-effort: returns the input unchanged on any failure.
    """
    try:
        rgb = pil.convert("RGB")
        red = rgb.split()[0]  # ink darkest in red for blue/black pen
        forced = getattr(cfg, "ink_red_threshold", 0) if cfg is not None else 0
        if forced and forced > 0:
            threshold = int(forced)
        else:
            otsu = _otsu_threshold(red.histogram()[:256])
            # Clamp to a plausible ink/paper separation band; fall back if unusable.
            if otsu is None:
                threshold = _INK_RED_THRESHOLD
            else:
                threshold = max(60, min(200, otsu))
        return red.point(lambda p: 0 if p < threshold else 255, mode="L")
    except Exception:  # noqa: BLE001 - preprocessing is best-effort
        return pil


def _ocr_image(
    handle: PageHandle,
    pil,
    cfg: ExtractConfig,
    engine: "OcrEngine",
    psm: int | None = None,
    *,
    force_modality: PageModality | None = None,
) -> ExtractedPage:
    """Run one OCR ``engine`` on a rendered image and build an :class:`ExtractedPage`.

    ``psm`` (Tesseract page-segmentation mode) is passed to engines that honour it;
    others ignore it. Modality + quality are derived from the engine's word
    confidences (F-5) — EXCEPT when ``force_modality`` is given (F-7): a dedicated
    handwriting engine (TrOCR) emits only a synthetic, uniform per-token confidence,
    so its confidence distribution would read as "printed" and wrongly suppress the
    handwritten-page fuzzy keyword matcher — the very thing that can read TrOCR's
    imperfect, word-order-shuffled output. Forcing the modality keeps such a read
    tagged for what it is. Never raises — an engine that cannot produce text returns
    an empty result and the page is built (and later flagged) from that.
    """
    result = engine.recognize(pil, psm=psm if engine.supports_psm else None)
    conf_values = result.confidences
    score = _score_from_conf(conf_values)
    modality, hw_fraction = detect_modality(conf_values, cfg)  # F-5
    if force_modality is not None:
        modality = force_modality
        # A forced modality means the confidence distribution can't be trusted to
        # describe this page (a dedicated HTR engine emits only a uniform synthetic
        # confidence, so detect_modality reads it as PRINTED, fraction ~0.0). Keep
        # the recorded handwritten_word_fraction CONSISTENT with the forced label
        # instead of leaving a HANDWRITTEN page tagged with a 0.0 handwritten
        # fraction — an internal contradiction that would poison threshold tuning.
        if force_modality in (PageModality.HANDWRITTEN, PageModality.MIXED):
            hw_fraction = None  # "not measurable from this engine's confidences"
    page_text = result.text
    return ExtractedPage(
        handle=handle,
        page_text=page_text,
        layout=extract_layout_features(page_text, cfg),
        ocr_quality_score=score,
        extraction_method=EXTRACTION_METHOD_OCR,
        modality=modality,
        handwritten_word_fraction=hw_fraction,
    )


# A selector picks the best OCR candidate for a page. The orchestrator supplies one
# backed by the classifier (best classification signal wins); when None, the first
# (default) candidate is kept. Signature: (candidates) -> chosen ExtractedPage.
OcrCandidateSelector = Callable[[list[ExtractedPage]], ExtractedPage]


def _ocr_candidates(
    handle: PageHandle,
    pdf_path: Path,
    page_index: int,
    cfg: ExtractConfig,
    base_engine: "OcrEngine",
    hw_engine: "OcrEngine | None",
    *,
    doc=None,
) -> list[ExtractedPage]:
    """Build the OCR candidate set for a handwritten page (F-6 + F-7).

    For each configured render scale:
      * F-6 — OCR with the **base** engine (Tesseract) at every configured PSM mode,
        across the raw image plus any preprocessing variants (geometry corrections,
        grayscale/autocontrast, red-channel ink binarization, red-channel contrast);
      * F-7 — if a **handwriting** engine (TrOCR) is available, OCR with it on the raw
        image AND on the red-channel contrast-boost variant. A handwriting transformer
        reads page CONTENT, so most Tesseract-oriented variants barely change its read
        (audit F-2: don't run it on all of them). But on a FAINT scan the raw image is
        too weak for TrOCR's Tesseract-based line detector to find any lines at all
        (observed: raw TrOCR read one character; the contrast variant read the full
        title). So TrOCR gets the two inputs that actually change its result — raw and
        contrast-boosted — not the full variant set.
    Different handwriting reads best under different scale/PSM/engine combinations, so
    the caller's selector keeps whichever candidate classifies best. Degraded (empty,
    no score) candidates are dropped. Returns an empty list only if nothing rendered.

    ``doc`` (F-3) is an optional open ``pypdfium2.PdfDocument`` reused across scales so
    the file is parsed once, not once per scale.
    """
    candidates: list[ExtractedPage] = []
    # F-5: probe the handwriting engine's availability ONCE, not per candidate image.
    # `available` may import torch / stat the weights dir, so re-checking it inside the
    # image loop (up to 8×/page) was pure waste.
    hw_ready = hw_engine is not None and hw_engine.available
    for scale in cfg.ocr_boost_scales:
        try:
            raw = _render_page(pdf_path, page_index, scale, doc=doc)
        except Exception as exc:  # noqa: BLE001 - a bad scale must not abort the rest
            logger.debug("ocr-boost: render failed at scale %s (%s)", scale, exc)
            continue
        images = [raw]
        # F-8: geometry corrections (resolution floor, orientation, deskew) produce an
        # extra candidate image the selector can pick. Applied to `raw` only when a
        # step is enabled in config (prepare_for_ocr is a no-op otherwise), so a page
        # that needs no correction adds no duplicate work and can never regress.
        prepared = prepare_for_ocr(raw, cfg)
        if prepared is not raw:
            images.append(prepared)
        # F-9: red-channel + strong contrast rescues FAINT blue-ink scans that naive
        # grayscale/autocontrast and the Otsu threshold all leave too weak to read.
        # Built once per scale and shared with the TrOCR pass below (it is the variant
        # that makes the difference for HTR on faint ink).
        contrast_red = _contrast_red(raw, cfg)
        if cfg.ocr_boost_preprocess:
            images.append(_preprocess(raw))
            # Red-channel binarization rescues blue-ink photos that naive grayscale
            # erases (see _ink_binarize). Cheap, and the selector drops it if it
            # classifies no better, so it never regresses a page that already read.
            images.append(_ink_binarize(raw, cfg))
            images.append(contrast_red)
        # F-6: Tesseract across every preprocessing variant × PSM (cheap per pass).
        for image in images:
            for psm in cfg.ocr_boost_psm_modes:
                page = _ocr_image(handle, image, cfg, base_engine, psm=psm)
                if page.page_text or page.ocr_quality_score is not None:
                    candidates.append(page)
        # F-7 (F-2 fix): the handwriting engine reads cursive Tesseract can't — run it
        # on the two inputs that actually change its read: the raw render and the
        # contrast-boosted variant (which rescues faint ink the raw image loses). It is
        # only ever run on a page the first pass detected as handwritten/mixed, and it
        # emits a per-line confidence but not Tesseract's word/PSM signal — so force
        # HANDWRITTEN modality. Without this the "printed" reading would disable the
        # fuzzy keyword matcher and TrOCR's imperfect, shuffled text would never match.
        if hw_ready:
            hw_inputs = [raw]
            if cfg.ocr_boost_preprocess and contrast_red is not raw:
                hw_inputs.append(contrast_red)
            for hw_img in hw_inputs:
                hw_page = _ocr_image(
                    handle, hw_img, cfg, hw_engine,
                    force_modality=PageModality.HANDWRITTEN,
                )
                if hw_page.page_text:
                    candidates.append(hw_page)
    return candidates


def _ocr_page(
    handle: PageHandle,
    pdf_path: Path,
    page_index: int,
    cfg: ExtractConfig,
    *,
    base_engine: "OcrEngine | None" = None,
    hw_engine: "OcrEngine | None" = None,
    select: OcrCandidateSelector | None = None,
) -> ExtractedPage:
    """OCR an image-only page via the configured engine(s); read text + confidences.

    Single-pass with the base engine by default (printed path, unchanged). When the
    first pass detects a handwritten/mixed page, ``cfg.ocr_boost_handwriting`` is on,
    and a ``select`` callback is supplied (the orchestrator's classifier-backed
    selector), it also OCRs the page across several render scales + PSM modes with
    light preprocessing (F-6) AND, when a handwriting engine (TrOCR) is available,
    with that engine (F-7) — then keeps the best-classifying candidate. Printed pages
    never incur the extra work. Never crashes on a missing engine — it degrades to an
    empty, low-quality page so a batch keeps moving and the page is routed to review.
    """
    start = time.perf_counter()
    engine = base_engine or build_ocr_engine(cfg)
    if not engine.available:
        return _degraded_ocr(handle, cfg, f"OCR engine {engine.name!r} unavailable")

    # F-3: open the source document ONCE and reuse it for the first render and every
    # boost-scale render, instead of re-parsing the whole PDF per render. Best-effort:
    # if pypdfium2 can't open it we degrade like any other render failure.
    import pypdfium2 as pdfium

    try:
        doc = pdfium.PdfDocument(str(pdf_path))
    except Exception as exc:  # noqa: BLE001 - open failure -> degrade, keep moving
        return _degraded_ocr(handle, cfg, f"render failed: {exc}")

    try:
        try:
            pil = _render_page(pdf_path, page_index, cfg.ocr_render_scale, doc=doc)
        except Exception as exc:  # noqa: BLE001 - render failure -> degrade, keep moving
            return _degraded_ocr(handle, cfg, f"render failed: {exc}")

        first = _ocr_image(handle, pil, cfg, engine)

        # The boost (multi-scale/PSM + ink binarization + HTR) runs for a detected
        # handwritten/mixed page AND for a page the first pass could barely read at all:
        # a near-empty read on an image-only page is the signature of ink that naive
        # grayscale erased (e.g. a blue-pen phone photo) — exactly what _ink_binarize
        # recovers — so it must not be dismissed as a blank printed page.
        barely_read = _significant_char_count(first.page_text) < _MIN_BOOST_CHARS
        boost = (
            cfg.ocr_boost_handwriting
            and select is not None
            and (
                first.modality in (PageModality.HANDWRITTEN, PageModality.MIXED)
                or barely_read
            )
        )
        if not boost:
            # Timing only — page id + engine + modality, never the recognised text.
            logger.info(
                "ocr: %s p%d single-pass in %.2fs (engine=%s, modality=%s)",
                handle.source_file_name, handle.source_page_number,
                time.perf_counter() - start, engine.name, first.modality.value,
            )
            return first

        candidates = [
            first,
            *_ocr_candidates(
                handle, pdf_path, page_index, cfg, engine, hw_engine, doc=doc
            ),
        ]
        chosen = select(candidates)
        # Timing and shape only — this is the expensive handwriting/boost path
        # (multi-scale + PSM + HTR). S-1: source_file_name is dropped in favour of
        # the content-hash id (a scan is routinely named after the member it
        # concerns), and the RECOGNISED TEXT is never logged. The previous DEBUG
        # line here logged 60 characters of it; that is document content, and the
        # candidate count plus the chosen engine answer the same diagnostic
        # question ("did the boost path pick a different engine?") without it.
        log_event(
            logger, logging.INFO, "ocr.boost",
            source_file_id=handle.source_file_id,
            source_page_number=handle.source_page_number,
            count=len(candidates),
            duration_seconds=round(time.perf_counter() - start, 3),
            engine=engine.name,
            result=hw_engine.name if hw_engine is not None else "none",
        )
        return chosen
    finally:
        try:
            doc.close()
        except Exception:  # noqa: BLE001 - close must never mask the real result
            pass


def _quality_floor_for(extracted: ExtractedPage, cfg: ExtractConfig) -> float:
    """The OCR-quality floor to judge this page against (F-5, modality-aware).

    Handwritten (and mixed) pages OCR at inherently lower Tesseract confidence than
    printed text even when the recognition is usable, so judging them against the
    printed-text ``ocr_min_quality`` would flag readable handwriting as unreadable.
    They get the lower ``ocr_min_quality_handwritten`` floor instead. Printed and
    unknown-modality pages keep the standard floor, so printed behaviour is unchanged.
    """
    if extracted.modality in (PageModality.HANDWRITTEN, PageModality.MIXED):
        return cfg.ocr_min_quality_handwritten
    return cfg.ocr_min_quality


def flag_low_quality(extracted: ExtractedPage, cfg: ExtractConfig) -> ExceptionReason | None:
    """Return ``ExceptionReason.UNREADABLE`` for a low-quality OCR page, else None.

    Config-driven: a page scoring below its (modality-aware) quality floor is
    flagged, as is a degraded OCR page (no binary / nothing OCR-able -> empty text,
    no score). Handwritten/mixed pages use the lower
    ``cfg.ocr_min_quality_handwritten`` floor (F-5) so legible handwriting is not
    discarded by a printed-text threshold; printed pages use ``cfg.ocr_min_quality``
    exactly as before. Native pages are never flagged here. A later stage (C5 Tag)
    copies this onto the record.
    """
    if extracted.extraction_method != EXTRACTION_METHOD_OCR:
        return None
    score = extracted.ocr_quality_score
    if score is None:
        return ExceptionReason.UNREADABLE if not extracted.page_text else None
    if score < _quality_floor_for(extracted, cfg):
        return ExceptionReason.UNREADABLE
    return None


# --------------------------------------------------------------------------- #
# Epic A orchestration — "read the documents" over a folder (C1 Ingest -> C2)
# --------------------------------------------------------------------------- #
@dataclass
class PageExtraction:
    """One page's Epic-A result: the extracted page plus its low-quality flag."""

    extracted: ExtractedPage
    exception_reason: ExceptionReason | None = None

    @property
    def needs_ocr_review(self) -> bool:
        """True when a poor OCR scan needs a human to check it (A-2)."""
        return self.exception_reason is ExceptionReason.UNREADABLE


@dataclass
class DocumentExtractionRun:
    """Result of running Epic A over a folder: ordered pages + an error manifest."""

    pages: list[PageExtraction]
    errors: ErrorManifest


def _build_boost_context(settings: Settings):
    """Build the OCR engines + classifier-backed selector for the handwriting boost.

    Returns ``(ocr_engine, handwriting_engine, ocr_select)`` so a handwritten/scanned
    page routed through the Epic-A batch entry points gets the SAME multi-PSM/TrOCR
    boost the pipeline orchestrator applies (audit F-1). Without this the batch path
    ran single-pass Tesseract only, so handwritten scans silently fell to ``unknown``.

    Best-effort: if the classifier/taxonomy cannot be built (e.g. a missing taxonomy
    file in a minimal environment) it returns ``(None, None, None)`` and the caller
    falls back to the original text-only single-pass extraction rather than crashing —
    the batch always keeps moving (F-7 / G-2 contract).
    """
    try:
        # Local imports: backend.classify imports backend.extract, so importing at
        # module load would create a cycle (mirrors split.py's pattern).
        from backend.classify import build_classifier, make_ocr_selector
        from backend.config import load_taxonomy
        from backend.ocr import build_handwriting_engine, build_ocr_engine

        taxonomy = load_taxonomy()
        classify_cfg = settings.classify
        classifier = build_classifier(
            taxonomy,
            confidence_floor=classify_cfg.min_confidence,
            weights=(
                classify_cfg.keyword_weight,
                classify_cfg.form_code_weight,
                classify_cfg.layout_weight,
            ),
            max_alternatives=classify_cfg.max_alternatives,
            vision_config=settings.vision,
            ml_config=settings.ml,
            settings_impl=classify_cfg.impl,
            fuzzy_keywords=classify_cfg.fuzzy_keywords,
            fuzzy_threshold=classify_cfg.fuzzy_threshold,
        )
        return (
            build_ocr_engine(settings.extract),
            build_handwriting_engine(settings.extract),
            make_ocr_selector(classifier),
        )
    except Exception as exc:  # noqa: BLE001 - degrade to text-only, never abort a batch
        logger.warning(
            "extract: could not build the handwriting-boost context (%s); the batch "
            "will use single-pass OCR. Handwritten/scanned pages may under-read. Use "
            "the Pipeline orchestrator for the full classifier-backed boost.",
            exc,
        )
        return None, None, None


def iter_page_extractions(
    input_dir: Path | str,
    *,
    settings: Settings | None = None,
    errors: ErrorManifest | None = None,
    boost: bool = True,
) -> Iterator[PageExtraction]:
    """Stream Epic-A results for every page under ``input_dir``, in order.

    Wires C1 (ingest) -> C2 (extract): pages are read one at a time (never the
    whole batch in memory), native text is used when present, image-only pages
    fall back to OCR (gracefully degrading if Tesseract is absent), layout signals
    are recorded, and low-quality scans are flagged. Corrupt PDFs are recorded in
    ``errors`` (when supplied) and skipped without aborting the batch.

    ``boost`` (default True, audit F-1): build the classifier-backed OCR selector +
    TrOCR engine ONCE and apply the handwriting boost to detected handwritten/mixed
    pages, so scanned/handwritten documents classify here just as they do in the
    pipeline orchestrator. Set ``boost=False`` for a lightweight, classifier-free,
    text-only pass (the old behaviour). The engines/selector are built a single time
    outside the loop, so TrOCR weights load at most once for the whole batch.
    """
    settings = settings or load_settings()
    cfg = settings.extract
    ocr_engine = hw_engine = ocr_select = None
    if boost:
        ocr_engine, hw_engine, ocr_select = _build_boost_context(settings)
    for handle in iter_blob_dir(Path(input_dir), errors=errors):
        page = extract_page(
            handle,
            cfg,
            ocr_select=ocr_select,
            ocr_engine=ocr_engine,
            handwriting_engine=hw_engine,
        )
        yield PageExtraction(extracted=page, exception_reason=flag_low_quality(page, cfg))


def extract_documents(
    input_dir: Path | str, *, settings: Settings | None = None
) -> DocumentExtractionRun:
    """Run Epic A over a folder and return all page results + the error manifest.

    Convenience wrapper over :func:`iter_page_extractions` that collects results
    (page handles are lightweight; page text is held per run). Use the iterator
    directly to stream very large batches straight to disk.
    """
    errors = ErrorManifest()
    pages = list(iter_page_extractions(input_dir, settings=settings, errors=errors))
    return DocumentExtractionRun(pages=pages, errors=errors)
