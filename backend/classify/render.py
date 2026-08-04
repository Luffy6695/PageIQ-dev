"""Page-image rendering for the vision classifier (C3, vision impl).

The vision classifier consumes page *images*, but its interface input
(:class:`~backend.models.ExtractedPage`) carries only a source locator
(``handle.source_file_path`` + ``handle.source_page_number``). This module renders a
single page to a PIL image on demand, reusing the exact ``pypdfium2`` mechanism C2
(:mod:`backend.extract`) already uses for OCR rasterization — so the vision path adds
no new PDF dependency and inherits the pipeline's one-page-at-a-time streaming (never
the whole 1000-page blob in memory).

Robustness is the point: a corrupt, encrypted, empty, or out-of-range page returns
``None`` rather than raising, so a single bad page degrades to the classifier's
fallback and the batch keeps moving (error-handling requirement; C1/C9 record it).
"""
from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def render_page_image(
    source_file_path: str, source_page_number: int, *, scale: float = 2.0
):
    """Render one PDF page (1-based ``source_page_number``) to a PIL image.

    Opens ``source_file_path`` with ``pypdfium2``, selects page
    ``source_page_number - 1``, renders at ``scale`` (2.0 ≈ 144 dpi, matching C2's
    ``ocr_render_scale``), and returns a PIL image. The document is opened only long
    enough to render the one page, then closed (bounded memory on huge blobs).

    Returns ``None`` — never raises — for any failure mode: missing/empty path,
    file not found, corrupt or encrypted PDF, page index out of range, or a render
    error. The caller treats ``None`` as "could not read this page" and degrades to
    the fallback classifier.
    """
    if not source_file_path:
        logger.warning("vision-render: empty source_file_path; cannot render page")
        return None
    path = Path(source_file_path)
    if not path.is_file():
        logger.warning("vision-render: source PDF not found: %s", path)
        return None
    if source_page_number < 1:
        logger.warning("vision-render: page number must be >= 1, got %d", source_page_number)
        return None

    try:
        import pypdfium2 as pdfium  # noqa: PLC0415 - local import keeps module light
    except Exception as exc:  # noqa: BLE001 - pypdfium2 is a core dep; guard anyway
        logger.warning("vision-render: pypdfium2 unavailable (%s)", exc)
        return None

    page_index = source_page_number - 1
    pdf = None
    page = None
    try:
        pdf = pdfium.PdfDocument(str(path))
        n = len(pdf)
        if not 0 <= page_index < n:
            logger.warning(
                "vision-render: page %d out of range for %s (%d pages)",
                source_page_number, path.name, n,
            )
            return None
        page = pdf[page_index]
        image = page.render(scale=scale).to_pil()
        return image
    except Exception as exc:  # noqa: BLE001 - corrupt/encrypted/render failure -> None
        logger.warning(
            "vision-render: failed to render %s p%d (%s)",
            path.name, source_page_number, exc,
        )
        return None
    finally:
        try:
            if page is not None:
                page.close()
        except Exception:  # noqa: BLE001
            pass
        try:
            if pdf is not None:
                pdf.close()
        except Exception:  # noqa: BLE001
            pass
