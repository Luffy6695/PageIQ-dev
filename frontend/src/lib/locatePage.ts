import type { IngestPage } from '../api'

/**
 * Result of trying to locate a preview page by its 1-based page number.
 *
 * The "Needs Review" navigation clicks a review row (which carries a
 * `source_page_number`) and asks the preview grid to jump to that page. That
 * lookup can fail two ways — the whole preview set is missing/empty, or the
 * requested page number isn't among the previews — and the caller must show the
 * project's standard error message rather than fail silently. Modelling the
 * outcome as a typed result keeps that decision testable without a DOM.
 */
export type LocatePageResult =
  | { ok: true; page: IngestPage }
  | { ok: false; reason: 'no_document'; message: string }
  | { ok: false; reason: 'page_not_found'; message: string }

/**
 * Find the preview page with the given 1-based `pageNumber`.
 *
 * Pure and DOM-free: given the pages a preview set exposes and a target page
 * number, it decides whether navigation is possible and, if not, why. The
 * component layer turns `ok: true` into a scroll+highlight and `ok: false` into
 * the standard notice.
 */
export function locatePage(
  pages: readonly IngestPage[] | null | undefined,
  pageNumber: number,
): LocatePageResult {
  if (!pages || pages.length === 0) {
    return {
      ok: false,
      reason: 'no_document',
      message: 'That document is no longer available to preview.',
    }
  }

  const page = pages.find((p) => p.page_number === pageNumber)
  if (!page) {
    return {
      ok: false,
      reason: 'page_not_found',
      message: `Page ${pageNumber} could not be found in this document.`,
    }
  }

  return { ok: true, page }
}
