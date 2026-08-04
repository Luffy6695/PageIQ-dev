// Display-only helpers for the review queue table (E-1).
//
// Every page row shows a uniform "Part n/total" tag for its document instance
// (e.g. "Part 1/1" for a single-page instance, "Part 2/3" within a three-page
// one). This keeps the flair identical for OCR-scanned uploads — which tend to
// segment into single-page instances because scans carry no "Page X of Y"
// continuity signal — and native multi-page uploads, instead of the tag
// appearing only on the latter. Multi-page instances additionally get the
// grouping treatment (tint + top/bottom bracket) so their rows read as one unit.

/** Per-row display metadata derived from the page list, in display order. */
export interface RowDisplay {
  /** "Part n/total" label for this page within its document instance (always set). */
  partLabel: string
  /** True when the row belongs to a multi-page instance (grouping treatment). */
  grouped: boolean
  /** First row of a contiguous multi-page group — drives the top bracket. */
  isFirstInGroup: boolean
  /** Last row of a contiguous multi-page group — drives the bottom bracket. */
  isLastInGroup: boolean
}

/**
 * Derive per-row display metadata for the review queue, parallel to `pages`.
 * Part numbers are assigned in page order and every row gets a "Part n/total"
 * label; grouping treatment (tint/brackets) applies only to instances with more
 * than one page. Only `document_instance_id` is read, so this is trivially
 * testable without constructing full page records.
 */
export function computeRowDisplay(
  pages: ReadonlyArray<{ document_instance_id: string }>,
): RowDisplay[] {
  const totalByInstance = new Map<string, number>()
  for (const page of pages) {
    totalByInstance.set(
      page.document_instance_id,
      (totalByInstance.get(page.document_instance_id) ?? 0) + 1,
    )
  }

  const partByInstance = new Map<string, number>()
  return pages.map((page, i) => {
    const total = totalByInstance.get(page.document_instance_id) ?? 1
    const part = (partByInstance.get(page.document_instance_id) ?? 0) + 1
    partByInstance.set(page.document_instance_id, part)

    const grouped = total > 1
    const prev = pages[i - 1]?.document_instance_id
    const next = pages[i + 1]?.document_instance_id
    return {
      partLabel: `Part ${part}/${total}`,
      grouped,
      isFirstInGroup: grouped && prev !== page.document_instance_id,
      isLastInGroup: grouped && next !== page.document_instance_id,
    }
  })
}
