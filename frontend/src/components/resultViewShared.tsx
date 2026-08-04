import type { PageRecord } from '../types'

/**
 * Shared building blocks for the swappable results interface (feat/swappable-
 * results-view). The page-wise view (`PipelineResults`) is owned by a separate
 * branch and is intentionally NOT imported from here; these helpers are small,
 * additive copies so the document-wise view can match its look without editing
 * that file. `groupByInstance` is lifted out of `CompletionView` so both the
 * completion summary and the document view share one grouping.
 */

/** Render a 0..1 confidence as a whole-percent string. */
export function pct(confidence: number): string {
  return `${Math.round(confidence * 100)}%`
}

/**
 * Per-page approval-status badge — the same visual vocabulary the page-wise
 * table uses, so a page reads identically in either view.
 */
export function StatusBadge({ page }: { page: PageRecord }) {
  switch (page.review_status) {
    case 'auto_approved':
      return <span className="badge badge-ok">Auto-approved</span>
    case 'reviewed':
      return <span className="badge badge-reviewed">Reviewed ✓</span>
    case 'rejected':
      return <span className="badge badge-rejected">Rejected ✕</span>
    case 'skipped':
      return <span className="badge badge-skipped">Skipped ⏭</span>
    default:
      return <span className="badge badge-review">Needs review</span>
  }
}

/** The signal chips (form code / signature / notary / OCR) shown for a page. */
export function SignalChips({ page }: { page: PageRecord }) {
  return (
    <>
      {page.form_code && <span className="chip">{page.form_code}</span>}
      {page.signature_present === 'yes' && <span className="chip">signature</span>}
      {page.notary_present === 'yes' && <span className="chip">notary</span>}
      {page.ocr_quality_score != null && (
        <span className="chip">OCR {pct(page.ocr_quality_score)}</span>
      )}
    </>
  )
}

/** True when a page carries at least one signal worth a chip. */
export function hasSignals(page: PageRecord): boolean {
  return Boolean(
    page.form_code ||
      page.signature_present === 'yes' ||
      page.notary_present === 'yes' ||
      page.ocr_quality_score != null,
  )
}

/** One named document (a document instance), in page order. */
export interface DocGroup {
  instanceId: string
  docNumber: number
  document_type: string
  document_family: string
  pages: PageRecord[]
}

/** Group a run's pages into named documents, in first-seen order (stable Doc 1..N). */
export function groupByInstance(pages: ReadonlyArray<PageRecord>): DocGroup[] {
  const order: string[] = []
  const groups = new Map<string, DocGroup>()
  for (const p of pages) {
    let g = groups.get(p.document_instance_id)
    if (!g) {
      order.push(p.document_instance_id)
      g = {
        instanceId: p.document_instance_id,
        docNumber: order.length,
        document_type: p.document_type,
        document_family: p.document_family,
        pages: [],
      }
      groups.set(p.document_instance_id, g)
    }
    g.pages.push(p)
  }
  return order.map((id) => groups.get(id)!)
}

/** A document-level rollup of its pages' review states, worst-first by priority. */
export interface DocStatus {
  label: string
  tone: 'ok' | 'reviewed' | 'review' | 'rejected' | 'skipped'
}

/**
 * Aggregate a document's approval status from its pages. Priority is worst-first
 * so an unresolved document never reads as done: needs-review > rejected >
 * skipped > (reviewed vs auto-approved).
 */
export function aggregateStatus(pages: ReadonlyArray<PageRecord>): DocStatus {
  const count = (status: string) => pages.filter((p) => p.review_status === status).length
  const needsReview = count('needs_review')
  const rejected = count('rejected')
  const skipped = count('skipped')
  const reviewed = count('reviewed')
  if (needsReview > 0) return { label: `${needsReview} to review`, tone: 'review' }
  if (rejected > 0) return { label: `${rejected} rejected`, tone: 'rejected' }
  if (skipped > 0) return { label: `${skipped} skipped`, tone: 'skipped' }
  if (reviewed > 0) return { label: 'Reviewed ✓', tone: 'reviewed' }
  return { label: 'Auto-approved', tone: 'ok' }
}

/** Render an aggregate document status as a badge, matching the per-page vocabulary. */
export function DocStatusBadge({ status }: { status: DocStatus }) {
  return <span className={`badge badge-${status.tone}`}>{status.label}</span>
}
