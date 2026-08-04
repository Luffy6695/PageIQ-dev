import { Fragment, useEffect, useRef, useState } from 'react'

import { pageImageUrl } from '../api'
import { actorName, useAuth } from '../auth'
import { computeRowDisplay } from '../reviewGrouping'
import type { PageRecord, UploadPipelineResponse } from '../types'

interface Props {
  result: UploadPipelineResponse
  /**
   * Reserved: the run that drives the table. The table itself no longer writes to
   * the run (all review actions and Reset moved to the Review Workbench), so it is
   * accepted for interface compatibility but not used here.
   */
  onUpdated?: (updated: UploadPipelineResponse) => void
  /**
   * Open the source page a review row points at (scrolls the preview grid to it
   * and highlights it). Optional so the component still renders standalone.
   */
  onOpenPage?: (pageNumber: number) => void
  /**
   * Take a needs-review row into the Review Workbench for that page: the review
   * actions (confirm / correct / skip / reject) live there, not in this table,
   * so the table's "Review Page" button hands off to the workbench rather than
   * duplicating the controls. Optional so the component still renders standalone
   * (the button falls back to the inline source-page preview when absent).
   */
  onReviewPage?: (pageNumber: number) => void
}

function pct(confidence: number): string {
  return `${Math.round(confidence * 100)}%`
}

/** Turn a snake_case reason (e.g. "low_confidence") into Title Case ("Low Confidence"). */
function titleCase(reason: string): string {
  return reason
    .split('_')
    .map((word) => (word ? word[0].toUpperCase() + word.slice(1) : word))
    .join(' ')
}

function pageIdOf(page: PageRecord): string {
  return `${page.source_file_id}#p${page.source_page_number}`
}

function StatusBadge({ page }: { page: PageRecord }) {
  if (page.review_status === 'auto_approved') {
    return <span className="badge badge-ok">Auto-approved</span>
  }
  if (page.review_status === 'reviewed') {
    return <span className="badge badge-reviewed">Reviewed ✓</span>
  }
  if (page.review_status === 'rejected') {
    return <span className="badge badge-rejected">Rejected ✕</span>
  }
  if (page.review_status === 'skipped') {
    return <span className="badge badge-skipped">Skipped ⏭</span>
  }
  return <span className="badge badge-review">Needs review</span>
}

/**
 * The tagged output of a full pipeline run over one uploaded PDF, in its own
 * box stamped with the source document's name: summary chips, a per-page
 * result table (type, confidence, grouping, routing), and the human-in-the-loop
 * confirm/correct controls (E-1). Artifact downloads live in the sibling
 * ArtifactDownloads box.
 */
export default function PipelineResults({ result, onOpenPage, onReviewPage }: Props) {
  // Identity is session-derived (Epic M): the reviewer is the signed-in user, shown
  // in the header. The table is now a read-only overview + navigation surface — the
  // confirm / correct / skip / reject / reset actions all live in the Review
  // Workbench, reached via "Review Page".
  const { user } = useAuth()
  const reviewerId = actorName(user)
  // Which row's source-page preview is expanded (by page id), and which page
  // images failed to load — so the preview lazy-loads and errors inline without
  // breaking the row.
  const [openPreview, setOpenPreview] = useState<string | null>(null)
  const [imageError, setImageError] = useState<Record<string, boolean>>({})

  // Preview-row DOM nodes, keyed by page id, so we can center the open one.
  const previewRefs = useRef<Map<string, HTMLTableRowElement>>(new Map())

  function togglePreview(pageId: string) {
    setOpenPreview((current) => (current === pageId ? null : pageId))
  }

  /**
   * Bring the open preview to the middle of the viewport. Scrolls the page so
   * the preview's own centre lines up with the viewport centre — computed from
   * the element's absolute position rather than `scrollIntoView`, so a tall
   * preview lands reliably in the centre instead of near the top.
   */
  function centerPreview(pageId: string) {
    const node = previewRefs.current.get(pageId)
    if (!node) return
    const rect = node.getBoundingClientRect()
    const currentTop = rect.top + window.scrollY
    const target = currentTop - Math.max(0, (window.innerHeight - rect.height) / 2)
    window.scrollTo({ top: Math.max(0, target), behavior: 'smooth' })
  }

  // Center the preview when it opens, then again once the image has loaded and
  // the row has its real height (see the image's onLoad).
  useEffect(() => {
    if (openPreview) centerPreview(openPreview)
  }, [openPreview])

  // Stable "Doc 1..N" labels per document instance, in page order.
  const docNumber = new Map<string, number>()
  for (const page of result.pages) {
    if (!docNumber.has(page.document_instance_id)) {
      docNumber.set(page.document_instance_id, docNumber.size + 1)
    }
  }

  // "Part N" labels + row grouping for multi-page instances (E-1 display fix).
  const rowDisplay = computeRowDisplay(result.pages)

  return (
    <section id="results" className="results panel">
      <div className="results-header">
        <div className="panel-title">
          <h2>Pipeline results</h2>
          <span className="doc-context" title="The document this run classified">
            <i className="bi bi-file-earmark-pdf" aria-hidden="true" /> {result.file_name}
          </span>
        </div>
        <span className="reviewer-id" title="Actions are recorded against your signed-in account">
          Reviewer&nbsp;<strong>{reviewerId}</strong>
        </span>
        <span className="muted">classifier {result.classifier_version}</span>
      </div>

      <div className="summary-chips">
        <span className="chip">{result.pages_processed} pages</span>
        <span className="chip">{result.document_instances} Classified Documents</span>
        <span className="chip chip-ok">{result.auto_approved} auto-approved</span>
        <span className="chip chip-review">{result.needs_review} to review</span>
        <span className={result.audit_chain_verified ? 'chip chip-ok' : 'chip chip-review'}>
          {result.audit_chain_verified ? '✓ audit chain verified' : 'audit chain unverified'}
        </span>
      </div>

      <div className="results-table-wrap">
        <table className="results-table">
          <thead>
            <tr>
              <th>Page</th>
              <th>Document type</th>
              <th>Confidence</th>
              <th>Document</th>
              <th>Status</th>
              <th>Review</th>
              <th>Signals</th>
            </tr>
          </thead>
          <tbody>
            {result.pages.map((page, i) => {
              const pageId = pageIdOf(page)
              const previewOpen = openPreview === pageId
              const isSkipped = page.review_status === 'skipped'
              const rd = rowDisplay[i]
              const rowClass = [
                rd.grouped && 'row-grouped',
                rd.grouped && rd.isFirstInGroup && 'row-group-first',
                rd.grouped && rd.isLastInGroup && 'row-group-last',
                isSkipped && 'row-skipped',
              ]
                .filter(Boolean)
                .join(' ') || undefined
              return (
                <Fragment key={pageId}>
                <tr className={rowClass}>
                  <td className="num">
                    {onOpenPage && page.review_status === 'needs_review' ? (
                      <button
                        type="button"
                        className="page-link"
                        onClick={() => onOpenPage(page.source_page_number)}
                        aria-label={`Open page ${page.source_page_number} for review`}
                      >
                        {page.source_page_number}
                      </button>
                    ) : (
                      page.source_page_number
                    )}
                  </td>
                  <td>
                    <div className="type">
                      {page.document_type}
                      {rd.partLabel && <span className="part-tag">{rd.partLabel}</span>}
                    </div>
                    <div className="family">{page.document_family}</div>
                    {page.alternatives.length > 0 && (
                      <div className="alts">
                        also:{' '}
                        {/* Up to 5 alternatives (AC1), shown as plain labels. One-click
                            correction now lives in the Review Workbench (reached via
                            "Review Page"), so the batch table only reports them. */}
                        {page.alternatives.slice(0, 5).map((a, ai) => (
                          <Fragment key={a.document_type}>
                            {ai > 0 && ', '}
                            <span>
                              {a.document_type} ({pct(a.confidence)})
                            </span>
                          </Fragment>
                        ))}
                      </div>
                    )}
                  </td>
                  <td>
                    <div className="conf-bar">
                      <div
                        className="conf-fill"
                        style={{ width: pct(page.classification_confidence) }}
                      />
                    </div>
                    <span className="conf-num">{pct(page.classification_confidence)}</span>
                  </td>
                  <td className="doc-cell">
                    <span className="chip chip-doc">Doc {docNumber.get(page.document_instance_id)}</span>
                    <span className="muted"> page {page.page_of_document}</span>
                  </td>
                  <td>
                    <StatusBadge page={page} />
                    {page.routing_reason && page.review_status === 'needs_review' && (
                      <div className="reason">{titleCase(page.routing_reason)}</div>
                    )}
                    {page.exception_reason && (
                      <div className="reason reason-exc">{titleCase(page.exception_reason)}</div>
                    )}
                    {page.reviewer_id && (
                      <div className="reason reason-by">by {page.reviewer_id}</div>
                    )}
                    {/* Undo (Reset) now lives on the Review Workbench, reached via
                        "Review Page" — the table no longer duplicates it. */}
                  </td>
                  <td>
                    <div className="review-cell">
                      {onReviewPage ? (
                        /* Every row hands off to the Review Workbench for THAT exact
                           page — the single place decisions (and undo) live, so the
                           table never duplicates those controls. A needs-review page
                           opens with the full controls; an already-decided page opens
                           read-only there with a Reset. */
                        <button
                          type="button"
                          className="btn btn-small btn-primary review-page"
                          onClick={() => onReviewPage(page.source_page_number)}
                          title={
                            page.review_status === 'needs_review'
                              ? 'Open this page in the Review Workbench to confirm, correct, skip or reject it'
                              : 'Open this page in the Review Workbench (read-only; Reset to review it again)'
                          }
                        >
                          <i className="bi bi-clipboard2-check" aria-hidden="true" /> Review Page
                        </button>
                      ) : (
                        /* Standalone fallback when no workbench navigation is wired:
                           the read-only inline source-page preview. */
                        <button
                          type="button"
                          className="btn btn-small preview-toggle"
                          aria-expanded={previewOpen}
                          onClick={() => togglePreview(pageId)}
                          title="Show or hide the source page image for this row"
                        >
                          <i className="bi bi-image" aria-hidden="true" /> Page Preview
                        </button>
                      )}
                    </div>
                  </td>
                  <td className="signals">
                    {page.form_code && <span className="chip">{page.form_code}</span>}
                    {page.signature_present === 'yes' && <span className="chip">signature</span>}
                    {page.notary_present === 'yes' && <span className="chip">notary</span>}
                    {page.ocr_quality_score != null && (
                      <span className="chip">OCR {pct(page.ocr_quality_score)}</span>
                    )}
                  </td>
                </tr>
                {previewOpen && (
                  <tr
                    className="page-preview-row"
                    ref={(node) => {
                      if (node) previewRefs.current.set(pageId, node)
                      else previewRefs.current.delete(pageId)
                    }}
                  >
                    <td colSpan={7}>
                      <div className="page-preview">
                        <div className="page-preview-head">
                          Source page {page.source_page_number} — {page.source_file_name}
                        </div>
                        {imageError[pageId] ? (
                          <p className="notice page-preview-error">
                            Could not load the image for page {page.source_page_number}. The source
                            file may be missing or unavailable.
                          </p>
                        ) : (
                          <img
                            className="page-preview-img"
                            src={pageImageUrl(result.upload_id, page.source_page_number)}
                            alt={`Source page ${page.source_page_number} of ${page.source_file_name}`}
                            loading="lazy"
                            onLoad={() => centerPreview(pageId)}
                            onError={() =>
                              setImageError((e) => ({ ...e, [pageId]: true }))
                            }
                          />
                        )}
                      </div>
                    </td>
                  </tr>
                )}
                </Fragment>
              )
            })}
          </tbody>
        </table>
      </div>
    </section>
  )
}
