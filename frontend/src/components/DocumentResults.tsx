import { Fragment, useState } from 'react'

import { documentPdfUrl, downloadUrl } from '../api'
import type { UploadPipelineResponse } from '../types'
import {
  DocStatusBadge,
  SignalChips,
  StatusBadge,
  aggregateStatus,
  groupByInstance,
  hasSignals,
} from './resultViewShared'

interface Props {
  result: UploadPipelineResponse
  /**
   * Take the reviewer to a page's review bench. In the swappable results panel
   * this focuses the Review workbench on that page when it still needs review,
   * and otherwise falls back to highlighting the source page in the preview grid
   * — the parent (PreviewList) decides which, this view just asks to "open" it.
   */
  onOpenPage?: (pageNumber: number) => void
}

/**
 * Document-wise half of the swappable results interface. One row per document
 * instance (Doc 1..N) instead of one per page — page count, an aggregate
 * approval status, and a one-click download of that document's byte-preserved
 * PDF. Clicking a row drops down a deliberately lightweight per-page list (page
 * button → review bench, plus each page's status) — it does NOT repeat the full
 * page-wise columns, which live in the Page view.
 *
 * Visually it mirrors `PipelineResults` (same `.results.panel` / `.results-table`
 * shell, chips, and badges) so switching views feels like the same surface.
 */
export default function DocumentResults({ result, onOpenPage }: Props) {
  const docs = groupByInstance(result.pages)
  const [openInstance, setOpenInstance] = useState<string | null>(null)
  const [busyInstance, setBusyInstance] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)

  function toggle(instanceId: string) {
    setOpenInstance((current) => (current === instanceId ? null : instanceId))
  }

  async function download(instanceId: string, docType: string) {
    setBusyInstance(instanceId)
    setError(null)
    try {
      const stem = docType.replace(/[^A-Za-z0-9._-]+/g, '_').replace(/^_+|_+$/g, '') || 'document'
      await downloadUrl(documentPdfUrl(result.upload_id, instanceId), `${stem}.pdf`)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Download failed')
    } finally {
      setBusyInstance(null)
    }
  }

  return (
    <div className="results-table-wrap">
      {error && (
        <p className="notice" role="alert">
          {error}
        </p>
      )}
      <table className="results-table document-table">
        <thead>
          <tr>
            <th>Doc #</th>
            <th>Document</th>
            <th className="num">Pages</th>
            <th>Approval status</th>
            <th>Download</th>
            <th>Signals</th>
          </tr>
        </thead>
        <tbody>
          {docs.map((doc) => {
            const open = openInstance === doc.instanceId
            const busy = busyInstance === doc.instanceId
            // The document's signals = the union of its pages' signals, as chips.
            const docSignals = doc.pages.filter(hasSignals)
            return (
              <Fragment key={doc.instanceId}>
                <tr
                  className={`doc-row${open ? ' doc-row-open' : ''}`}
                  // Mouse convenience: a click anywhere on the row toggles it,
                  // EXCEPT on a nested control (the toggle button handles itself,
                  // and Download / page links must not also toggle). The toggle
                  // button below is the real, accessible control.
                  onClick={(e) => {
                    if (!(e.target as HTMLElement).closest('button, a')) toggle(doc.instanceId)
                  }}
                >
                  <td className="num doc-num-cell">
                    <button
                      type="button"
                      className="doc-row-toggle"
                      aria-expanded={open}
                      onClick={() => toggle(doc.instanceId)}
                      title={open ? 'Collapse this document' : 'Expand this document’s pages'}
                    >
                      <i
                        className={`bi ${open ? 'bi-chevron-down' : 'bi-chevron-right'} doc-chevron`}
                        aria-hidden="true"
                      />
                      <span className="chip chip-doc">Doc {doc.docNumber}</span>
                    </button>
                  </td>
                  <td>
                    <div className="type">{doc.document_type}</div>
                    <div className="family">{doc.document_family}</div>
                  </td>
                  <td className="num">{doc.pages.length}</td>
                  <td>
                    <DocStatusBadge status={aggregateStatus(doc.pages)} />
                  </td>
                  <td>
                    {/* stopPropagation so downloading doesn't also toggle the row. */}
                    <button
                      type="button"
                      className="btn btn-small"
                      disabled={busy}
                      onClick={(e) => {
                        e.stopPropagation()
                        download(doc.instanceId, doc.document_type)
                      }}
                      title={`Download ${doc.document_type} as a PDF`}
                    >
                      <i className="bi bi-download" aria-hidden="true" />{' '}
                      {busy ? 'Preparing…' : 'Download'}
                    </button>
                  </td>
                  <td className="signals">
                    {/* Signals are kept only if there's something to show — one
                        chip set per distinct signal across the document's pages. */}
                    {docSignals.length > 0 ? (
                      docSignals.slice(0, 1).map((p) => <SignalChips key={p.source_page_number} page={p} />)
                    ) : (
                      <span className="muted">—</span>
                    )}
                  </td>
                </tr>
                {open && (
                  <tr className="doc-detail-row">
                    <td colSpan={6}>
                      {/* Lightweight per-page list — page → review bench + status.
                          Deliberately NOT the full page-wise table (that's Page view). */}
                      <ul className="doc-page-list">
                        {doc.pages.map((p) => (
                          <li key={p.source_page_number} className="doc-page-item">
                            <button
                              type="button"
                              className="btn btn-small page-link"
                              onClick={() => onOpenPage?.(p.source_page_number)}
                              title={`Open page ${p.source_page_number} in the review bench`}
                            >
                              Page {p.source_page_number}
                            </button>
                            <StatusBadge page={p} />
                            {hasSignals(p) && (
                              <span className="doc-page-signals">
                                <SignalChips page={p} />
                              </span>
                            )}
                          </li>
                        ))}
                      </ul>
                    </td>
                  </tr>
                )}
              </Fragment>
            )
          })}
        </tbody>
      </table>
    </div>
  )
}
