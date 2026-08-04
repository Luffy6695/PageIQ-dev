import { useState } from 'react'

import type { UploadPipelineResponse } from '../types'
import DocumentResults from './DocumentResults'
import PipelineResults from './PipelineResults'

type View = 'page' | 'document'

interface Props {
  result: UploadPipelineResponse
  /** Page view's needs-review page links — focus the source page in the preview grid. */
  onOpenPage?: (pageNumber: number) => void
  /**
   * Hand a page off to the Review Workbench focused on it — the single place the
   * review controls live. Wired to the page-wise table's "Review Page" button and
   * to the document-wise view's per-page buttons.
   */
  onReviewPage?: (pageNumber: number) => void
}

/**
 * The swappable results interface: one panel where the reviewer toggles between
 * the page-wise view (`PipelineResults`, unchanged) and the document-wise view
 * (`DocumentResults`). Replaces the old split between the Pipeline results table
 * and the Completion drill-down — both classifications now live here.
 *
 * Page view is rendered by `PipelineResults` in its own `#results` panel. Document
 * view reuses the same panel/header/chip shell so the two views read as the same
 * surface, only the body swaps.
 */
export default function ResultsPanel({ result, onOpenPage, onReviewPage }: Props) {
  const [view, setView] = useState<View>('page')

  return (
    <div className="results-swappable">
      <div className="results-view-toggle" role="tablist" aria-label="Results view">
        <button
          type="button"
          role="tab"
          aria-selected={view === 'page'}
          className={`view-tab${view === 'page' ? ' is-active' : ''}`}
          onClick={() => setView('page')}
        >
          <i className="bi bi-file-earmark-text" aria-hidden="true" /> Page view
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={view === 'document'}
          className={`view-tab${view === 'document' ? ' is-active' : ''}`}
          onClick={() => setView('document')}
        >
          <i className="bi bi-files" aria-hidden="true" /> Document view
        </button>
      </div>

      {view === 'page' ? (
        <PipelineResults result={result} onOpenPage={onOpenPage} onReviewPage={onReviewPage} />
      ) : (
        <section id="results" className="results panel">
          <div className="results-header">
            <div className="panel-title">
              <h2>Pipeline results</h2>
              <span className="doc-context" title="The document this run classified">
                <i className="bi bi-file-earmark-pdf" aria-hidden="true" /> {result.file_name}
              </span>
            </div>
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

          <DocumentResults result={result} onOpenPage={onReviewPage} />
        </section>
      )}
    </div>
  )
}
