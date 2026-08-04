import { useEffect, useRef, useState } from 'react'

import { downloadUrl, rawUrl, runPipelineOnUpload } from '../api'
import type { PipelineJobStatus, UploadResponse } from '../api'
import { canUpload, useAuth } from '../auth'
import { locatePage } from '../lib/locatePage'
import type { UploadPipelineResponse } from '../types'
import ArtifactDownloads from './ArtifactDownloads'
import CompletionView from './CompletionView'
import ResultsPanel from './ResultsPanel'
import ReviewWorkbench from './ReviewWorkbench'

interface Props {
  result: UploadResponse
  /** Told whether a pipeline run currently exists, so the section nav can
   *  enable/disable its Results and Outputs links. */
  onPipelineChange?: (hasPipeline: boolean) => void
  /** Told whether any page still needs review, so the section nav can
   *  enable/disable its Review (workbench) link. */
  onReviewChange?: (hasReview: boolean) => void
}

/**
 * Everything about one upload, as a stack of clearly separated boxes so the
 * user always knows which document they are looking at:
 *
 *   1. Document tile — file name, page count, Download original / Run pipeline.
 *   2. Pipeline results (after a run) — its own box, stamped with the file name.
 *   3. Run outputs (after a run) — downloadable artifacts, also stamped.
 *   4. Page previews — the per-page grid, also stamped.
 *
 * `preview_kind` decides the preview layout:
 *   - "image" — per-page PNG thumbnails (rendered by the backend).
 *   - "pdf"   — renderer unavailable, so embed the original PDF once and list
 *               the per-page text excerpts alongside it.
 */
export default function PreviewList({ result, onPipelineChange, onReviewChange }: Props) {
  const [running, setRunning] = useState(false)
  const [pipeline, setPipeline] = useState<UploadPipelineResponse | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [activePage, setActivePage] = useState<number | null>(null)
  // Live page-wise progress reported by the pipeline job while it runs.
  const [progress, setProgress] = useState<PipelineJobStatus | null>(null)
  // The page id the reviewer navigated to via "Review Page", so the workbench
  // shows that exact page instead of the front of the queue. Cleared once they
  // act on it (or reset by a fresh navigation).
  const [focusedPageId, setFocusedPageId] = useState<string | null>(null)
  // Set by "Review Page" so the post-render effect scrolls the workbench into view;
  // Prev/Next paging leaves it false (the reviewer is already looking at the panel).
  const scrollOnFocusRef = useRef(false)
  const { user } = useAuth()
  const runAllowed = canUpload(user)  // running a batch is an Operator capability (§4)

  const base = result.file_name.replace(/\.pdf$/i, '')

  // This component only mounts after an upload succeeds (and remounts per
  // upload via its `upload_id` key), so scrolling the document tile — with its
  // "Run DocSort pipeline" action — into view on mount makes completion
  // visually obvious without firing on button click or a failed upload.
  const rootRef = useRef<HTMLElement>(null)
  useEffect(() => {
    rootRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' })
  }, [])

  // The review workbench shows while any page still needs review OR any page was
  // skipped (so the end-of-session "Review skipped" prompt has somewhere to live),
  // OR the reviewer navigated to a specific page via "Review Page" (so an already
  // decided page can be opened even in an otherwise-clear run).
  // Single source of truth for both the nav link and the render below.
  const showWorkbench =
    pipeline !== null &&
    (pipeline.needs_review > 0 ||
      pipeline.pages.some((p) => p.review_status === 'skipped') ||
      focusedPageId !== null)

  // Keep the section nav in sync with whether a run exists and whether the
  // review workbench is currently showing.
  useEffect(() => {
    onPipelineChange?.(pipeline !== null)
  }, [pipeline, onPipelineChange])
  useEffect(() => {
    onReviewChange?.(showWorkbench)
  }, [showWorkbench, onReviewChange])

  // Page-card DOM nodes, keyed by 1-based page number, so a review click can
  // scroll the matching preview into view and briefly highlight it.
  const pageRefs = useRef<Map<number, HTMLLIElement>>(new Map())

  /**
   * Open the source page a "Needs review" row points at: locate it in the
   * preview set, scroll it into view, and highlight it. Reuses the existing
   * page grid — no separate viewer. Shows the standard notice if the page or
   * document can't be located.
   */
  function openPage(pageNumber: number) {
    const found = locatePage(result.pages, pageNumber)
    if (!found.ok) {
      setError(found.message)
      return
    }
    setError(null)
    const node = pageRefs.current.get(pageNumber)
    if (!node) {
      // The page exists in metadata but its card isn't mounted — treat as a
      // navigation failure rather than silently doing nothing.
      setError(`Page ${pageNumber} could not be found in this document.`)
      return
    }
    setActivePage(pageNumber)
    node.scrollIntoView({ behavior: 'smooth', block: 'center' })
  }

  /**
   * Take any results row into the Review Workbench focused on THAT exact page —
   * the workbench is the single place the confirm / correct / skip / reject (and
   * undo) controls live, so the table hands off here rather than duplicating them.
   * Sets the focused page id so the workbench shows the clicked page (read-only
   * with a Reset if it is already decided; full controls if it still needs
   * review), then brings the workbench into view and moves focus to its heading —
   * the same section the top-nav "Review" link targets.
   *
   * Guards the invalid/missing page the same way `openPage` does (via the shared
   * `locatePage`), and surfaces the standard notice if the workbench isn't mounted
   * (a run with no reviewable/skipped pages) rather than scrolling nowhere.
   */
  function openWorkbench(pageNumber: number) {
    const found = locatePage(result.pages, pageNumber)
    if (!found.ok) {
      setError(found.message)
      return
    }
    // Resolve the page id the workbench keys on (source_file_id#pN) from the run.
    const record = pipeline?.pages.find((p) => p.source_page_number === pageNumber)
    if (!record) {
      setError(`Page ${pageNumber} could not be found in this document.`)
      return
    }
    setFocusedPageId(`${record.source_file_id}#p${record.source_page_number}`)
    setError(null)
    // Defer the scroll/focus to after the workbench has actually rendered for this
    // focus change (see the effect below). Setting focus can *mount* the workbench
    // for an otherwise-clear run, and that mount only lands after React commits —
    // so doing it here (or in a bare rAF) would race the mount and miss the node.
    scrollOnFocusRef.current = true
  }

  // Once the workbench has rendered the freshly-focused page, bring it into view
  // and move focus to its heading (keyboard / SR users land on the page under
  // review, not the top). Runs post-commit, so the section is mounted even when the
  // focus change is what mounted it — no missed node, no spurious "not available".
  useEffect(() => {
    if (!scrollOnFocusRef.current) return
    scrollOnFocusRef.current = false
    const section = document.getElementById('workbench')
    if (!section) return
    section.scrollIntoView({ behavior: 'smooth', block: 'start' })
    section.querySelector<HTMLElement>('.workbench-page-title')?.focus()
  }, [focusedPageId])

  async function handleRunPipeline() {
    setRunning(true)
    setError(null)
    setFocusedPageId(null) // a fresh run invalidates any prior navigation target
    setProgress(null)
    try {
      setPipeline(await runPipelineOnUpload(result.upload_id, setProgress))
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Pipeline run failed')
    } finally {
      setRunning(false)
      setProgress(null)
    }
  }

  async function download(url: string, filename: string) {
    try {
      await downloadUrl(url, filename)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Download failed')
    }
  }

  /**
   * Label for HOW a page's text was (or will be) extracted, shown as a tag on
   * the text box under each thumbnail. Before the pipeline runs it reflects the
   * upload preview's embedded-text check; after a run it upgrades to the
   * pipeline's actual result (an OCR'd page carries an ocr_quality_score).
   */
  function textSourceTag(pageNumber: number, source?: 'native' | 'image') {
    const record = pipeline?.pages.find((p) => p.source_page_number === pageNumber)
    if (record) {
      if (record.ocr_quality_score != null) {
        return {
          label: `OCR extracted · ${Math.round(record.ocr_quality_score * 100)}%`,
          kind: 'ocr' as const,
        }
      }
      if (source === 'image') return { label: 'OCR extracted', kind: 'ocr' as const }
      return { label: 'Native text layer', kind: 'native' as const }
    }
    if (source === 'image') {
      return { label: 'Scan — OCR at pipeline run', kind: 'ocr' as const }
    }
    return { label: 'Embedded text layer', kind: 'native' as const }
  }

  return (
    <>
      <section ref={rootRef} className="previews panel" aria-label="Uploaded document">
        <div className="previews-header">
          <div>
            <h2>{result.file_name}</h2>
            <p className="subtitle">
              {result.page_count} page{result.page_count === 1 ? '' : 's'} · preview:{' '}
              {result.preview_kind === 'image' ? 'thumbnails' : 'embedded PDF'}
            </p>
          </div>
          <div className="previews-actions">
            <button
              type="button"
              className="btn"
              title="Save an exact copy of the PDF you uploaded"
              onClick={() => download(rawUrl(result.upload_id), result.file_name)}
            >
              Download original
            </button>
            <button
              type="button"
              className="btn btn-primary"
              title={
                runAllowed
                  ? 'Classify, segment and route every page of this document'
                  : 'Your role cannot run the pipeline'
              }
              onClick={handleRunPipeline}
              disabled={running || !runAllowed}
            >
              {running ? 'Running pipeline…' : 'Run DocSort pipeline'}
            </button>
            {running && <span className="spinner" aria-label="Running" />}
          </div>
        </div>

        {running &&
          (() => {
            const total = progress?.pages_total ?? result.page_count
            const done = progress?.pages_done ?? 0
            const preparing = !progress || progress.status === 'queued' || done === 0
            const pct = total ? Math.min(100, Math.round((done / total) * 100)) : 0
            return (
              <div className="pipeline-progress" aria-live="polite">
                <p className="subtitle">
                  {preparing
                    ? 'Preparing… loading models and reading the document'
                    : total
                      ? `Processing page ${Math.min(done + 1, total)} of ${total}…`
                      : `Processed ${done} page${done === 1 ? '' : 's'}…`}
                </p>
                <div
                  className="progress-track"
                  role="progressbar"
                  aria-valuemin={0}
                  aria-valuemax={100}
                  aria-valuenow={pct}
                  aria-label="Pipeline progress"
                >
                  <div
                    className={`progress-fill${preparing ? ' progress-fill-indeterminate' : ''}`}
                    style={preparing ? undefined : { width: `${pct}%` }}
                  />
                </div>
              </div>
            )
          })()}

        {error && <p className="notice">{error}</p>}
      </section>

      {/* Section order follows the workflow (and the top nav) top-to-bottom:
          Preview (this page grid) → Review (workbench) → Results (table) →
          Outputs (downloads). The page grid sits with the document tile above as
          the "Preview" step — you see the source pages before running/reviewing. */}
      <section id="preview" className="page-previews panel" aria-label="Page previews">
        <div className="panel-title">
          <h2>Page previews</h2>
          <span className="doc-context" title="The document these pages belong to">
            <i className="bi bi-file-earmark-pdf" aria-hidden="true" /> {result.file_name}
          </span>
        </div>
        <p className="subtitle">
          Every page of the uploaded document as received
          {pipeline ? ' — “Needs review” page numbers in the results below jump here' : ''}.
        </p>

        {result.preview_kind === 'pdf' && (
          <embed src={rawUrl(result.upload_id)} type="application/pdf" className="pdf-embed" />
        )}

        <ol className="page-grid">
          {result.pages.map((page) => (
            <li
              key={page.page_number}
              ref={(node) => {
                if (node) pageRefs.current.set(page.page_number, node)
                else pageRefs.current.delete(page.page_number)
              }}
              className={
                activePage === page.page_number ? 'page-card page-card-active' : 'page-card'
              }>
              <div className="page-head">Page {page.page_number}</div>
              {result.preview_kind === 'image' && (
                <img
                  className="thumb"
                  src={page.preview_url}
                  alt={`Page ${page.page_number} preview`}
                  loading="lazy"
                />
              )}
              {(() => {
                const tag = textSourceTag(page.page_number, page.text_source)
                return (
                  <span className={`text-source-tag text-source-${tag.kind}`}>{tag.label}</span>
                )
              })()}
              <p className="excerpt">
                {page.text_excerpt ? (
                  page.text_excerpt
                ) : (
                  <em>No embedded text — this page is a scan; text is OCR-extracted when the pipeline runs.</em>
                )}
              </p>
              {result.preview_kind === 'image' && (
                <button
                  type="button"
                  className="btn btn-small"
                  onClick={() => download(page.preview_url, `${base}-p${page.page_number}.png`)}
                >
                  Download page
                </button>
              )}
            </li>
          ))}
        </ol>
      </section>

      {/* H-1 workbench: the focused, page-at-a-time review surface (image left,
          prediction right). Kept mounted while any page still needs review OR any
          page was skipped — so once the main queue is clear the workbench shows the
          end-of-session "Review skipped pages" prompt rather than vanishing. It
          collapses to a plain "No more pages" state only when nothing is left. The
          results table below is the full batch overview and stays available. */}
      {showWorkbench && pipeline && (
        <ReviewWorkbench
          result={pipeline}
          onUpdated={setPipeline}
          focusedPageId={focusedPageId}
          onClearFocus={() => setFocusedPageId(null)}
          onNavigatePage={setFocusedPageId}
        />
      )}
      {pipeline && (
        <ResultsPanel
          result={pipeline}
          onOpenPage={openPage}
          onReviewPage={openWorkbench}
        />
      )}
      {pipeline && <CompletionView result={pipeline} blobPageCount={result.page_count} />}
      {pipeline && (
        <ArtifactDownloads fileName={pipeline.file_name} artifacts={pipeline.artifacts} />
      )}
    </>
  )
}
