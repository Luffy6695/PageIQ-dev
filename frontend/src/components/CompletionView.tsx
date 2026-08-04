import { useMemo } from 'react'

import type { PageRecord, UploadPipelineResponse } from '../types'

interface Props {
  /** The pipeline run — the "after" (named documents by type). */
  result: UploadPipelineResponse
  /** Raw pages of the uploaded blob(s) — the "before". */
  blobPageCount: number
}

/** One document type's rollup across the run (documents = distinct instances). */
export interface TypeSummary {
  document_type: string
  document_family: string
  documents: number
  pages: number
}

/** Group the run's pages into a by-type rollup (N-5), sorted by document count desc. */
export function summarizeByType(pages: ReadonlyArray<PageRecord>): TypeSummary[] {
  const byType = new Map<string, TypeSummary & { instances: Set<string> }>()
  for (const p of pages) {
    const entry =
      byType.get(p.document_type) ??
      {
        document_type: p.document_type,
        document_family: p.document_family,
        documents: 0,
        pages: 0,
        instances: new Set<string>(),
      }
    entry.pages += 1
    entry.instances.add(p.document_instance_id)
    entry.documents = entry.instances.size
    byType.set(p.document_type, entry)
  }
  return [...byType.values()]
    .map(({ instances, ...rest }) => rest)
    .sort((a, b) => b.documents - a.documents || a.document_type.localeCompare(b.document_type))
}

/**
 * Dashboard (formerly the completion view): the closing screen of the demo. States
 * the transformation in one glance — blobs and raw pages IN vs named documents by
 * type OUT, with counts — and rolls the run up by document type.
 *
 * Per-document drill-down lives in the swappable results panel's Document view
 * (`DocumentResults`); the "Deliver to ingestion" hand-off has been removed. This
 * section is now purely the transformation summary.
 *
 * The "after" is derived entirely from the run (`result.pages`); no extra fetch is
 * needed.
 */
export default function CompletionView({ result, blobPageCount }: Props) {
  const byType = useMemo(() => summarizeByType(result.pages), [result.pages])

  const dropped = useMemo(
    () =>
      result.pages.filter(
        (p) => p.exception_reason === 'blank' || p.exception_reason === 'separator',
      ).length,
    [result.pages],
  )

  return (
    <section id="completion" className="completion panel" aria-label="Dashboard">
      <div className="panel-title">
        <h2>Dashboard</h2>
        <span className="doc-context" title="The document this run transformed">
          <i className="bi bi-check2-circle" aria-hidden="true" /> {result.file_name}
        </span>
      </div>
      <p className="subtitle">
        Every blob is retired; in its place, named documents by type — filed and listed.
      </p>

      {/* Before → after, in one glance. */}
      <div className="beforeafter">
        <div className="ba-side ba-before">
          <span className="ba-label">Before</span>
          <span className="ba-big">{blobPageCount}</span>
          <span className="ba-unit">unlabeled pages in 1 blob</span>
        </div>
        <i className="bi bi-arrow-right ba-arrow" aria-hidden="true" />
        <div className="ba-side ba-after">
          <span className="ba-label">After</span>
          <span className="ba-big">{result.document_instances}</span>
          <span className="ba-unit">named documents</span>
        </div>
      </div>

      <div className="summary-chips">
        <span className="chip chip-ok">{result.auto_approved} auto-filed</span>
        <span className="chip chip-review">{result.needs_review} held for review</span>
        {dropped > 0 && <span className="chip">{dropped} separators</span>}
        <span className="chip">{result.pages_processed} pages classified</span>
      </div>

      {/* Named documents, by type. */}
      <h3 className="completion-subhead">Documents by type</h3>
      <div className="results-table-wrap">
        <table className="results-table completion-table">
          <thead>
            <tr>
              <th>Document type</th>
              <th>Family</th>
              <th className="num">Documents</th>
              <th className="num">Pages</th>
            </tr>
          </thead>
          <tbody>
            {byType.map((t) => (
              <tr key={t.document_type}>
                <td>{t.document_type}</td>
                <td className="muted">{t.document_family}</td>
                <td className="num">{t.documents}</td>
                <td className="num">{t.pages}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  )
}
