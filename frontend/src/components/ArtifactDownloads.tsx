import { useState } from 'react'

import { downloadUrl } from '../api'

interface Props {
  /**
   * The document the run's outputs belong to — displayed in the box header so
   * the files can't be mistaken for another upload's.
   */
  fileName: string
  /** Artifact name -> download URL, as returned by the pipeline run. */
  artifacts: Record<string, string>
}

interface FormatOption {
  /** Artifact key in the API response (e.g. "records_csv"). */
  artifact: string
  /** Short extension-style button label (e.g. ".csv"). */
  label: string
  /** Filename the download is saved under. */
  filename: string
}

interface ArtifactGroup {
  key: string
  /** Bootstrap-icon class for the tile's single icon. */
  icon: string
  title: string
  /** Short, friendly click-to-download prompt. */
  desc: string
  formats: FormatOption[]
}

/**
 * One tile per kind of output; a tile offers every format the run wrote
 * (e.g. Page records -> .csv and .jsonl) as small buttons under one icon.
 * Descriptions are short click-to-download prompts, not technical blurbs.
 */
const GROUPS: ArtifactGroup[] = [
  {
    key: 'records',
    icon: 'bi-file-earmark-spreadsheet',
    title: 'Page records',
    desc: 'Click to download every page, classified.',
    formats: [
      { artifact: 'records_csv', label: '.csv', filename: 'page_records.csv' },
      { artifact: 'records_jsonl', label: '.jsonl', filename: 'page_records.jsonl' },
    ],
  },
  {
    key: 'rollup',
    icon: 'bi-files',
    title: 'Document rollup',
    desc: 'Click to download the per-document summary.',
    formats: [
      { artifact: 'rollup_csv', label: '.csv', filename: 'rollup.csv' },
      { artifact: 'rollup_jsonl', label: '.jsonl', filename: 'rollup.jsonl' },
    ],
  },
  {
    key: 'review',
    icon: 'bi-person-check',
    title: 'Review queue',
    desc: 'Click to download pages needing review.',
    formats: [{ artifact: 'review_queue', label: '.jsonl', filename: 'review_queue.jsonl' }],
  },
  {
    key: 'corrections',
    icon: 'bi-pencil-square',
    title: 'Corrections',
    desc: 'Click to download reviewer decisions.',
    formats: [{ artifact: 'corrections', label: '.csv', filename: 'corrections.csv' }],
  },
  {
    key: 'errors',
    icon: 'bi-exclamation-triangle',
    title: 'Ingest errors',
    desc: 'Click to download anything unreadable.',
    formats: [{ artifact: 'ingest_errors', label: '.json', filename: 'ingest_errors.json' }],
  },
  {
    key: 'audit',
    icon: 'bi-shield-check',
    title: 'Audit trail',
    desc: 'Click to download the full activity log.',
    formats: [
      { artifact: 'audit_csv', label: '.csv', filename: 'audit.csv' },
      { artifact: 'audit_db', label: '.db', filename: 'audit.db' },
    ],
  },
]

/**
 * Downloads for every artifact a pipeline run wrote, in its own box: one tile
 * per output kind with a single icon, a short line, and a button per available
 * format. The header names the source document so the outputs are unmistakably
 * tied to it.
 */
export default function ArtifactDownloads({ fileName, artifacts }: Props) {
  const [error, setError] = useState<string | null>(null)

  // Only tiles (and formats) the run actually wrote.
  const groups = GROUPS.map((g) => ({
    ...g,
    formats: g.formats.filter((f) => f.artifact in artifacts),
  })).filter((g) => g.formats.length > 0)
  if (groups.length === 0) return null

  async function download(url: string, filename: string) {
    setError(null)
    try {
      await downloadUrl(url, filename)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Download failed')
    }
  }

  return (
    <section id="outputs" className="artifacts panel" aria-label="Pipeline run outputs">
      <div className="panel-title">
        <h2>Run outputs</h2>
        <span className="doc-context" title="The document these outputs were generated from">
          <i className="bi bi-file-earmark-pdf" aria-hidden="true" /> {fileName}
        </span>
      </div>
      <p className="subtitle">Everything this run produced, ready for the migration tooling.</p>

      {error && <p className="notice">{error}</p>}

      <ul className="artifact-grid">
        {groups.map((group) => (
          <li key={group.key} className="artifact-tile">
            <span className="artifact-icon" aria-hidden="true">
              <i className={`bi ${group.icon}`} />
            </span>
            <span className="artifact-name">{group.title}</span>
            <p className="artifact-desc">{group.desc}</p>
            <div className="artifact-formats">
              {group.formats.map((f) => (
                <button
                  key={f.artifact}
                  type="button"
                  className="btn btn-small"
                  aria-label={`Download ${group.title} ${f.label}`}
                  title={`Click to download ${f.filename}`}
                  onClick={() => download(artifacts[f.artifact], f.filename)}
                >
                  <i className="bi bi-download" aria-hidden="true" /> {f.label}
                </button>
              ))}
            </div>
          </li>
        ))}
      </ul>
    </section>
  )
}
