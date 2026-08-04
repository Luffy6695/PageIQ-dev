import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi } from 'vitest'

// No network: downloads are stubbed.
vi.mock('../api', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../api')>()
  return { ...actual, downloadUrl: vi.fn().mockResolvedValue(undefined) }
})

import { downloadUrl } from '../api'
import ArtifactDownloads from './ArtifactDownloads'

const ARTIFACTS = {
  records_csv: '/api/ingest/output/up1/records_csv',
  records_jsonl: '/api/ingest/output/up1/records_jsonl',
  audit_db: '/api/ingest/output/up1/audit_db',
}

describe('ArtifactDownloads', () => {
  it('renders nothing when the run produced no artifacts', () => {
    const { container } = render(<ArtifactDownloads fileName="blob_03.pdf" artifacts={{}} />)
    expect(container).toBeEmptyDOMElement()
  })

  it('names the source document so outputs cannot be mistaken for another file', () => {
    render(<ArtifactDownloads fileName="blob_03.pdf" artifacts={ARTIFACTS} />)
    expect(screen.getByRole('region', { name: /pipeline run outputs/i })).toBeInTheDocument()
    expect(screen.getAllByText(/blob_03\.pdf/).length).toBeGreaterThan(0)
  })

  it('shows a short click-to-download prompt per tile', () => {
    render(<ArtifactDownloads fileName="blob_03.pdf" artifacts={ARTIFACTS} />)
    expect(screen.getByText(/click to download every page/i)).toBeInTheDocument()
  })

  it('groups formats of the same output under one tile with a format button each', () => {
    render(<ArtifactDownloads fileName="blob_03.pdf" artifacts={ARTIFACTS} />)
    // Page records tile carries both of its written formats.
    expect(screen.getByText('Page records')).toBeInTheDocument()
    expect(
      screen.getByRole('button', { name: /download page records \.csv/i }),
    ).toBeInTheDocument()
    expect(
      screen.getByRole('button', { name: /download page records \.jsonl/i }),
    ).toBeInTheDocument()
    // Audit tile only offers the format that exists (.db — no audit_csv given).
    expect(screen.getByRole('button', { name: /download audit trail \.db/i })).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /download audit trail \.csv/i })).toBeNull()
    // Kinds the run did not write get no tile at all.
    expect(screen.queryByText('Review queue')).toBeNull()
  })

  it('downloads the clicked format under its canonical filename', async () => {
    render(<ArtifactDownloads fileName="blob_03.pdf" artifacts={ARTIFACTS} />)
    await userEvent.click(screen.getByRole('button', { name: /download page records \.csv/i }))
    expect(downloadUrl).toHaveBeenCalledWith(
      '/api/ingest/output/up1/records_csv',
      'page_records.csv',
    )
  })
})
