import { render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it, vi } from 'vitest'

// Stub the byte download; keep documentPdfUrl (a pure URL builder) real.
vi.mock('../api', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../api')>()
  return { ...actual, downloadUrl: vi.fn().mockResolvedValue(undefined) }
})

import { downloadUrl } from '../api'
import type { PageRecord, UploadPipelineResponse } from '../types'
import DocumentResults from './DocumentResults'

function mkPage(over: Partial<PageRecord>): PageRecord {
  return {
    source_file_id: 'f1',
    source_file_name: 'blob.pdf',
    source_page_number: 1,
    document_instance_id: 'i1',
    page_of_document: '1/1',
    document_family: 'Tax',
    document_type: 'W-4P',
    classification_confidence: 0.9,
    review_status: 'auto_approved',
    classified_at: '2024-01-01T00:00:00+00:00',
    classifier_version: 'test',
    alternatives: [],
    form_code: null,
    form_revision: null,
    document_date: null,
    signature_present: 'unknown',
    notary_present: 'unknown',
    ocr_quality_score: null,
    exception_reason: null,
    routing_reason: null,
    reviewer_id: null,
    review_timestamp: null,
    ...over,
  }
}

const RESULT: UploadPipelineResponse = {
  upload_id: 'u1',
  file_name: 'blob.pdf',
  pages_processed: 4,
  document_instances: 3,
  auto_approved: 2,
  needs_review: 1,
  audit_chain_verified: true,
  classifier_version: 'test',
  artifacts: {},
  pages: [
    mkPage({ document_instance_id: 'i1', source_page_number: 1, document_type: 'W-4P' }),
    mkPage({ document_instance_id: 'i1', source_page_number: 2, document_type: 'W-4P' }),
    mkPage({ document_instance_id: 'i2', source_page_number: 3, document_type: 'EFT', document_family: 'Payments' }),
    mkPage({
      document_instance_id: 'i3',
      source_page_number: 4,
      document_type: 'QDRO',
      document_family: 'Legal',
      review_status: 'needs_review',
    }),
  ],
}

beforeEach(() => vi.clearAllMocks())

describe('DocumentResults', () => {
  it('lists one row per document with serial number, page count, and aggregate status', () => {
    render(<DocumentResults result={RESULT} />)
    // Three document instances -> three toggle rows.
    expect(screen.getByRole('button', { name: /Doc 1/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Doc 3/i })).toBeInTheDocument()
    // Docs 1 and 2 are fully auto-approved -> two Auto-approved aggregates.
    expect(screen.getAllByText('Auto-approved')).toHaveLength(2)
    // Doc 3 holds a needs_review page -> aggregate reads "1 to review".
    expect(screen.getByText('1 to review')).toBeInTheDocument()
  })

  it('drops down a lightweight per-page list without the full page-wise columns', async () => {
    render(<DocumentResults result={RESULT} />)
    await userEvent.click(screen.getByRole('button', { name: /Doc 1/i }))
    // Both of Doc 1's pages appear as review-bench links.
    expect(screen.getByRole('button', { name: /^Page 1$/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /^Page 2$/i })).toBeInTheDocument()
    // It stays lightweight: no confidence / correction controls leak in from Page view.
    expect(screen.queryByText(/Correct to/i)).not.toBeInTheDocument()
  })

  it('takes a page to the review bench via onOpenPage', async () => {
    const onOpenPage = vi.fn()
    render(<DocumentResults result={RESULT} onOpenPage={onOpenPage} />)
    await userEvent.click(screen.getByRole('button', { name: /Doc 2/i }))
    await userEvent.click(screen.getByRole('button', { name: /^Page 3$/i }))
    expect(onOpenPage).toHaveBeenCalledWith(3)
  })

  it('downloads a document PDF without toggling the row open', async () => {
    render(<DocumentResults result={RESULT} />)
    const row = screen.getByRole('button', { name: /Doc 3/i }).closest('tr')!
    const download = within(row).getByRole('button', { name: /Download/i })
    await userEvent.click(download)
    await waitFor(() =>
      expect(downloadUrl).toHaveBeenCalledWith(
        expect.stringContaining('/ingest/document/u1/i3'),
        'QDRO.pdf',
      ),
    )
    // The row did NOT expand (download click was isolated from the row toggle).
    expect(
      screen.queryByRole('button', { name: /^Page 4$/i }),
    ).not.toBeInTheDocument()
  })
})
