import { render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'

import type { PageRecord, UploadPipelineResponse } from '../types'
import CompletionView, { summarizeByType } from './CompletionView'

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

describe('summarizeByType', () => {
  it('counts documents (instances) and pages per type', () => {
    const rows = summarizeByType(RESULT.pages)
    const wfp = rows.find((r) => r.document_type === 'W-4P')!
    expect(wfp.documents).toBe(1) // two pages, one instance
    expect(wfp.pages).toBe(2)
    const eft = rows.find((r) => r.document_type === 'EFT')!
    expect(eft.documents).toBe(1)
    expect(eft.pages).toBe(1)
    // Sum of per-type documents equals the run's document instance count (AC1/AC2).
    expect(rows.reduce((n, r) => n + r.documents, 0)).toBe(RESULT.document_instances)
  })
})

describe('CompletionView', () => {
  it('shows the before/after transformation with counts', () => {
    render(<CompletionView result={RESULT} blobPageCount={4} />)
    expect(screen.getByRole('region', { name: /dashboard/i })).toBeInTheDocument()
    // Before (raw pages) and after (named documents).
    expect(screen.getByText(/unlabeled pages in 1 blob/i)).toBeInTheDocument()
    expect(screen.getByText('named documents')).toBeInTheDocument()
    expect(screen.getByText(/2 auto-filed/i)).toBeInTheDocument()
    expect(screen.getByText(/1 held for review/i)).toBeInTheDocument()
    // By-type table lists each classified type.
    expect(screen.getAllByText('W-4P').length).toBeGreaterThan(0)
    expect(screen.getAllByText('EFT').length).toBeGreaterThan(0)
    expect(screen.getAllByText('QDRO').length).toBeGreaterThan(0)
  })

  it('no longer renders the per-document drill-down (moved to the Document view)', () => {
    render(<CompletionView result={RESULT} blobPageCount={4} />)
    // The drill-down's "Records" / "Audit trail" headings are gone from here.
    expect(screen.queryByRole('heading', { name: /^Records$/i })).not.toBeInTheDocument()
    expect(screen.queryByRole('heading', { name: /^Audit trail$/i })).not.toBeInTheDocument()
  })
})
