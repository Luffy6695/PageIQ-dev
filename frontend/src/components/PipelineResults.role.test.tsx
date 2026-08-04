import { render, screen } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'

vi.mock('../api', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../api')>()
  return {
    ...actual,
    fetchTaxonomyTypes: vi.fn().mockResolvedValue([]),
    reviewUploadPage: vi.fn(),
    resetUploadPageReview: vi.fn(),
  }
})

import { AuthProvider } from '../auth'
import type { AuthUser, PageRecord, UploadPipelineResponse } from '../types'
import PipelineResults from './PipelineResults'

function pageRecord(): PageRecord {
  return {
    source_file_id: 'file-abc',
    source_file_name: 'blob.pdf',
    source_page_number: 1,
    document_instance_id: 'doc-1',
    page_of_document: '1/1',
    document_family: 'Member Identity & Profile',
    document_type: 'ID Proof',
    classification_confidence: 0.2,
    review_status: 'needs_review',
    classified_at: '2026-01-01T00:00:00Z',
    classifier_version: 'baseline-0.1',
    alternatives: [],
    form_code: null,
    form_revision: null,
    document_date: null,
    signature_present: 'no',
    notary_present: 'no',
    ocr_quality_score: null,
    exception_reason: null,
    routing_reason: 'low_confidence',
    reviewer_id: null,
    review_timestamp: null,
  }
}

function pipeline(): UploadPipelineResponse {
  return {
    upload_id: 'up1',
    file_name: 'blob.pdf',
    pages_processed: 1,
    document_instances: 1,
    auto_approved: 0,
    needs_review: 1,
    audit_chain_verified: true,
    classifier_version: 'baseline-0.1',
    pages: [pageRecord()],
    artifacts: {},
  }
}

function renderAs(role: AuthUser['role']) {
  const user: AuthUser = { username: `${role}-user`, role, must_change_password: false }
  return render(
    <AuthProvider value={{ user, signOut: () => {} }}>
      <PipelineResults result={pipeline()} onUpdated={() => {}} onReviewPage={() => {}} />
    </AuthProvider>,
  )
}

describe('PipelineResults role-aware controls (Epic M / T3)', () => {
  it('shows the Review Page navigation and reviewer id for a Reviewer', async () => {
    renderAs('reviewer')
    // The confirm / correct / skip / reject actions moved to the Review Workbench;
    // a needs-review row now hands off with a single "Review Page" button.
    expect(await screen.findByRole('button', { name: /review page/i })).toBeEnabled()
    expect(screen.getByText(/reviewer-user/i)).toBeInTheDocument()
    // No inline review actions remain in the table.
    expect(screen.queryByRole('button', { name: /^apply$/i })).toBeNull()
    expect(screen.queryByRole('button', { name: /^reject$/i })).toBeNull()
    expect(screen.queryByRole('button', { name: /^skip$/i })).toBeNull()
  })

  it('offers the Review Page navigation to a read-only Auditor too', async () => {
    // Navigation is not a review action — the workbench itself gates who can
    // record a decision — so even a view-only role may open the workbench.
    renderAs('auditor')
    expect(await screen.findByRole('button', { name: /review page/i })).toBeEnabled()
    // And the inline review controls are gone regardless of role.
    expect(screen.queryByRole('button', { name: /^apply$/i })).toBeNull()
    expect(screen.queryByRole('button', { name: /^reject$/i })).toBeNull()
  })
})
