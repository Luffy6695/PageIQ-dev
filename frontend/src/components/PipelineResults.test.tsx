import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import type { PageRecord, UploadPipelineResponse } from '../types'

// No network: the (formerly inline) taxonomy fetch is stubbed; the review /
// reset endpoints are spied so we can assert the table no longer calls the
// review one at all (those actions moved to the Review Workbench).
vi.mock('../api', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../api')>()
  return {
    ...actual,
    fetchTaxonomyTypes: vi.fn().mockResolvedValue([]),
    reviewUploadPage: vi.fn(),
    resetUploadPageReview: vi.fn(),
    downloadUrl: vi.fn().mockResolvedValue(undefined),
  }
})

import { resetUploadPageReview, reviewUploadPage } from '../api'
import PipelineResults from './PipelineResults'

// jsdom has no layout engine; spy on window.scrollTo so we can assert the
// preview is scrolled toward the centre when it opens.
const scrollSpy = vi.fn()
window.scrollTo = scrollSpy as unknown as typeof window.scrollTo

function pageRecord(pageNumber: number, overrides: Partial<PageRecord> = {}): PageRecord {
  return {
    source_file_id: 'file-abc',
    source_file_name: 'blob_03.pdf',
    source_page_number: pageNumber,
    document_instance_id: `doc-${pageNumber}`,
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
    ...overrides,
  }
}

function pipeline(records: PageRecord[], uploadId = 'up1'): UploadPipelineResponse {
  return {
    upload_id: uploadId,
    file_name: 'blob_03.pdf',
    pages_processed: records.length,
    document_instances: records.length,
    auto_approved: records.filter((r) => r.review_status === 'auto_approved').length,
    needs_review: records.filter((r) => r.review_status === 'needs_review').length,
    audit_chain_verified: true,
    classifier_version: 'baseline-0.1',
    pages: records,
    artifacts: {},
  }
}

describe('Review Page navigation (needs-review rows)', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    scrollSpy.mockClear()
  })

  it('renames the control to "Review Page" on a needs-review row — no "Page Preview"', async () => {
    render(
      <PipelineResults
        result={pipeline([pageRecord(2)])}
        onUpdated={() => {}}
        onReviewPage={() => {}}
      />,
    )
    // The row's action is the renamed "Review Page" button…
    expect(await screen.findByRole('button', { name: /review page/i })).toBeInTheDocument()
    // …and it is not the old "Page Preview" toggle.
    expect(screen.queryByRole('button', { name: /page preview/i })).toBeNull()
  })

  it('shows "Review Page" on EVERY row (decided rows too), never "Page Preview"', async () => {
    render(
      <PipelineResults
        result={pipeline([
          pageRecord(1, { review_status: 'needs_review' }),
          pageRecord(2, { review_status: 'skipped', reviewer_id: 'admin', routing_reason: null }),
          pageRecord(3, { review_status: 'reviewed', reviewer_id: 'admin' }),
          pageRecord(4, { review_status: 'auto_approved', routing_reason: null }),
        ])}
        onUpdated={() => {}}
        onReviewPage={() => {}}
      />,
    )
    // One "Review Page" per row — decided pages navigate to the workbench too, so
    // they can be opened (read-only, with Reset) rather than shown inline here.
    expect(await screen.findAllByRole('button', { name: /review page/i })).toHaveLength(4)
    expect(screen.queryByRole('button', { name: /page preview/i })).toBeNull()
  })

  it('navigates to the exact page from a decided (skipped) row', async () => {
    const onReviewPage = vi.fn()
    render(
      <PipelineResults
        result={pipeline([
          pageRecord(2, { review_status: 'skipped', reviewer_id: 'admin', routing_reason: null }),
        ])}
        onUpdated={() => {}}
        onReviewPage={onReviewPage}
      />,
    )
    await userEvent.click(await screen.findByRole('button', { name: /review page/i }))
    expect(onReviewPage).toHaveBeenCalledWith(2)
  })

  it('removes the Apply, Skip and Reject buttons from the table', async () => {
    render(
      <PipelineResults
        result={pipeline([pageRecord(1)])}
        onUpdated={() => {}}
        onReviewPage={() => {}}
      />,
    )
    await screen.findByRole('button', { name: /review page/i })
    // The inline review actions are gone — they live in the Review Workbench now.
    expect(screen.queryByRole('button', { name: /^apply$/i })).toBeNull()
    expect(screen.queryByRole('button', { name: /^skip$/i })).toBeNull()
    expect(screen.queryByRole('button', { name: /^reject$/i })).toBeNull()
    // The correction dropdown went with them.
    expect(screen.queryByRole('combobox')).toBeNull()
  })

  it('navigates to the exact clicked page and never calls the review API', async () => {
    const onReviewPage = vi.fn()
    render(
      <PipelineResults
        result={pipeline([pageRecord(3), pageRecord(7)], 'up-xyz')}
        onUpdated={() => {}}
        onReviewPage={onReviewPage}
      />,
    )
    const buttons = await screen.findAllByRole('button', { name: /review page/i })
    // Click the second needs-review row (source page 7).
    await userEvent.click(buttons[1])

    // It hands off to the workbench for that exact page — via the shared
    // navigation callback, not by duplicating a review action here.
    expect(onReviewPage).toHaveBeenCalledTimes(1)
    expect(onReviewPage).toHaveBeenCalledWith(7)
    expect(reviewUploadPage).not.toHaveBeenCalled()
  })

  it('keyboard shortcuts (Enter / Y / S) no longer trigger a review from the table', async () => {
    render(
      <PipelineResults
        result={pipeline([pageRecord(1)])}
        onUpdated={() => {}}
        onReviewPage={() => {}}
      />,
    )
    await screen.findByRole('button', { name: /review page/i })

    await userEvent.keyboard('{Enter}')
    await userEvent.keyboard('y')
    await userEvent.keyboard('s')
    // The table is a read-only overview now; no decision is recorded from it.
    expect(reviewUploadPage).not.toHaveBeenCalled()
  })

  it('renders alternatives as plain text (not correction buttons) on a needs-review row', async () => {
    render(
      <PipelineResults
        result={pipeline([
          pageRecord(1, {
            alternatives: [
              { document_type: 'Alt One', confidence: 0.09 },
              { document_type: 'Alt Two', confidence: 0.08 },
            ],
          }),
        ])}
        onUpdated={() => {}}
        onReviewPage={() => {}}
      />,
    )
    await screen.findByRole('table')
    // The alternatives are reported, but no longer one-click selectable here —
    // correcting to one happens in the workbench.
    expect(screen.getByText(/Alt Two/)).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /Alt Two/ })).toBeNull()
  })
})

describe('Standalone fallback (no onReviewPage wired)', () => {
  it('falls back to the read-only Page Preview when navigation is not provided', async () => {
    render(<PipelineResults result={pipeline([pageRecord(4)])} onUpdated={() => {}} />)
    // Without the workbench navigation callback the needs-review row degrades to
    // the inline source-page preview rather than a dead "Review Page" button.
    const preview = await screen.findByRole('button', { name: /page preview/i })
    expect(screen.queryByRole('button', { name: /review page/i })).toBeNull()

    await userEvent.click(preview)
    expect(screen.getByRole('img', { name: /source page 4/i })).toBeInTheDocument()
  })
})

describe('Standalone inline preview (no onReviewPage) — regression', () => {
  beforeEach(() => {
    scrollSpy.mockClear()
  })

  it('opens the correct source image from the fallback Page Preview toggle', async () => {
    render(
      <PipelineResults
        result={pipeline([pageRecord(3, { review_status: 'auto_approved', routing_reason: null })])}
        onUpdated={() => {}}
      />,
    )
    const preview = await screen.findByRole('button', { name: /page preview/i })

    await userEvent.click(preview)
    const img = screen.getByRole('img', { name: /source page 3/i }) as HTMLImageElement
    expect(img.getAttribute('src')).toBe('/api/ingest/page/up1/3')
    expect(img.getAttribute('loading')).toBe('lazy')
    expect(scrollSpy).toHaveBeenCalledWith(expect.objectContaining({ behavior: 'smooth' }))
  })

  it('toggles the preview closed on a second click', async () => {
    render(
      <PipelineResults
        result={pipeline([pageRecord(1, { review_status: 'reviewed', reviewer_id: 'demo.reviewer' })])}
        onUpdated={() => {}}
      />,
    )
    const button = await screen.findByRole('button', { name: /page preview/i })

    await userEvent.click(button)
    expect(screen.getByRole('img', { name: /source page 1/i })).toBeInTheDocument()
    expect(button).toHaveAttribute('aria-expanded', 'true')

    await userEvent.click(button)
    expect(screen.queryByRole('img')).toBeNull()
    expect(button).toHaveAttribute('aria-expanded', 'false')
  })

  it('shows an inline error (not a crash) when the page image fails to load', async () => {
    render(
      <PipelineResults
        result={pipeline([pageRecord(5, { review_status: 'reviewed', reviewer_id: 'demo.reviewer' })])}
        onUpdated={() => {}}
      />,
    )
    await userEvent.click(await screen.findByRole('button', { name: /page preview/i }))
    const img = screen.getByRole('img', { name: /source page 5/i })

    img.dispatchEvent(new Event('error'))

    expect(await screen.findByText(/could not load the image for page 5/i)).toBeInTheDocument()
    expect(screen.queryByRole('img', { name: /source page 5/i })).toBeNull()
    expect(screen.getByRole('table')).toBeInTheDocument()
  })
})

describe('Reset moved out of the table (now on the Workbench)', () => {
  beforeEach(() => vi.clearAllMocks())

  it('shows no Reset changes button on any row — decided or not', async () => {
    render(
      <PipelineResults
        result={pipeline([
          pageRecord(1, { review_status: 'reviewed', reviewer_id: 'demo.reviewer' }),
          pageRecord(2, { review_status: 'rejected', reviewer_id: 'demo.reviewer', routing_reason: null }),
          pageRecord(3, { review_status: 'skipped', reviewer_id: 'demo.reviewer', routing_reason: null }),
          pageRecord(4, { review_status: 'needs_review' }),
          pageRecord(5, { review_status: 'auto_approved', routing_reason: null }),
        ])}
        onReviewPage={() => {}}
      />,
    )
    await screen.findByRole('table')
    // Reset now lives only on the Review Workbench (reached via "Review Page").
    expect(screen.queryByRole('button', { name: /reset changes/i })).toBeNull()
    // The reset endpoint is never invoked from the table.
    expect(resetUploadPageReview).not.toHaveBeenCalled()
  })
})

describe('Status badges (regression)', () => {
  it('renders a Rejected badge and offers no review actions on a rejected row', async () => {
    render(
      <PipelineResults
        result={pipeline([
          pageRecord(1, { review_status: 'rejected', reviewer_id: 'demo.reviewer', routing_reason: null }),
        ])}
        onUpdated={() => {}}
        onReviewPage={() => {}}
      />,
    )
    const table = await screen.findByRole('table')
    expect(within(table).getByText(/rejected/i)).toBeInTheDocument()
    // No inline reject action in the table…
    expect(screen.queryByRole('button', { name: /^reject$/i })).toBeNull()
    // …but the row still hands off to the workbench (read-only there, with Reset).
    expect(screen.getByRole('button', { name: /review page/i })).toBeInTheDocument()
  })
})
