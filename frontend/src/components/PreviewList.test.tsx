import { render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import type { UploadResponse } from '../api'
import type { PageRecord, UploadPipelineResponse } from '../types'

// Mock the api module so no real network happens: pipeline + taxonomy are canned.
vi.mock('../api', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../api')>()
  return {
    ...actual,
    runPipelineOnUpload: vi.fn(),
    reviewUploadPage: vi.fn(),
    // Skipped pages are reopened via this call, but only when the reviewer clicks
    // "Review skipped pages" — never automatically — so a plain mock is enough.
    resetUploadPageReview: vi.fn(),
    fetchTaxonomyTypes: vi.fn().mockResolvedValue([]),
    confirmUpload: vi.fn(),
    downloadUrl: vi.fn().mockResolvedValue(undefined),
  }
})

import { runPipelineOnUpload } from '../api'
import PreviewList from './PreviewList'

const scrollSpy = vi.fn()
Element.prototype.scrollIntoView = scrollSpy

/** An upload with three image-preview pages. */
function makeUpload(): UploadResponse {
  return {
    upload_id: 'up1',
    file_name: 'blob_03.pdf',
    page_count: 3,
    preview_kind: 'image',
    pages: [
      { page_number: 1, preview_url: '/api/ingest/preview/up1/1', text_excerpt: 'one' },
      { page_number: 2, preview_url: '/api/ingest/preview/up1/2', text_excerpt: 'two' },
      { page_number: 3, preview_url: '/api/ingest/preview/up1/3', text_excerpt: 'three' },
    ],
  }
}

function pageRecord(pageNumber: number, overrides: Partial<PageRecord> = {}): PageRecord {
  return {
    source_file_id: 'up1',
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

/** Pipeline result whose page records reference the given source page numbers. */
function makePipeline(records: PageRecord[]): UploadPipelineResponse {
  return {
    upload_id: 'up1',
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

/** Render PreviewList and click "Run pipeline" so PipelineResults mounts. */
async function renderWithPipeline(pipeline: UploadPipelineResponse) {
  vi.mocked(runPipelineOnUpload).mockResolvedValue(pipeline)
  render(<PreviewList result={makeUpload()} />)
  await userEvent.click(screen.getByRole('button', { name: /run docsort pipeline/i }))
  await screen.findByText('Pipeline results')
  // PreviewList scrolls the freshly-mounted upload into view once on mount; the
  // navigation assertions below only care about scrolls caused by clicking a
  // review row, so drop that one-time mount scroll from the shared spy.
  scrollSpy.mockClear()
}

describe('Needs Review navigation', () => {
  beforeEach(() => {
    scrollSpy.mockClear()
  })

  it('opens the correct page and scrolls to it when a review row is clicked', async () => {
    await renderWithPipeline(makePipeline([pageRecord(1), pageRecord(2)]))

    // The review row for source page 2 exposes a clickable page number.
    await userEvent.click(screen.getByRole('button', { name: /open page 2 for review/i }))

    expect(scrollSpy).toHaveBeenCalledTimes(1)

    // The matching page card (page 2) is highlighted.
    const card = document.querySelector('.page-card-active')
    expect(card).not.toBeNull()
    expect(within(card as HTMLElement).getByText('Page 2')).toBeInTheDocument()
  })

  it('navigates to the exact reviewed page, not another page', async () => {
    await renderWithPipeline(makePipeline([pageRecord(1), pageRecord(3)]))

    await userEvent.click(screen.getByRole('button', { name: /open page 3 for review/i }))

    const card = document.querySelector('.page-card-active') as HTMLElement
    expect(within(card).getByText('Page 3')).toBeInTheDocument()
    expect(within(card).queryByText('Page 1')).toBeNull()
  })

  it('shows the standard error notice when the reviewed page is missing from the preview set', async () => {
    // Pipeline reports a review for page 9, but the upload only has pages 1-3.
    await renderWithPipeline(makePipeline([pageRecord(9)]))

    await userEvent.click(screen.getByRole('button', { name: /open page 9 for review/i }))

    expect(screen.getByText(/page 9 could not be found/i)).toBeInTheDocument()
    // No card highlighted, and no scroll performed.
    expect(document.querySelector('.page-card-active')).toBeNull()
    expect(scrollSpy).not.toHaveBeenCalled()
  })

  it('does not make auto-approved rows clickable (only Needs review navigates)', async () => {
    await renderWithPipeline(
      makePipeline([pageRecord(1, { review_status: 'auto_approved', routing_reason: null })]),
    )

    // No "open page" affordance for a non-review row.
    expect(screen.queryByRole('button', { name: /open page 1 for review/i })).toBeNull()
    // Regression: the page number is still shown as plain text.
    const table = document.querySelector('#results table') as HTMLElement
    expect(within(table).getByText('1')).toBeInTheDocument()
  })

  it('preserves the existing results table (regression)', async () => {
    await renderWithPipeline(makePipeline([pageRecord(1), pageRecord(2)]))

    // Summary chips and the per-row review hand-off still render. The inline
    // Apply/Skip/Reject controls moved to the Review Workbench; each needs-review
    // row now shows a single "Review Page" button.
    expect(screen.getByText(/3\s*pages/)).toBeInTheDocument()
    expect(screen.getAllByRole('button', { name: /review page/i }).length).toBeGreaterThan(0)
  })
})

describe('Review Page → workbench navigation', () => {
  beforeEach(() => {
    scrollSpy.mockClear()
  })

  it('opens the EXACT clicked page in the workbench and scrolls to it', async () => {
    await renderWithPipeline(makePipeline([pageRecord(1), pageRecord(2)]))

    // Click the second row (source page 2). The queue front is page 1, so this
    // proves the focused page (2) wins over the queue order.
    const reviewButtons = screen.getAllByRole('button', { name: /review page/i })
    await userEvent.click(reviewButtons[1])

    // The workbench now shows source page 2 (focused), not the queue front (1).
    const workbench = await screen.findByRole('heading', { name: /review workbench/i })
    expect(workbench).toBeInTheDocument()
    const wbSection = document.getElementById('workbench') as HTMLElement
    expect(within(wbSection).getByRole('img', { name: /source page 2/i })).toBeInTheDocument()

    // Scroll landed on the workbench section (scroll runs in rAF), and no preview
    // card was highlighted (that's the separate page-number affordance).
    await waitFor(() => expect(scrollSpy.mock.instances).toContain(wbSection))
    expect(document.querySelector('.page-card-active')).toBeNull()
  })

  it('moves focus to the workbench page heading so the reviewer lands on the page under review', async () => {
    await renderWithPipeline(makePipeline([pageRecord(1), pageRecord(2)]))

    await userEvent.click(screen.getAllByRole('button', { name: /review page/i })[0])

    const heading = document
      .getElementById('workbench')!
      .querySelector('.workbench-page-title') as HTMLElement
    expect(heading).not.toBeNull()
    await waitFor(() => expect(document.activeElement).toBe(heading))
  })

  it('opens a decided (skipped) page read-only in the workbench, with a Reset and no Apply/Skip/Reject', async () => {
    // Regression for the reported bug: clicking Review Page on an already-decided
    // row must take the reviewer to THAT page in the workbench (read-only) rather
    // than expanding an inline preview. The workbench stays mounted for a decided
    // page because it was navigated to (focus), even with the queue clear.
    await renderWithPipeline(
      makePipeline([
        pageRecord(1, { review_status: 'reviewed', reviewer_id: 'admin' }),
        pageRecord(2, { review_status: 'skipped', reviewer_id: 'admin' }),
      ]),
    )

    // Row 2 is the skipped page; click its Review Page.
    const buttons = screen.getAllByRole('button', { name: /review page/i })
    await userEvent.click(buttons[1])

    const wbSection = document.getElementById('workbench') as HTMLElement
    expect(within(wbSection).getByRole('img', { name: /source page 2/i })).toBeInTheDocument()
    // Read-only decided view: Reset only, no decision controls, no inline preview.
    expect(within(wbSection).getByRole('button', { name: /reset changes/i })).toBeInTheDocument()
    expect(within(wbSection).queryByRole('button', { name: /^apply$/i })).toBeNull()
    expect(document.querySelector('.page-preview-row')).toBeNull()
  })

  it('opens the workbench without a spurious error when the run had no pages to review', async () => {
    // Regression: on an all-decided run the workbench isn't mounted until a page is
    // focused. Clicking Review Page must mount it and scroll to it — NOT flash the
    // "workbench is not available" error by racing the mount.
    await renderWithPipeline(
      makePipeline([
        pageRecord(1, { review_status: 'auto_approved', routing_reason: null }),
        pageRecord(2, { review_status: 'auto_approved', routing_reason: null }),
      ]),
    )
    // Nothing pending or skipped, so the workbench starts unmounted.
    expect(screen.queryByRole('heading', { name: /review workbench/i })).toBeNull()

    await userEvent.click(screen.getAllByRole('button', { name: /review page/i })[1])

    // The workbench mounts and shows the focused page — with no error notice.
    expect(await screen.findByRole('heading', { name: /review workbench/i })).toBeInTheDocument()
    expect(
      within(document.getElementById('workbench') as HTMLElement).getByRole('img', {
        name: /source page 2/i,
      }),
    ).toBeInTheDocument()
    expect(screen.queryByText(/workbench is not available/i)).toBeNull()
  })

  it('shows the standard error notice when the reviewed page is missing from the preview set', async () => {
    // The run flags page 9 for review, but the upload only has pages 1-3, so the
    // page can't be located — navigation must surface the standard notice and not
    // scroll anywhere, mirroring the page-number affordance's guard.
    await renderWithPipeline(makePipeline([pageRecord(9)]))

    await userEvent.click(screen.getByRole('button', { name: /review page/i }))

    expect(screen.getByText(/page 9 could not be found/i)).toBeInTheDocument()
    expect(scrollSpy).not.toHaveBeenCalled()
  })

  it('pages through the document with Prev/Next after opening a row (end-to-end)', async () => {
    await renderWithPipeline(makePipeline([pageRecord(1), pageRecord(2), pageRecord(3)]))

    // Open the workbench on page 1 via its row.
    await userEvent.click(screen.getAllByRole('button', { name: /review page/i })[0])
    const wb = document.getElementById('workbench') as HTMLElement
    expect(within(wb).getByRole('img', { name: /source page 1/i })).toBeInTheDocument()

    // Next → page 2 → page 3, driven through PreviewList's real focus state.
    await userEvent.click(within(wb).getByRole('button', { name: /next page/i }))
    expect(within(wb).getByRole('img', { name: /source page 2/i })).toBeInTheDocument()
    await userEvent.click(within(wb).getByRole('button', { name: /next page/i }))
    expect(within(wb).getByRole('img', { name: /source page 3/i })).toBeInTheDocument()

    // Last page: Next disabled; Prev walks back.
    expect(within(wb).getByRole('button', { name: /next page/i })).toBeDisabled()
    await userEvent.click(within(wb).getByRole('button', { name: /previous page/i }))
    expect(within(wb).getByRole('img', { name: /source page 2/i })).toBeInTheDocument()
  })
})

describe('Review workbench visibility with skipped pages', () => {
  it('keeps the workbench (and its Review-skipped prompt) mounted once the queue is empty but pages were skipped', async () => {
    // needs_review === 0, but one page is skipped -> the workbench must stay
    // mounted so its end-of-pass "Review skipped pages" prompt can show
    // (regression: it used to unmount the moment needs_review hit 0, hiding the
    // prompt entirely).
    await renderWithPipeline(
      makePipeline([
        pageRecord(1, { review_status: 'reviewed', reviewer_id: 'demo.reviewer' }),
        pageRecord(2, { review_status: 'skipped', reviewer_id: 'demo.reviewer' }),
      ]),
    )

    // The workbench heading and the manual loop-back prompt/button are present.
    expect(screen.getByRole('heading', { name: /review workbench/i })).toBeInTheDocument()
    expect(screen.getByText(/1 skipped page to revisit/i)).toBeInTheDocument()
    expect(
      screen.getByRole('button', { name: /review skipped page/i }),
    ).toBeInTheDocument()
  })

  it('does not mount the workbench when everything is resolved and nothing was skipped', async () => {
    await renderWithPipeline(
      makePipeline([
        pageRecord(1, { review_status: 'reviewed', reviewer_id: 'demo.reviewer' }),
        pageRecord(2, { review_status: 'auto_approved', routing_reason: null }),
      ]),
    )
    // No pending, no skipped -> the workbench (and its heading) is absent.
    expect(screen.queryByRole('heading', { name: /review workbench/i })).toBeNull()
  })
})

describe('Text-source tag on preview cards', () => {
  /** An upload whose page 1 has an embedded text layer and page 2 is a scan. */
  function makeMixedUpload(): UploadResponse {
    return {
      upload_id: 'up1',
      file_name: 'blob_03.pdf',
      page_count: 2,
      preview_kind: 'image',
      pages: [
        {
          page_number: 1,
          preview_url: '/api/ingest/preview/up1/1',
          text_excerpt: 'native text',
          text_source: 'native',
        },
        {
          page_number: 2,
          preview_url: '/api/ingest/preview/up1/2',
          text_excerpt: '',
          text_source: 'image',
        },
      ],
    }
  }

  it('labels native vs scan pages before the pipeline runs', () => {
    render(<PreviewList result={makeMixedUpload()} />)
    expect(screen.getByText('Embedded text layer')).toBeInTheDocument()
    expect(screen.getByText('Scan — OCR at pipeline run')).toBeInTheDocument()
  })

  it('upgrades tags to the pipeline result (OCR score vs native)', async () => {
    const pipeline = makePipeline([
      pageRecord(1, { ocr_quality_score: null }),
      pageRecord(2, { ocr_quality_score: 0.62 }),
    ])
    vi.mocked(runPipelineOnUpload).mockResolvedValue(pipeline)
    render(<PreviewList result={makeMixedUpload()} />)
    await userEvent.click(screen.getByRole('button', { name: /run docsort pipeline/i }))
    await screen.findByText('Pipeline results')

    expect(screen.getByText('Native text layer')).toBeInTheDocument()
    expect(screen.getByText('OCR extracted · 62%')).toBeInTheDocument()
  })
})
