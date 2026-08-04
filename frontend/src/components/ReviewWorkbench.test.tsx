import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { useState } from 'react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import type { PageRecord, UploadPipelineResponse } from '../types'

vi.mock('../api', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../api')>()
  return {
    ...actual,
    fetchTaxonomyTypes: vi.fn().mockResolvedValue([
      { name: 'ID Proof', family: 'Member Identity & Profile' },
      { name: 'Name Change', family: 'Member Identity & Profile' },
      { name: 'Court Order', family: 'Legal' },
    ]),
    reviewUploadPage: vi.fn(),
    resetUploadPageReview: vi.fn(),
  }
})

import { resetUploadPageReview, reviewUploadPage } from '../api'
import { AuthProvider } from '../auth'
import ReviewWorkbench from './ReviewWorkbench'

function pageRecord(pageNumber: number, overrides: Partial<PageRecord> = {}): PageRecord {
  return {
    source_file_id: 'file-abc',
    source_file_name: 'blob_03.pdf',
    source_page_number: pageNumber,
    document_instance_id: `doc-${pageNumber}`,
    page_of_document: '1/1',
    document_family: 'Member Identity & Profile',
    document_type: 'ID Proof',
    classification_confidence: 0.42,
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

function pipeline(records: PageRecord[]): UploadPipelineResponse {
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

function pid(n: number): string {
  return `file-abc#p${n}`
}

describe('ReviewWorkbench — split panel & prediction (AC1)', () => {
  beforeEach(() => vi.clearAllMocks())

  it('shows the source-page image beside the prediction panel', async () => {
    render(<ReviewWorkbench result={pipeline([pageRecord(3)])} onUpdated={() => {}} />)
    await screen.findByText('Predicted document type')

    // Image (left) points at the full-res page endpoint for source page 3.
    const img = screen.getByRole('img', { name: /source page 3/i }) as HTMLImageElement
    expect(img.getAttribute('src')).toBe('/api/ingest/page/up1/3')

    // Prediction panel (right): type, family, confidence. The predicted type is
    // the .prediction-type <dd> (the taxonomy dropdown also lists "ID Proof" as an
    // option, so scope the assertion to the prediction display, not the whole doc).
    const typeEl = document.querySelector('.prediction-type') as HTMLElement
    expect(typeEl).toHaveTextContent('ID Proof')
    expect(screen.getByText('Member Identity & Profile')).toBeInTheDocument()
    expect(screen.getByText('42%')).toBeInTheDocument()
  })

  it('lists up to five alternatives, not more', async () => {
    const alts = Array.from({ length: 6 }, (_, i) => ({
      document_type: `Alt ${i + 1}`,
      confidence: 0.1 - i * 0.01,
    }))
    render(
      <ReviewWorkbench result={pipeline([pageRecord(1, { alternatives: alts })])} onUpdated={() => {}} />,
    )
    await screen.findByText('Predicted document type')
    expect(screen.getByRole('button', { name: /Alt 5/ })).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /Alt 6/ })).toBeNull()
  })

  it('shows an image-unavailable message when the page image fails to load', async () => {
    render(<ReviewWorkbench result={pipeline([pageRecord(2)])} onUpdated={() => {}} />)
    await screen.findByText('Predicted document type')
    fireEvent.error(screen.getByRole('img', { name: /source page 2/i }))
    expect(await screen.findByText(/image unavailable for page 2/i)).toBeInTheDocument()
  })
})

describe('ReviewWorkbench — decisions & auto-advance (AC2/AC3/AC7)', () => {
  beforeEach(() => vi.clearAllMocks())

  it('confirms the current page with Apply and advances to the next (AC7)', async () => {
    // A stateful parent mirrors the real wiring: onUpdated swaps in the refreshed
    // run, so once page 1 is reviewed the workbench advances to page 2 by itself.
    const start = pipeline([pageRecord(1), pageRecord(2)])
    const afterConfirm = pipeline([
      pageRecord(1, { review_status: 'reviewed', reviewer_id: 'demo.reviewer' }),
      pageRecord(2),
    ])
    vi.mocked(reviewUploadPage).mockResolvedValue(afterConfirm)

    function Parent() {
      const [r, setR] = useState(start)
      return <ReviewWorkbench result={r} onUpdated={setR} />
    }
    render(<Parent />)
    await screen.findByText('Predicted document type')
    expect(screen.getByRole('img', { name: /source page 1/i })).toBeInTheDocument()

    await userEvent.click(screen.getByRole('button', { name: /^apply$/i }))
    expect(reviewUploadPage).toHaveBeenCalledWith(
      'up1',
      expect.objectContaining({ page_id: pid(1), action: 'confirm', corrected_type: null }),
    )
    // Auto-advance: page 2 is now the current page (no full reload).
    expect(await screen.findByRole('img', { name: /source page 2/i })).toBeInTheDocument()
  })

  it('corrects to a clicked alternative via Apply (AC3)', async () => {
    const result = pipeline([
      pageRecord(1, { alternatives: [{ document_type: 'Name Change', confidence: 0.3 }] }),
    ])
    vi.mocked(reviewUploadPage).mockResolvedValue(result)
    render(<ReviewWorkbench result={result} onUpdated={() => {}} />)
    await screen.findByText('Predicted document type')

    await userEvent.click(screen.getByRole('button', { name: /Name Change/ }))
    expect(screen.getByRole('combobox')).toHaveValue('Name Change')

    await userEvent.click(screen.getByRole('button', { name: /^apply$/i }))
    expect(reviewUploadPage).toHaveBeenCalledWith(
      'up1',
      expect.objectContaining({ action: 'correct', corrected_type: 'Name Change' }),
    )
  })

  it('free-picks any taxonomy type via the searchable picker and corrects to it (AC5)', async () => {
    const result = pipeline([pageRecord(1)])
    vi.mocked(reviewUploadPage).mockResolvedValue(result)
    render(<ReviewWorkbench result={result} onUpdated={() => {}} />)
    await screen.findByText('Predicted document type')

    // AC5: type-ahead. Open the combobox, type to filter, and pick the match —
    // "Court Order" is NOT in the alternatives list, proving free-pick over the
    // full taxonomy.
    const combo = screen.getByRole('combobox')
    await userEvent.click(combo)
    await userEvent.type(combo, 'court')
    await userEvent.click(screen.getByRole('option', { name: /court order/i }))
    expect(combo).toHaveValue('Court Order')

    await userEvent.click(screen.getByRole('button', { name: /^apply$/i }))
    expect(reviewUploadPage).toHaveBeenCalledWith(
      'up1',
      expect.objectContaining({ action: 'correct', corrected_type: 'Court Order' }),
    )
  })

  it('filters the taxonomy as the reviewer types (AC5 type-ahead)', async () => {
    render(<ReviewWorkbench result={pipeline([pageRecord(1)])} onUpdated={() => {}} />)
    await screen.findByText('Predicted document type')

    const combo = screen.getByRole('combobox')
    await userEvent.click(combo)
    // All three seeded types are listed when the query is empty.
    expect(screen.getAllByRole('option')).toHaveLength(3)
    // Typing narrows to matches only.
    await userEvent.type(combo, 'change')
    const opts = screen.getAllByRole('option')
    expect(opts).toHaveLength(1)
    expect(opts[0]).toHaveTextContent(/name change/i)
  })

  it('rejects the current page only after confirmation (destructive-action guard)', async () => {
    const result = pipeline([pageRecord(1)])
    vi.mocked(reviewUploadPage).mockResolvedValue(result)
    render(<ReviewWorkbench result={result} onUpdated={() => {}} />)
    await screen.findByText('Predicted document type')

    // First Reject arms the confirmation — it does NOT reject yet.
    await userEvent.click(screen.getByRole('button', { name: /^reject$/i }))
    expect(reviewUploadPage).not.toHaveBeenCalled()
    expect(screen.getByText(/reject this page\?/i)).toBeInTheDocument()

    // Confirm actually rejects.
    await userEvent.click(screen.getByRole('button', { name: /confirm reject/i }))
    expect(reviewUploadPage).toHaveBeenCalledWith(
      'up1',
      expect.objectContaining({ action: 'reject' }),
    )
  })

  it('cancels an armed reject without calling the API', async () => {
    const result = pipeline([pageRecord(1)])
    vi.mocked(reviewUploadPage).mockResolvedValue(result)
    render(<ReviewWorkbench result={result} onUpdated={() => {}} />)
    await screen.findByText('Predicted document type')

    await userEvent.click(screen.getByRole('button', { name: /^reject$/i }))
    await userEvent.click(screen.getByRole('button', { name: /^cancel$/i }))

    expect(reviewUploadPage).not.toHaveBeenCalled()
    // Back to the normal action row.
    expect(screen.getByRole('button', { name: /^apply$/i })).toBeInTheDocument()
    expect(screen.queryByText(/reject this page\?/i)).toBeNull()
  })
})

describe('ReviewWorkbench — keyboard shortcuts (AC2/AC4)', () => {
  beforeEach(() => vi.clearAllMocks())

  it('Enter confirms the current page', async () => {
    const result = pipeline([pageRecord(1)])
    vi.mocked(reviewUploadPage).mockResolvedValue(result)
    render(<ReviewWorkbench result={result} onUpdated={() => {}} />)
    await screen.findByText('Predicted document type')

    await userEvent.keyboard('{Enter}')
    expect(reviewUploadPage).toHaveBeenCalledWith(
      'up1',
      expect.objectContaining({ page_id: pid(1), action: 'confirm' }),
    )
  })

  it('Y confirms just like Enter', async () => {
    const result = pipeline([pageRecord(1)])
    vi.mocked(reviewUploadPage).mockResolvedValue(result)
    render(<ReviewWorkbench result={result} onUpdated={() => {}} />)
    await screen.findByText('Predicted document type')

    await userEvent.keyboard('y')
    expect(reviewUploadPage).toHaveBeenCalledWith(
      'up1',
      expect.objectContaining({ action: 'confirm' }),
    )
  })

  it('S skips the current page (persisted) and advances to the next (H-1/AC7)', async () => {
    // Skip is now a persisted decision: it sends a 'skip' action; the refreshed
    // run marks page 1 'skipped', so the workbench advances to page 2.
    const start = pipeline([pageRecord(1), pageRecord(2)])
    vi.mocked(reviewUploadPage).mockResolvedValue(
      pipeline([
        pageRecord(1, { review_status: 'skipped', reviewer_id: 'demo.reviewer' }),
        pageRecord(2),
      ]),
    )
    function Parent() {
      const [r, setR] = useState(start)
      return <ReviewWorkbench result={r} onUpdated={setR} />
    }
    render(<Parent />)
    await screen.findByText('Predicted document type')
    expect(screen.getByRole('img', { name: /source page 1/i })).toBeInTheDocument()

    await userEvent.keyboard('s')
    expect(reviewUploadPage).toHaveBeenCalledWith(
      'up1',
      expect.objectContaining({ page_id: pid(1), action: 'skip' }),
    )
    // Auto-advance to page 2 (page 1 left the queue as 'skipped').
    expect(await screen.findByRole('img', { name: /source page 2/i })).toBeInTheDocument()
  })

  it('R arms the reject confirmation but does not reject on the first press', async () => {
    const result = pipeline([pageRecord(1)])
    vi.mocked(reviewUploadPage).mockResolvedValue(result)
    render(<ReviewWorkbench result={result} onUpdated={() => {}} />)
    await screen.findByText('Predicted document type')

    await userEvent.keyboard('r')
    // Armed, not rejected.
    expect(reviewUploadPage).not.toHaveBeenCalled()
    expect(screen.getByText(/reject this page\?/i)).toBeInTheDocument()

    // A second R confirms the rejection.
    await userEvent.keyboard('r')
    expect(reviewUploadPage).toHaveBeenCalledWith(
      'up1',
      expect.objectContaining({ action: 'reject' }),
    )
  })

  it('Escape cancels an armed reject', async () => {
    const result = pipeline([pageRecord(1)])
    vi.mocked(reviewUploadPage).mockResolvedValue(result)
    render(<ReviewWorkbench result={result} onUpdated={() => {}} />)
    await screen.findByText('Predicted document type')

    await userEvent.keyboard('r') // arm
    expect(screen.getByText(/reject this page\?/i)).toBeInTheDocument()
    await userEvent.keyboard('{Escape}') // cancel
    expect(screen.queryByText(/reject this page\?/i)).toBeNull()
    expect(reviewUploadPage).not.toHaveBeenCalled()
  })

  it('while a reject is armed, Enter confirms the reject (not Apply)', async () => {
    const result = pipeline([pageRecord(1)])
    vi.mocked(reviewUploadPage).mockResolvedValue(result)
    render(<ReviewWorkbench result={result} onUpdated={() => {}} />)
    await screen.findByText('Predicted document type')

    await userEvent.keyboard('r') // arm reject
    await userEvent.keyboard('{Enter}') // Enter now confirms the reject
    expect(reviewUploadPage).toHaveBeenCalledWith(
      'up1',
      expect.objectContaining({ action: 'reject' }),
    )
  })
})

describe('ReviewWorkbench — empty state & Skipped-Pages Review (AC8)', () => {
  beforeEach(() => vi.clearAllMocks())

  it('shows "No more pages to review" when nothing is pending and nothing was skipped', async () => {
    render(
      <ReviewWorkbench
        result={pipeline([pageRecord(1, { review_status: 'reviewed', reviewer_id: 'demo.reviewer' })])}
        onUpdated={() => {}}
      />,
    )
    // The visible empty-state title (the live-region announcer may echo the same
    // text for screen readers, so scope to the heading element).
    const empty = await screen.findByText(
      (_content, el) => el?.className === 'workbench-empty-title',
    )
    expect(empty).toHaveTextContent(/no more pages to review/i)
    // Nothing skipped -> nothing to reopen, no auto-reopen.
    expect(resetUploadPageReview).not.toHaveBeenCalled()
  })

  it('shows the "Review skipped pages" button (no auto-start) once the first pass is done', async () => {
    // First pass done (page 1 reviewed) but pages 2 & 3 are skipped. The prompt
    // must appear with a manual button — nothing is reopened until it is clicked.
    render(
      <ReviewWorkbench
        result={pipeline([
          pageRecord(1, { review_status: 'reviewed', reviewer_id: 'demo.reviewer' }),
          pageRecord(2, { review_status: 'skipped', reviewer_id: 'demo.reviewer' }),
          pageRecord(3, { review_status: 'skipped', reviewer_id: 'demo.reviewer' }),
        ])}
        onUpdated={() => {}}
      />,
    )
    const title = await screen.findByText(
      (_c, el) => el?.className === 'workbench-empty-title',
    )
    expect(title).toHaveTextContent(/2 skipped pages to revisit/i)
    expect(
      screen.getByRole('button', { name: /review skipped pages/i }),
    ).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /done for now/i })).toBeInTheDocument()
    // No auto-start: nothing reopened until the button is clicked.
    expect(resetUploadPageReview).not.toHaveBeenCalled()
  })

  it('clicking the button reopens ONLY the first skipped page (one at a time), never a decided one', async () => {
    const skippedRun = pipeline([
      pageRecord(1, { review_status: 'reviewed', reviewer_id: 'demo.reviewer' }),
      pageRecord(2, { review_status: 'skipped', reviewer_id: 'demo.reviewer' }),
      pageRecord(3, { review_status: 'skipped', reviewer_id: 'demo.reviewer' }),
    ])
    vi.mocked(resetUploadPageReview).mockResolvedValue(skippedRun)
    const onUpdated = vi.fn()
    render(<ReviewWorkbench result={skippedRun} onUpdated={onUpdated} />)

    await userEvent.click(
      await screen.findByRole('button', { name: /review skipped pages/i }),
    )

    // EXACTLY ONE reset — the first skipped page (page 2), never the reviewed page 1.
    await waitFor(() => expect(resetUploadPageReview).toHaveBeenCalledTimes(1))
    expect(resetUploadPageReview).toHaveBeenCalledWith(
      'up1',
      expect.objectContaining({ page_id: pid(2) }),
    )
    expect(resetUploadPageReview).not.toHaveBeenCalledWith(
      'up1',
      expect.objectContaining({ page_id: pid(1) }),
    )
    expect(onUpdated).toHaveBeenCalled()
  })

  it('the reopened skipped page actually appears in the workbench for review (stateful)', async () => {
    // Real wiring: a stateful parent swaps in the reset result, so clicking the
    // button brings the skipped page back as the current page to review.
    const start = pipeline([
      pageRecord(1, { review_status: 'skipped', reviewer_id: 'demo.reviewer' }),
    ])
    // Reset returns the page back in the queue (needs_review).
    vi.mocked(resetUploadPageReview).mockResolvedValue(pipeline([pageRecord(1)]))
    function Parent() {
      const [r, setR] = useState(start)
      return <ReviewWorkbench result={r} onUpdated={setR} />
    }
    render(<Parent />)

    // The button reads "Review skipped page" (singular) with one skipped page.
    await userEvent.click(await screen.findByRole('button', { name: /review skipped page/i }))

    // After reopening, page 1 is now the current review page — its image + panel show.
    expect(await screen.findByText('Predicted document type')).toBeInTheDocument()
    expect(screen.getByRole('img', { name: /source page 1/i })).toBeInTheDocument()
    // The prompt is gone (there's a page to review again).
    expect(screen.queryByRole('button', { name: /review skipped page/i })).toBeNull()
  })

  it('works through the skipped set one at a time (click → review → button returns for the next)', async () => {
    // Two skipped pages. Clicking reopens page 1 only; after reviewing it, the
    // prompt returns for the remaining page 2, which a second click reopens.
    function Parent() {
      const [r, setR] = useState(
        pipeline([
          pageRecord(1, { review_status: 'skipped', reviewer_id: 'demo.reviewer' }),
          pageRecord(2, { review_status: 'skipped', reviewer_id: 'demo.reviewer' }),
        ]),
      )
      return <ReviewWorkbench result={r} onUpdated={setR} />
    }
    // First reopen: page 1 -> needs_review, page 2 stays skipped.
    vi.mocked(resetUploadPageReview).mockResolvedValueOnce(
      pipeline([
        pageRecord(1),
        pageRecord(2, { review_status: 'skipped', reviewer_id: 'demo.reviewer' }),
      ]),
    )
    // Confirm page 1 -> reviewed; page 2 still skipped -> prompt returns.
    vi.mocked(reviewUploadPage).mockResolvedValueOnce(
      pipeline([
        pageRecord(1, { review_status: 'reviewed', reviewer_id: 'demo.reviewer' }),
        pageRecord(2, { review_status: 'skipped', reviewer_id: 'demo.reviewer' }),
      ]),
    )
    render(<Parent />)

    // Prompt shows "2 skipped ... to revisit". Reopen the first.
    await userEvent.click(
      await screen.findByRole('button', { name: /review skipped pages/i }),
    )
    // Page 1 is now under review.
    expect(await screen.findByRole('img', { name: /source page 1/i })).toBeInTheDocument()

    // Confirm page 1.
    await userEvent.click(screen.getByRole('button', { name: /^apply$/i }))

    // The prompt returns for the ONE remaining skipped page (page 2) — one click each.
    const title = await screen.findByText(
      (_c, el) => el?.className === 'workbench-empty-title',
    )
    expect(title).toHaveTextContent(/1 skipped page to revisit/i)
    expect(screen.getByRole('button', { name: /review skipped page/i })).toBeInTheDocument()
  })

  it('"Done for now" dismisses the prompt and shows the plain done state (pages stay skipped)', async () => {
    render(
      <ReviewWorkbench
        result={pipeline([pageRecord(1, { review_status: 'skipped', reviewer_id: 'demo.reviewer' })])}
        onUpdated={() => {}}
      />,
    )
    await userEvent.click(await screen.findByRole('button', { name: /done for now/i }))

    // Prompt gone; the plain done state (with a Reset hint) shows instead.
    expect(screen.queryByRole('button', { name: /review .*skipped page/i })).toBeNull()
    const title = screen.getByText((_c, el) => el?.className === 'workbench-empty-title')
    expect(title).toHaveTextContent(/no more pages to review/i)
    // "Done for now" never reopens anything.
    expect(resetUploadPageReview).not.toHaveBeenCalled()
  })

  it('does not offer the button for a view-only role — it explains the skipped pages instead', async () => {
    // An operator can view the queue but cannot record decisions, so no reopen
    // affordance — a static notice explains the skipped pages instead.
    render(
      <AuthProvider
        value={{
          user: { username: 'op.user', role: 'operator', must_change_password: false },
          signOut: () => {},
        }}
      >
        <ReviewWorkbench
          result={pipeline([
            pageRecord(1, { review_status: 'reviewed', reviewer_id: 'demo.reviewer' }),
            pageRecord(2, { review_status: 'skipped', reviewer_id: 'demo.reviewer' }),
          ])}
          onUpdated={() => {}}
        />
      </AuthProvider>,
    )
    const title = await screen.findByText(
      (_c, el) => el?.className === 'workbench-empty-title',
    )
    expect(title).toHaveTextContent(/1 skipped page still awaiting a decision/i)
    expect(screen.queryByRole('button', { name: /review skipped page/i })).toBeNull()
    expect(resetUploadPageReview).not.toHaveBeenCalled()
  })
})

describe('ReviewWorkbench — focused page (Review Page hand-off)', () => {
  beforeEach(() => vi.clearAllMocks())

  it('shows the EXACT focused page, not the front of the queue', async () => {
    // Two pending pages; the front of the queue is page 1, but the reviewer
    // navigated to page 2 — the workbench must show page 2.
    render(
      <ReviewWorkbench
        result={pipeline([pageRecord(1), pageRecord(2)])}
        onUpdated={() => {}}
        focusedPageId={pid(2)}
      />,
    )
    await screen.findByText('Predicted document type')
    expect(screen.getByRole('img', { name: /source page 2/i })).toBeInTheDocument()
    expect(screen.queryByRole('img', { name: /source page 1/i })).toBeNull()
    // A needs-review focused page keeps the full decision controls.
    expect(screen.getByRole('button', { name: /^apply$/i })).toBeInTheDocument()
  })

  it('shows a decided (skipped) focused page read-only with a Reset, and no Apply/Skip/Reject', async () => {
    render(
      <ReviewWorkbench
        result={pipeline([pageRecord(2, { review_status: 'skipped', reviewer_id: 'admin' })])}
        onUpdated={() => {}}
        focusedPageId={pid(2)}
      />,
    )
    await screen.findByText('Predicted document type')
    // The page renders (image + prediction) even though it isn't in the queue.
    expect(screen.getByRole('img', { name: /source page 2/i })).toBeInTheDocument()
    // Read-only: it explains the disposition and offers only Reset.
    expect(screen.getByText(/already/i)).toHaveTextContent(/skipped/i)
    expect(screen.getByRole('button', { name: /reset changes/i })).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /^apply$/i })).toBeNull()
    expect(screen.queryByRole('button', { name: /^skip$/i })).toBeNull()
    expect(screen.queryByRole('button', { name: /^reject$/i })).toBeNull()
    // The correction picker is not offered on a read-only page.
    expect(screen.queryByRole('combobox')).toBeNull()
  })

  it('Reset on a focused decided page calls the reset API for that exact page', async () => {
    const decided = pipeline([pageRecord(2, { review_status: 'skipped', reviewer_id: 'admin' })])
    vi.mocked(resetUploadPageReview).mockResolvedValue(pipeline([pageRecord(2)]))
    render(
      <ReviewWorkbench result={decided} onUpdated={() => {}} focusedPageId={pid(2)} />,
    )
    await screen.findByText('Predicted document type')

    await userEvent.click(screen.getByRole('button', { name: /reset changes/i }))
    expect(resetUploadPageReview).toHaveBeenCalledWith(
      'up1',
      expect.objectContaining({ page_id: pid(2) }),
    )
  })

  it('re-fetches the page image and re-shows editable controls after resetting a rejected page', async () => {
    // Reported flow: a page rejected by mistake is opened read-only, Reset is
    // clicked, and the page must come back — image fetched again (cache-busted so a
    // previously-errored/cached image reloads) with the full review controls.
    function RejectResetHost() {
      const [focus, setFocus] = useState<string | null>(pid(2))
      const [run, setRun] = useState(
        pipeline([pageRecord(1), pageRecord(2, { review_status: 'rejected', reviewer_id: 'admin' })]),
      )
      return (
        <ReviewWorkbench
          result={run}
          onUpdated={setRun}
          focusedPageId={focus}
          onClearFocus={() => setFocus(null)}
          onNavigatePage={setFocus}
        />
      )
    }
    // Reset returns page 2 to needs_review.
    vi.mocked(resetUploadPageReview).mockResolvedValue(
      pipeline([pageRecord(1), pageRecord(2)]),
    )
    render(<RejectResetHost />)
    await screen.findByText('Predicted document type')

    // Rejected page is read-only: Reset present, Apply absent.
    const img = screen.getByRole('img', { name: /source page 2/i }) as HTMLImageElement
    const srcBefore = img.getAttribute('src')
    expect(srcBefore).toBe('/api/ingest/page/up1/2') // clean URL before reset
    expect(screen.queryByRole('button', { name: /^apply$/i })).toBeNull()

    await userEvent.click(screen.getByRole('button', { name: /reset changes/i }))

    // The same page stays focused, now editable (full controls back)…
    expect(await screen.findByRole('button', { name: /^apply$/i })).toBeInTheDocument()
    // …and its image is re-fetched with a cache-busting query so it reloads.
    const imgAfter = screen.getByRole('img', { name: /source page 2/i }) as HTMLImageElement
    expect(imgAfter.getAttribute('src')).toMatch(/\/api\/ingest\/page\/up1\/2\?reload=\d+/)
  })

  it('keyboard shortcuts do not fire on a read-only focused page', async () => {
    render(
      <ReviewWorkbench
        result={pipeline([pageRecord(2, { review_status: 'reviewed', reviewer_id: 'admin' })])}
        onUpdated={() => {}}
        focusedPageId={pid(2)}
      />,
    )
    await screen.findByText('Predicted document type')

    await userEvent.keyboard('{Enter}')
    await userEvent.keyboard('y')
    await userEvent.keyboard('s')
    await userEvent.keyboard('r')
    // A decided page is read-only — no review/reset is triggered by shortcuts.
    expect(reviewUploadPage).not.toHaveBeenCalled()
  })

  it('clears the focus after deciding a focused needs-review page (so the queue resumes)', async () => {
    const start = pipeline([pageRecord(2), pageRecord(1)])
    vi.mocked(reviewUploadPage).mockResolvedValue(
      pipeline([
        pageRecord(2, { review_status: 'reviewed', reviewer_id: 'admin' }),
        pageRecord(1),
      ]),
    )
    const onClearFocus = vi.fn()
    render(
      <ReviewWorkbench
        result={start}
        onUpdated={() => {}}
        focusedPageId={pid(2)}
        onClearFocus={onClearFocus}
      />,
    )
    await screen.findByText('Predicted document type')
    expect(screen.getByRole('img', { name: /source page 2/i })).toBeInTheDocument()

    await userEvent.click(screen.getByRole('button', { name: /^apply$/i }))
    expect(reviewUploadPage).toHaveBeenCalledWith(
      'up1',
      expect.objectContaining({ page_id: pid(2), action: 'confirm' }),
    )
    // Deciding the focused page drops the navigation intent so the workbench
    // resumes its pending queue.
    expect(onClearFocus).toHaveBeenCalled()
  })

  it('falls back to the queue front when the focused page id is unknown', async () => {
    // A stale focus id (page no longer in the run) must not blank the workbench.
    render(
      <ReviewWorkbench
        result={pipeline([pageRecord(1)])}
        onUpdated={() => {}}
        focusedPageId={pid(9)}
      />,
    )
    await screen.findByText('Predicted document type')
    expect(screen.getByRole('img', { name: /source page 1/i })).toBeInTheDocument()
  })
})

describe('ReviewWorkbench — Prev/Next page navigation (every page)', () => {
  beforeEach(() => vi.clearAllMocks())

  // A stateful host that mirrors PreviewList's wiring: focusedPageId is state, and
  // onNavigatePage / onClearFocus update it — so Prev/Next actually change the page.
  function Host({
    pages,
    initialFocus = null,
  }: {
    pages: PageRecord[]
    initialFocus?: string | null
  }) {
    const [focus, setFocus] = useState<string | null>(initialFocus)
    const [run, setRun] = useState(pipeline(pages))
    return (
      <ReviewWorkbench
        result={run}
        onUpdated={setRun}
        focusedPageId={focus}
        onClearFocus={() => setFocus(null)}
        onNavigatePage={setFocus}
      />
    )
  }

  it('Next advances to the following document page, staying in the workbench', async () => {
    render(<Host pages={[pageRecord(1), pageRecord(2), pageRecord(3)]} initialFocus={pid(1)} />)
    await screen.findByText('Predicted document type')
    expect(screen.getByRole('img', { name: /source page 1/i })).toBeInTheDocument()

    await userEvent.click(screen.getByRole('button', { name: /next page/i }))
    expect(await screen.findByRole('img', { name: /source page 2/i })).toBeInTheDocument()
    // Still the workbench (same heading present), no full reload.
    expect(screen.getByRole('heading', { name: /review workbench/i })).toBeInTheDocument()
  })

  it('Prev goes back to the preceding document page', async () => {
    render(<Host pages={[pageRecord(1), pageRecord(2), pageRecord(3)]} initialFocus={pid(2)} />)
    await screen.findByText('Predicted document type')
    expect(screen.getByRole('img', { name: /source page 2/i })).toBeInTheDocument()

    await userEvent.click(screen.getByRole('button', { name: /previous page/i }))
    expect(await screen.findByRole('img', { name: /source page 1/i })).toBeInTheDocument()
  })

  it('pages through ALL pages regardless of status (auto-approved included)', async () => {
    render(
      <Host
        pages={[
          pageRecord(1, { review_status: 'reviewed', reviewer_id: 'admin' }),
          pageRecord(2, { review_status: 'auto_approved', routing_reason: null }),
          pageRecord(3, { review_status: 'needs_review' }),
        ]}
        initialFocus={pid(1)}
      />,
    )
    await screen.findByText('Predicted document type')

    await userEvent.click(screen.getByRole('button', { name: /next page/i }))
    // The auto-approved page is reachable (not skipped over).
    expect(await screen.findByRole('img', { name: /source page 2/i })).toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: /next page/i }))
    expect(await screen.findByRole('img', { name: /source page 3/i })).toBeInTheDocument()
  })

  it('disables Previous on the first page and Next on the last page (boundaries)', async () => {
    render(<Host pages={[pageRecord(1), pageRecord(2)]} initialFocus={pid(1)} />)
    await screen.findByText('Predicted document type')

    // First page: Prev disabled, Next enabled.
    expect(screen.getByRole('button', { name: /previous page/i })).toBeDisabled()
    expect(screen.getByRole('button', { name: /next page/i })).toBeEnabled()

    await userEvent.click(screen.getByRole('button', { name: /next page/i }))
    await screen.findByRole('img', { name: /source page 2/i })

    // Last page: Next disabled, Prev enabled.
    expect(screen.getByRole('button', { name: /next page/i })).toBeDisabled()
    expect(screen.getByRole('button', { name: /previous page/i })).toBeEnabled()
  })

  it('preserves a staged correction when navigating away and back (state kept)', async () => {
    render(
      <Host
        pages={[
          pageRecord(1, { alternatives: [{ document_type: 'Name Change', confidence: 0.3 }] }),
          pageRecord(2),
        ]}
        initialFocus={pid(1)}
      />,
    )
    await screen.findByText('Predicted document type')

    // Stage a correction on page 1.
    await userEvent.click(screen.getByRole('button', { name: /Name Change/ }))
    expect(screen.getByRole('combobox')).toHaveValue('Name Change')

    // Go to page 2, then back to page 1 — the staged pick survives (selection is
    // keyed by page id).
    await userEvent.click(screen.getByRole('button', { name: /next page/i }))
    await screen.findByRole('img', { name: /source page 2/i })
    await userEvent.click(screen.getByRole('button', { name: /previous page/i }))
    await screen.findByRole('img', { name: /source page 1/i })
    expect(screen.getByRole('combobox')).toHaveValue('Name Change')
  })

  it('does not render the pager for a single-page run', async () => {
    render(<Host pages={[pageRecord(1)]} initialFocus={pid(1)} />)
    await screen.findByText('Predicted document type')
    expect(screen.queryByRole('button', { name: /next page/i })).toBeNull()
    expect(screen.queryByRole('button', { name: /previous page/i })).toBeNull()
  })

  it('lets the reviewer page to a decided page and Reset it from the workbench', async () => {
    // Req 1: Reset lives on the workbench. Page to a reviewed page and reset it.
    function ResetHost() {
      const [focus, setFocus] = useState<string | null>(pid(1))
      const [run, setRun] = useState(
        pipeline([pageRecord(1), pageRecord(2, { review_status: 'reviewed', reviewer_id: 'admin' })]),
      )
      return (
        <ReviewWorkbench
          result={run}
          onUpdated={setRun}
          focusedPageId={focus}
          onClearFocus={() => setFocus(null)}
          onNavigatePage={setFocus}
        />
      )
    }
    vi.mocked(resetUploadPageReview).mockResolvedValue(pipeline([pageRecord(1), pageRecord(2)]))
    render(<ResetHost />)
    await screen.findByText('Predicted document type')

    await userEvent.click(screen.getByRole('button', { name: /next page/i }))
    await screen.findByRole('img', { name: /source page 2/i })
    // The decided page shows Reset (and no Apply).
    const reset = await screen.findByRole('button', { name: /reset changes/i })
    expect(screen.queryByRole('button', { name: /^apply$/i })).toBeNull()

    await userEvent.click(reset)
    expect(resetUploadPageReview).toHaveBeenCalledWith(
      'up1',
      expect.objectContaining({ page_id: pid(2) }),
    )
  })
})

describe('ReviewWorkbench — progress', () => {
  beforeEach(() => vi.clearAllMocks())

  it('reports reviewed / total across the run', async () => {
    render(
      <ReviewWorkbench
        result={pipeline([
          pageRecord(1, { review_status: 'reviewed', reviewer_id: 'demo.reviewer' }),
          pageRecord(2),
          pageRecord(3),
        ])}
        onUpdated={() => {}}
      />,
    )
    // Progress counts EVERY flagged page (pending + already dispositioned) so the
    // total is stable: here 1 reviewed + 2 pending = 3 flagged -> "1 of 3 reviewed".
    await screen.findByText('Predicted document type')
    expect(screen.getByText(/1 of 3 reviewed/i)).toBeInTheDocument()

    // The bar exposes real progressbar semantics. Two progressbars exist (review
    // progress + confidence); the review one carries the total (3) as its max.
    const reviewBar = screen
      .getAllByRole('progressbar')
      .find((el) => el.getAttribute('aria-valuemax') === '3')
    expect(reviewBar).toBeDefined()
    expect(reviewBar).toHaveAttribute('aria-valuenow', '1')
  })
})

describe('ReviewWorkbench — keyboard safety (hardening)', () => {
  beforeEach(() => vi.clearAllMocks())

  it('does not hijack Enter when a non-Apply control is focused', async () => {
    const result = pipeline([pageRecord(1)])
    vi.mocked(reviewUploadPage).mockResolvedValue(result)
    render(<ReviewWorkbench result={result} onUpdated={() => {}} />)
    await screen.findByText('Predicted document type')

    // Focus the Skip button and press Enter: it must activate Skip (its own
    // handler), NOT be captured by the global shortcut and fire Apply/confirm.
    const skipBtn = screen.getByRole('button', { name: /^skip$/i })
    skipBtn.focus()
    await userEvent.keyboard('{Enter}')

    // The Skip button's own handler fired — a 'skip' action, never 'confirm'.
    expect(reviewUploadPage).toHaveBeenCalledTimes(1)
    expect(reviewUploadPage).toHaveBeenCalledWith(
      'up1',
      expect.objectContaining({ action: 'skip' }),
    )
  })

  it('ignores auto-repeat so a held key cannot blow through the queue', async () => {
    const result = pipeline([pageRecord(1), pageRecord(2)])
    vi.mocked(reviewUploadPage).mockResolvedValue(result)
    render(<ReviewWorkbench result={result} onUpdated={() => {}} />)
    await screen.findByText('Predicted document type')

    // A repeated keydown (held key) must be ignored.
    fireEvent.keyDown(document, { key: 'Enter', repeat: true })
    expect(reviewUploadPage).not.toHaveBeenCalled()

    // A genuine (non-repeat) press still works.
    fireEvent.keyDown(document, { key: 'Enter' })
    await waitFor(() => expect(reviewUploadPage).toHaveBeenCalledTimes(1))
  })

  it('exposes the error as an alert', async () => {
    const result = pipeline([pageRecord(1)])
    vi.mocked(reviewUploadPage).mockRejectedValue(new Error('Server exploded'))
    render(<ReviewWorkbench result={result} onUpdated={() => {}} />)
    await screen.findByText('Predicted document type')

    await userEvent.click(screen.getByRole('button', { name: /^apply$/i }))
    const alert = await screen.findByRole('alert')
    expect(alert).toHaveTextContent(/server exploded/i)
  })
})
