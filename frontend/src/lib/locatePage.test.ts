import { describe, expect, it } from 'vitest'

import type { IngestPage } from '../api'
import { locatePage } from './locatePage'

function page(n: number): IngestPage {
  return { page_number: n, preview_url: `/api/ingest/preview/x/${n}`, text_excerpt: `page ${n}` }
}

const PAGES: IngestPage[] = [page(1), page(2), page(3)]

describe('locatePage', () => {
  it('returns the matching page for a valid 1-based page number', () => {
    const result = locatePage(PAGES, 2)
    expect(result.ok).toBe(true)
    if (result.ok) expect(result.page.page_number).toBe(2)
  })

  it('locates the first and last pages (boundaries)', () => {
    expect(locatePage(PAGES, 1).ok).toBe(true)
    expect(locatePage(PAGES, 3).ok).toBe(true)
  })

  it('reports page_not_found for a page number past the end', () => {
    const result = locatePage(PAGES, 99)
    expect(result.ok).toBe(false)
    if (!result.ok) {
      expect(result.reason).toBe('page_not_found')
      expect(result.message).toContain('99')
    }
  })

  it('reports page_not_found for a non-positive / out-of-range page number', () => {
    expect(locatePage(PAGES, 0).ok).toBe(false)
    const negative = locatePage(PAGES, -1)
    expect(negative.ok).toBe(false)
    if (!negative.ok) expect(negative.reason).toBe('page_not_found')
  })

  it('reports no_document when the page set is empty', () => {
    const result = locatePage([], 1)
    expect(result.ok).toBe(false)
    if (!result.ok) expect(result.reason).toBe('no_document')
  })

  it('reports no_document when pages are null or undefined', () => {
    expect(locatePage(null, 1).ok).toBe(false)
    expect(locatePage(undefined, 1).ok).toBe(false)
  })
})
