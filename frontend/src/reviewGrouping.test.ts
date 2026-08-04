import { describe, expect, it } from 'vitest'

import { computeRowDisplay } from './reviewGrouping'

describe('computeRowDisplay', () => {
  it('labels a 3-page instance Part 1/3..3/3 and groups its rows; a 1-page instance is Part 1/1, ungrouped', () => {
    const pages = [
      { document_instance_id: 'multi' },
      { document_instance_id: 'multi' },
      { document_instance_id: 'multi' },
      { document_instance_id: 'solo' },
    ]

    const rows = computeRowDisplay(pages)

    // 3-page instance: Part n/3 in order, all grouped, brackets on the ends.
    expect(rows.slice(0, 3).map((r) => r.partLabel)).toEqual(['Part 1/3', 'Part 2/3', 'Part 3/3'])
    expect(rows.slice(0, 3).every((r) => r.grouped)).toBe(true)
    expect(rows[0].isFirstInGroup).toBe(true)
    expect(rows[0].isLastInGroup).toBe(false)
    expect(rows[1].isFirstInGroup).toBe(false)
    expect(rows[1].isLastInGroup).toBe(false)
    expect(rows[2].isFirstInGroup).toBe(false)
    expect(rows[2].isLastInGroup).toBe(true)

    // 1-page instance: uniform "Part 1/1" tag, but no multi-page grouping treatment.
    expect(rows[3]).toEqual({
      partLabel: 'Part 1/1',
      grouped: false,
      isFirstInGroup: false,
      isLastInGroup: false,
    })
  })
})
