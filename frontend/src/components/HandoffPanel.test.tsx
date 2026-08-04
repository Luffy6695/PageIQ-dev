import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it, vi } from 'vitest'

vi.mock('../api', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../api')>()
  return {
    ...actual,
    fetchHandoffStatus: vi.fn(),
    buildPackage: vi.fn(),
    runHandoff: vi.fn(),
  }
})

import { buildPackage, fetchHandoffStatus, runHandoff } from '../api'
import type { HandoffStatus, Reconciliation } from '../types'
import HandoffPanel from './HandoffPanel'

const RECON: Reconciliation = {
  ok: true,
  pages_in: 4,
  pages_out: 3,
  dropped: 0,
  held: 1,
  skipped: 0,
  remainder: 0,
  missing: [],
  extra: [],
  duplicated: [],
}

const SUCCESS: HandoffStatus = {
  upload_id: 'u1',
  attempted: true,
  success: true,
  connector: 'watched_folder',
  destination: '/srv/ingest/u1',
  run_timestamp: '2024-01-01T00:00:00+00:00',
  delivered_files: 5,
  message: 'Delivered 5 file(s).',
  reconciliation: RECON,
}

describe('HandoffPanel', () => {
  beforeEach(() => {
    vi.mocked(fetchHandoffStatus).mockReset()
    vi.mocked(buildPackage).mockReset()
    vi.mocked(runHandoff).mockReset()
  })

  it('rehydrates the last delivery outcome on mount (AC6)', async () => {
    vi.mocked(fetchHandoffStatus).mockResolvedValue(SUCCESS)
    render(<HandoffPanel uploadId="u1" />)
    expect(await screen.findByText(/Delivered ✓/)).toBeInTheDocument()
    expect(screen.getByText('/srv/ingest/u1')).toBeInTheDocument()
    expect(fetchHandoffStatus).toHaveBeenCalledWith('u1')
  })

  it('shows nothing delivered until a hand-off runs', async () => {
    vi.mocked(fetchHandoffStatus).mockResolvedValue({ attempted: false } as HandoffStatus)
    render(<HandoffPanel uploadId="u1" />)
    await waitFor(() => expect(fetchHandoffStatus).toHaveBeenCalled())
    expect(screen.queryByText(/Delivered ✓/)).toBeNull()
    expect(screen.getByRole('button', { name: /build & hand off/i })).toBeInTheDocument()
  })

  it('delivers on "Build & hand off" and shows the success badge + reconciliation (AC4/AC6)', async () => {
    vi.mocked(fetchHandoffStatus).mockResolvedValue({ attempted: false } as HandoffStatus)
    vi.mocked(runHandoff).mockResolvedValue(SUCCESS)
    render(<HandoffPanel uploadId="u1" />)
    await waitFor(() => expect(fetchHandoffStatus).toHaveBeenCalled())

    await userEvent.click(screen.getByRole('button', { name: /build & hand off/i }))
    expect(runHandoff).toHaveBeenCalledWith('u1')
    expect(await screen.findByText(/Delivered ✓/)).toBeInTheDocument()
    expect(screen.getByText(/✓ reconciled/)).toBeInTheDocument()
  })

  it('surfaces a recorded delivery failure (AC5)', async () => {
    vi.mocked(fetchHandoffStatus).mockResolvedValue({ attempted: false } as HandoffStatus)
    vi.mocked(runHandoff).mockResolvedValue({
      ...SUCCESS,
      success: false,
      delivered_files: 0,
      message: 'hand-off refused: package did not reconcile.',
      reconciliation: { ...RECON, ok: false, remainder: 1, pages_out: 2 },
    })
    render(<HandoffPanel uploadId="u1" />)
    await waitFor(() => expect(fetchHandoffStatus).toHaveBeenCalled())

    await userEvent.click(screen.getByRole('button', { name: /build & hand off/i }))
    expect(await screen.findByText(/Delivery failed ✕/)).toBeInTheDocument()
    expect(screen.getByText(/does not reconcile/)).toBeInTheDocument()
  })
})
