import { render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it, vi } from 'vitest'

vi.mock('../api', () => ({
  listUsers: vi.fn(),
  createUser: vi.fn(),
  deactivateUser: vi.fn(),
  resetUserPassword: vi.fn(),
}))

import { createUser, deactivateUser, listUsers, resetUserPassword } from '../api'
import { AuthProvider } from '../auth'
import type { AdminUser, AuthUser, CredentialIssued } from '../types'
import AdminUsers from './AdminUsers'

const admin: AuthUser = { username: 'root', role: 'admin', must_change_password: false }

function account(overrides: Partial<AdminUser> = {}): AdminUser {
  return {
    user_id: 'u-1',
    username: 'alice',
    role: 'reviewer',
    is_active: true,
    must_change_password: false,
    created_at: '2026-07-01T00:00:00+00:00',
    deactivated_at: null,
    ...overrides,
  }
}

function issued(overrides: Partial<CredentialIssued> = {}): CredentialIssued {
  return { ...account(), temporary_password: 'temp-pass-xyz', ...overrides }
}

function renderScreen() {
  return render(
    <AuthProvider value={{ user: admin, signOut: () => {} }}>
      <AdminUsers onBack={() => {}} />
    </AuthProvider>,
  )
}

describe('AdminUsers (Epic M / T5)', () => {
  beforeEach(() => {
    vi.clearAllMocks()
  })

  it('lists the accounts on load', async () => {
    vi.mocked(listUsers).mockResolvedValue([
      account({ user_id: 'u-1', username: 'alice', role: 'reviewer' }),
      account({ user_id: 'u-2', username: 'bob', role: 'operator', is_active: false }),
    ])
    renderScreen()

    const table = await screen.findByRole('table')
    expect(within(table).getByText('alice')).toBeInTheDocument()
    expect(within(table).getByText('bob')).toBeInTheDocument()
    expect(within(table).getByText('Deactivated')).toBeInTheDocument()
  })

  it('creates an account and shows the one-time password once', async () => {
    vi.mocked(listUsers).mockResolvedValue([])
    vi.mocked(createUser).mockResolvedValue(
      issued({ username: 'carol', role: 'operator', temporary_password: 'one-time-abc' }),
    )
    renderScreen()
    await screen.findByRole('table')

    await userEvent.type(screen.getByLabelText(/username/i), 'carol')
    await userEvent.selectOptions(screen.getByLabelText(/role/i), 'operator')
    await userEvent.click(screen.getByRole('button', { name: /create account/i }))

    expect(createUser).toHaveBeenCalledWith('carol', 'operator')
    // The one-time credential is surfaced prominently, once.
    expect(await screen.findByText(/one-time-abc/)).toBeInTheDocument()
    // The list is refreshed after the create (mounted once + after create).
    await waitFor(() => expect(listUsers).toHaveBeenCalledTimes(2))
  })

  it('deactivates an account via the API and refreshes', async () => {
    vi.mocked(listUsers).mockResolvedValue([account({ username: 'alice' })])
    vi.mocked(deactivateUser).mockResolvedValue(account({ is_active: false }))
    renderScreen()
    await screen.findByRole('table')

    await userEvent.click(screen.getByRole('button', { name: /deactivate/i }))

    expect(deactivateUser).toHaveBeenCalledWith('u-1')
    await waitFor(() => expect(listUsers).toHaveBeenCalledTimes(2))
  })

  it('resets a password and shows the new one-time credential', async () => {
    vi.mocked(listUsers).mockResolvedValue([account({ username: 'alice' })])
    vi.mocked(resetUserPassword).mockResolvedValue(issued({ temporary_password: 'fresh-999' }))
    renderScreen()
    await screen.findByRole('table')

    await userEvent.click(screen.getByRole('button', { name: /reset password/i }))

    expect(resetUserPassword).toHaveBeenCalledWith('u-1')
    expect(await screen.findByText(/fresh-999/)).toBeInTheDocument()
  })

  it('surfaces a backend error (e.g. duplicate username)', async () => {
    vi.mocked(listUsers).mockResolvedValue([])
    vi.mocked(createUser).mockRejectedValue(new Error("username 'carol' already exists"))
    renderScreen()
    await screen.findByRole('table')

    await userEvent.type(screen.getByLabelText(/username/i), 'carol')
    await userEvent.click(screen.getByRole('button', { name: /create account/i }))

    expect(await screen.findByRole('alert')).toHaveTextContent(/already exists/i)
  })

  it('will not let an admin deactivate their own account', async () => {
    vi.mocked(listUsers).mockResolvedValue([
      account({ user_id: 'u-self', username: 'root', role: 'admin' }),
    ])
    renderScreen()
    await screen.findByRole('table')

    expect(screen.getByRole('button', { name: /deactivate/i })).toBeDisabled()
  })
})
