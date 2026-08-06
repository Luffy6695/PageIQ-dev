import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi } from 'vitest'

// Mock the API so the gate resolves deterministically and nothing hits the network.
vi.mock('./api', async (importOriginal) => {
  const actual = await importOriginal<typeof import('./api')>()
  return {
    ...actual,
    getMe: vi.fn(),
    logout: vi.fn().mockResolvedValue(undefined),
    login: vi.fn(),
    fetchTaxonomyTypes: vi.fn().mockResolvedValue([]),
    listUsers: vi.fn().mockResolvedValue([]),
  }
})

import App from './App'
import { getMe } from './api'
import type { AuthUser } from './types'

const user = (role: AuthUser['role']): AuthUser => ({
  username: `${role}-user`,
  role,
  must_change_password: false,
})

describe('App auth gate (Epic M / T3)', () => {
  it('shows only the login screen when there is no session', async () => {
    vi.mocked(getMe).mockResolvedValue(null)
    render(<App />)
    expect(await screen.findByRole('button', { name: /sign in/i })).toBeInTheDocument()
    // The workbench (upload control) is not reachable without a session.
    expect(screen.queryByRole('button', { name: /choose file/i })).toBeNull()
  })

  it('renders the workbench with the account + sign-out once authenticated', async () => {
    vi.mocked(getMe).mockResolvedValue(user('operator'))
    render(<App />)
    // The protected sign-out action is available through the account dropdown.
    expect(await screen.findByText('operator-user')).toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: /account menu for operator-user/i }))
    expect(screen.getByRole('menuitem', { name: /sign out/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /choose file/i })).toBeEnabled()
  })

  it('forces a password change before the workbench when the flag is set', async () => {
    vi.mocked(getMe).mockResolvedValue({
      username: 'new-admin',
      role: 'admin',
      must_change_password: true,
    })
    render(<App />)
    expect(
      await screen.findByRole('button', { name: /update password/i }),
    ).toBeInTheDocument()
    // The workbench (upload control) is not reachable until the change completes.
    expect(screen.queryByRole('button', { name: /choose file/i })).toBeNull()
  })

  it('disables upload for a read-only role (Auditor)', async () => {
    vi.mocked(getMe).mockResolvedValue(user('auditor'))
    render(<App />)
    expect(await screen.findByText('auditor-user')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /choose file/i })).toBeDisabled()
    expect(screen.getByText(/cannot upload documents/i)).toBeInTheDocument()
  })
})

describe('Admin user-management access (Epic M / T5)', () => {
  it('offers the Admin screen to an Admin and opens it', async () => {
    vi.mocked(getMe).mockResolvedValue(user('admin'))
    render(<App />)

    await userEvent.click(await screen.findByRole('button', { name: /account menu for admin-user/i }))
    const adminButton = await screen.findByRole('menuitem', { name: /administration/i })
    await userEvent.click(adminButton)
    expect(await screen.findByText(/user management/i)).toBeInTheDocument()
  })

  it('does not offer the Admin screen to a non-admin role', async () => {
    vi.mocked(getMe).mockResolvedValue(user('operator'))
    render(<App />)
    await screen.findByText('operator-user')
    expect(screen.queryByRole('button', { name: /^admin$/i })).toBeNull()
  })
})
