import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi } from 'vitest'

vi.mock('../api', () => ({ login: vi.fn() }))

import { login } from '../api'
import Login from './Login'

describe('Login (Epic M / T3)', () => {
  it('signs in and hands the authenticated user to the parent', async () => {
    vi.mocked(login).mockResolvedValue({
      username: 'op',
      role: 'operator',
      must_change_password: false,
    })
    const onAuthenticated = vi.fn()
    render(<Login onAuthenticated={onAuthenticated} />)

    await userEvent.type(screen.getByLabelText(/username/i), 'op')
    await userEvent.type(screen.getByLabelText(/password/i), 'secret')
    await userEvent.click(screen.getByRole('button', { name: /sign in/i }))

    expect(login).toHaveBeenCalledWith('op', 'secret')
    await waitFor(() =>
      expect(onAuthenticated).toHaveBeenCalledWith(expect.objectContaining({ username: 'op' })),
    )
  })

  it('shows the backend error and does not authenticate on a bad sign-in', async () => {
    vi.mocked(login).mockRejectedValue(new Error('Invalid username or password.'))
    const onAuthenticated = vi.fn()
    render(<Login onAuthenticated={onAuthenticated} />)

    await userEvent.type(screen.getByLabelText(/username/i), 'ghost')
    await userEvent.type(screen.getByLabelText(/password/i), 'nope')
    await userEvent.click(screen.getByRole('button', { name: /sign in/i }))

    expect(await screen.findByRole('alert')).toHaveTextContent(/invalid username or password/i)
    expect(onAuthenticated).not.toHaveBeenCalled()
  })
})
