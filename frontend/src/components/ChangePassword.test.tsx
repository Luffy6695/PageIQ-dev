import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it, vi } from 'vitest'

vi.mock('../api', () => ({ changePassword: vi.fn() }))

// Clear call history between cases so the "API not called" assertions below can't
// see a call that leaked from an earlier test.
beforeEach(() => vi.clearAllMocks())

import { changePassword } from '../api'
import ChangePassword from './ChangePassword'

async function fill(current: string, next: string, confirm: string) {
  await userEvent.type(screen.getByLabelText(/current password/i), current)
  await userEvent.type(screen.getByLabelText(/^new password/i), next)
  await userEvent.type(screen.getByLabelText(/confirm new password/i), confirm)
  await userEvent.click(screen.getByRole('button', { name: /update password/i }))
}

describe('ChangePassword (Epic M / T4)', () => {
  it('changes the password and hands the refreshed user to the parent', async () => {
    vi.mocked(changePassword).mockResolvedValue({
      username: 'new-admin',
      role: 'admin',
      must_change_password: false,
    })
    const onChanged = vi.fn()
    render(<ChangePassword username="new-admin" required onChanged={onChanged} />)

    await fill('temp-one-time', 'BrandNewPass1', 'BrandNewPass1')

    expect(changePassword).toHaveBeenCalledWith('temp-one-time', 'BrandNewPass1')
    await waitFor(() =>
      expect(onChanged).toHaveBeenCalledWith(
        expect.objectContaining({ username: 'new-admin', must_change_password: false }),
      ),
    )
  })

  it('rejects a mismatched confirmation without calling the API', async () => {
    const onChanged = vi.fn()
    render(<ChangePassword username="new-admin" onChanged={onChanged} />)

    await fill('temp-one-time', 'BrandNewPass1', 'Different1')

    expect(await screen.findByRole('alert')).toHaveTextContent(/do not match/i)
    expect(changePassword).not.toHaveBeenCalled()
    expect(onChanged).not.toHaveBeenCalled()
  })

  it('rejects a new password equal to the current one without calling the API', async () => {
    const onChanged = vi.fn()
    render(<ChangePassword username="new-admin" onChanged={onChanged} />)

    await fill('same-pass', 'same-pass', 'same-pass')

    expect(await screen.findByRole('alert')).toHaveTextContent(/must differ/i)
    expect(changePassword).not.toHaveBeenCalled()
  })

  it('surfaces the backend error and does not advance', async () => {
    vi.mocked(changePassword).mockRejectedValue(new Error('Current password is incorrect.'))
    const onChanged = vi.fn()
    render(<ChangePassword username="new-admin" required onChanged={onChanged} />)

    await fill('wrong-current', 'BrandNewPass1', 'BrandNewPass1')

    expect(await screen.findByRole('alert')).toHaveTextContent(/current password is incorrect/i)
    expect(onChanged).not.toHaveBeenCalled()
  })

  it('offers a sign-out escape hatch on the forced gate', async () => {
    const onSignOut = vi.fn()
    render(<ChangePassword username="new-admin" required onChanged={vi.fn()} onSignOut={onSignOut} />)

    await userEvent.click(screen.getByRole('button', { name: /sign out instead/i }))
    expect(onSignOut).toHaveBeenCalled()
  })
})
