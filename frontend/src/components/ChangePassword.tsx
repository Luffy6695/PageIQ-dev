import { useState } from 'react'

import { changePassword } from '../api'
import type { AuthUser } from '../types'
import DocSortLogo from './DocSortLogo'

interface Props {
  /** The signed-in account whose password is being changed (shown for context and
   * offered to the browser's password manager as the associated username). */
  username: string
  /**
   * True when the account was created or reset with a one-time password and MUST
   * change it before continuing (App renders this as a hard gate over the
   * workbench). Only changes the copy — the server enforces the flag either way.
   */
  required?: boolean
  /** Called with the refreshed user (`must_change_password` cleared) on success. */
  onChanged: (user: AuthUser) => void
  /** Escape hatch on the forced gate: sign out instead of changing right now. */
  onSignOut?: () => void
}

/**
 * Self-service password change (Epic M / T4). Completes the forced first-login
 * change an admin's create/reset imposes: the backend issues a one-time password
 * with `must_change_password=true`, and this is the only screen that clears it.
 *
 * The three client-side checks below mirror the server's rules only to give an
 * immediate message; `POST /api/auth/change-password` re-verifies all of them
 * (current password correct, new non-empty and different) and is the real boundary.
 */
export default function ChangePassword({ username, required = false, onChanged, onSignOut }: Props) {
  const [currentPassword, setCurrentPassword] = useState('')
  const [newPassword, setNewPassword] = useState('')
  const [confirmPassword, setConfirmPassword] = useState('')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault()
    if (newPassword !== confirmPassword) {
      setError('The new password and its confirmation do not match.')
      return
    }
    if (newPassword === currentPassword) {
      setError('New password must differ from the current password.')
      return
    }
    setBusy(true)
    setError('')
    try {
      onChanged(await changePassword(currentPassword, newPassword))
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Change password failed')
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="login-page">
      <form className="login-card panel" onSubmit={handleSubmit} aria-label="Change password">
        <div className="login-brand">
          <DocSortLogo />
        </div>
        <h1 className="login-title">Change your password</h1>
        <p className="login-sub">
          {required
            ? `Your account "${username}" was created with a temporary password. Choose a new password to continue.`
            : `Update the password for "${username}".`}
        </p>

        {/* Hidden username so password managers associate the new credential. */}
        <input type="text" name="username" autoComplete="username" value={username} readOnly hidden />

        <label className="login-field">
          <span>Current password</span>
          <input
            name="current-password"
            type="password"
            autoComplete="current-password"
            value={currentPassword}
            onChange={(e) => setCurrentPassword(e.target.value)}
            required
            autoFocus
          />
        </label>
        <label className="login-field">
          <span>New password</span>
          <input
            name="new-password"
            type="password"
            autoComplete="new-password"
            value={newPassword}
            onChange={(e) => setNewPassword(e.target.value)}
            required
          />
        </label>
        <label className="login-field">
          <span>Confirm new password</span>
          <input
            name="confirm-password"
            type="password"
            autoComplete="new-password"
            value={confirmPassword}
            onChange={(e) => setConfirmPassword(e.target.value)}
            required
          />
        </label>

        {error && (
          <p className="notice" role="alert">
            {error}
          </p>
        )}

        <button type="submit" className="btn btn-primary btn-lg" disabled={busy}>
          {busy ? 'Updating…' : 'Update password'}
        </button>

        {onSignOut && (
          <button type="button" className="btn btn-outline" onClick={onSignOut} disabled={busy}>
            Sign out instead
          </button>
        )}
      </form>
    </div>
  )
}
