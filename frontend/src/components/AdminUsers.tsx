import { useEffect, useState } from 'react'

import { createUser, deactivateUser, listUsers, resetUserPassword } from '../api'
import { useAuth } from '../auth'
import type { AdminUser, CredentialIssued, Role } from '../types'
import Brand from './Brand'
import DocSortLogo from './DocSortLogo'

interface Props {
  /** Return to the workbench. */
  onBack: () => void
}

const ROLES: Role[] = ['admin', 'operator', 'reviewer', 'auditor']

/**
 * Admin account-lifecycle screen (Epic M / T5): list accounts, create one (with a
 * one-time temporary password), deactivate, and reset a password. Reachable only
 * to an Admin — `App` renders it only for `role === "admin"`, and every underlying
 * endpoint is `require_role(Role.ADMIN)` on the server (the real boundary).
 *
 * The one-time credential returned by create/reset is shown once, prominently, for
 * the admin to hand over; it is never persisted client-side.
 */
export default function AdminUsers({ onBack }: Props) {
  const { user, signOut } = useAuth()
  const [users, setUsers] = useState<AdminUser[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  // The most recently issued one-time credential (from create or reset).
  const [issued, setIssued] = useState<{ credential: CredentialIssued; action: string } | null>(
    null,
  )

  const [newUsername, setNewUsername] = useState('')
  const [newRole, setNewRole] = useState<Role>('operator')

  async function refresh() {
    setLoading(true)
    setError('')
    try {
      setUsers(await listUsers())
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not load users')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    refresh()
  }, [])

  async function handleCreate(e: React.FormEvent) {
    e.preventDefault()
    setBusy(true)
    setError('')
    try {
      const credential = await createUser(newUsername.trim(), newRole)
      setIssued({ credential, action: 'created' })
      setNewUsername('')
      setNewRole('operator')
      await refresh()
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Create account failed')
    } finally {
      setBusy(false)
    }
  }

  async function handleDeactivate(target: AdminUser) {
    setBusy(true)
    setError('')
    try {
      await deactivateUser(target.user_id)
      await refresh()
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Deactivate failed')
    } finally {
      setBusy(false)
    }
  }

  async function handleReset(target: AdminUser) {
    setBusy(true)
    setError('')
    try {
      const credential = await resetUserPassword(target.user_id)
      setIssued({ credential, action: 'reset' })
      await refresh()
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Reset failed')
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="page">
      <header className="topbar">
        <a className="topbar-brand" href="/" aria-label="DocSort">
          <DocSortLogo />
        </a>
        <div className="topbar-dev">
          {user && (
            <div className="account" aria-label="Signed-in account">
              <span className="account-name">
                {user.username}
                <span className="account-role">{user.role}</span>
              </span>
              <button type="button" className="btn btn-small" onClick={onBack}>
                <i className="bi bi-arrow-left" aria-hidden="true" /> Workbench
              </button>
              <button type="button" className="btn btn-small" onClick={signOut}>
                <i className="bi bi-box-arrow-right" aria-hidden="true" /> Sign out
              </button>
            </div>
          )}
        </div>
      </header>

      <main className="app">
        <section className="panel">
          <div className="panel-title">
            <h1>
              <Brand prefix="" className="brand--on-light" /> — User management
            </h1>
          </div>
          <p className="subtitle">
            Create, deactivate, and reset accounts. Deactivation preserves history — an
            account is disabled, never deleted.
          </p>

          {error && (
            <p className="notice" role="alert">
              {error}
            </p>
          )}

          {issued && (
            <div className="credential-banner" role="status">
              <strong>
                Account “{issued.credential.username}” {issued.action}.
              </strong>{' '}
              One-time password:{' '}
              <code className="credential-code">{issued.credential.temporary_password}</code>. Copy
              it now — it will not be shown again, and the user must change it at first sign-in.
              <button
                type="button"
                className="btn btn-small"
                onClick={() => setIssued(null)}
                aria-label="Dismiss the one-time password"
              >
                Dismiss
              </button>
            </div>
          )}

          <form className="admin-create" onSubmit={handleCreate} aria-label="Create account">
            <label className="login-field">
              <span>Username</span>
              <input
                value={newUsername}
                onChange={(e) => setNewUsername(e.target.value)}
                required
              />
            </label>
            <label className="login-field">
              <span>Role</span>
              <select value={newRole} onChange={(e) => setNewRole(e.target.value as Role)}>
                {ROLES.map((r) => (
                  <option key={r} value={r}>
                    {r}
                  </option>
                ))}
              </select>
            </label>
            <button type="submit" className="btn btn-primary" disabled={busy}>
              Create account
            </button>
          </form>
        </section>

        <section className="panel">
          <div className="panel-title">
            <h2>Accounts</h2>
          </div>
          {loading ? (
            <p className="muted">Loading…</p>
          ) : (
            <div className="results-table-wrap">
              <table className="results-table">
                <thead>
                  <tr>
                    <th>Username</th>
                    <th>Role</th>
                    <th>Status</th>
                    <th>Created</th>
                    <th>Actions</th>
                  </tr>
                </thead>
                <tbody>
                  {users.map((u) => {
                    const isSelf = u.username === user?.username
                    return (
                      <tr key={u.user_id}>
                        <td>{u.username}</td>
                        <td>{u.role}</td>
                        <td>
                          {u.is_active ? (
                            <span className="badge badge-ok">Active</span>
                          ) : (
                            <span className="badge badge-rejected">Deactivated</span>
                          )}
                          {u.must_change_password && u.is_active && (
                            <div className="reason">must change password</div>
                          )}
                        </td>
                        <td className="muted">{u.created_at.slice(0, 10)}</td>
                        <td>
                          <div className="review-buttons">
                            <button
                              type="button"
                              className="btn btn-small"
                              disabled={busy || !u.is_active}
                              onClick={() => handleReset(u)}
                              title="Issue a new one-time password"
                            >
                              Reset password
                            </button>
                            <button
                              type="button"
                              className="btn btn-small btn-danger"
                              disabled={busy || !u.is_active || isSelf}
                              onClick={() => handleDeactivate(u)}
                              title={
                                isSelf
                                  ? 'You cannot deactivate your own account'
                                  : 'Disable this account (history is preserved)'
                              }
                            >
                              Deactivate
                            </button>
                          </div>
                        </td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
          )}
        </section>
      </main>
    </div>
  )
}
