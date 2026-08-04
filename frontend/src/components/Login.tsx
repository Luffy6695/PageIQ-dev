import { useState } from 'react'

import { login } from '../api'
import type { AuthUser } from '../types'
import Brand from './Brand'
import DocSortLogo from './DocSortLogo'

interface Props {
  /** Called with the authenticated user once sign-in succeeds. */
  onAuthenticated: (user: AuthUser) => void
}

/**
 * The application's front door (Epic M / T3). Until a session exists this is the
 * ONLY screen reachable; a successful sign-in hands the authenticated user up to
 * `App`, which then renders the workbench. A failed sign-in shows the backend's
 * message (a single 401 for a bad username or password — no account enumeration).
 */
export default function Login({ onAuthenticated }: Props) {
  const [username, setUsername] = useState('')
  const [password, setPassword] = useState('')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault()
    setBusy(true)
    setError('')
    try {
      onAuthenticated(await login(username, password))
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Sign in failed')
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="login-page">
      <form className="login-card panel" onSubmit={handleSubmit} aria-label="Sign in">
        <div className="login-brand">
          <DocSortLogo />
        </div>
        <h1 className="login-title">
          <Brand prefix="Sign in to " className="brand--on-light" />
        </h1>
        <p className="login-sub">Enter your account credentials to continue.</p>

        <label className="login-field">
          <span>Username</span>
          <input
            name="username"
            autoComplete="username"
            value={username}
            onChange={(e) => setUsername(e.target.value)}
            required
            autoFocus
          />
        </label>
        <label className="login-field">
          <span>Password</span>
          <input
            name="password"
            type="password"
            autoComplete="current-password"
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            required
          />
        </label>

        {error && (
          <p className="notice" role="alert">
            {error}
          </p>
        )}

        <button type="submit" className="btn btn-primary btn-lg" disabled={busy}>
          {busy ? 'Signing in…' : 'Sign in'}
        </button>
      </form>
    </div>
  )
}
