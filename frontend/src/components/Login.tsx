import { useState } from 'react'

import { login } from '../api'
import type { AuthUser } from '../types'
import DocSortLogo from './DocSortLogo'

interface Props {
  onAuthenticated: (user: AuthUser) => void
}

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
      <section className="login-showcase" aria-label="DocSort introduction">
        <div className="login-showcase-brand"><DocSortLogo /></div>
        <div className="login-showcase-copy">
          <h1>AI-powered document<br />classification that<br />works for you.</h1>
          <ul>
            <li><i className="bi bi-cpu" aria-hidden="true" /><span><strong>Intelligent Classification</strong>AI models that understand your documents and extract what matters.</span></li>
            <li><i className="bi bi-diagram-3" aria-hidden="true" /><span><strong>Smart Routing</strong>Automatically route to the right teams, systems, and workflows.</span></li>
            <li><i className="bi bi-shield-check" aria-hidden="true" /><span><strong>Enterprise Ready</strong>Secure, scalable, and built to meet your compliance needs.</span></li>
          </ul>
        </div>
        <div className="login-illustration" aria-hidden="true">
          <div className="document-card"><i className="bi bi-file-earmark-image" /><span>PDF</span><b /><b /><b /></div>
          <div className="document-tag tag-invoice"><i className="bi bi-file-earmark-text" /> Invoice</div>
          <div className="document-tag tag-contract"><i className="bi bi-pencil-square" /> Contract</div>
          <div className="document-tag tag-receipt"><i className="bi bi-file-earmark-text" /> Receipt</div>
          <div className="document-platform" />
        </div>
      </section>
      <div className="login-form-area">
        <form className="login-card panel" onSubmit={handleSubmit} aria-label="Sign in">
          <h1 className="login-title">Welcome back</h1>
          <p className="login-sub">Sign in to continue to <strong>DocSort</strong>.</p>
          <label className="login-field"><span>Email</span><div className="login-input"><i className="bi bi-envelope" /><input name="username" placeholder="you@company.com" autoComplete="username" value={username} onChange={(e) => setUsername(e.target.value)} required autoFocus /></div></label>
          <label className="login-field"><span>Password <em>Forgot password?</em></span><div className="login-input"><i className="bi bi-lock" /><input name="password" type="password" placeholder="••••••••••" autoComplete="current-password" value={password} onChange={(e) => setPassword(e.target.value)} required /><i className="bi bi-eye" /></div></label>
          {error && <p className="notice" role="alert">{error}</p>}
          <button type="submit" className="btn btn-primary btn-lg login-submit" disabled={busy}>{busy ? 'Signing in...' : 'Sign in'}</button>
          <div className="login-divider">or</div>
          <button type="button" className="login-sso" disabled><i className="bi bi-shield-check" /> Sign in with SSO</button>
        </form>
        <p className="login-support"><i className="bi bi-headset" /> Need help? <span>Contact support</span></p>
      </div>
    </div>
  )
}
