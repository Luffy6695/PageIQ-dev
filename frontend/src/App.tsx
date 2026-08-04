import { useEffect, useState } from 'react'

import { getMe, logout } from './api'
import { AuthProvider } from './auth'
import AdminUsers from './components/AdminUsers'
import ChangePassword from './components/ChangePassword'
import Login from './components/Login'
import Home from './pages/Home'
import type { AuthUser } from './types'

type AuthStatus = 'loading' | 'anonymous' | 'authenticated'
type View = 'workbench' | 'admin'

/**
 * Auth gate (Epic M / T3): on load, ask the backend who we are. Until that
 * resolves we show a splash; with no session we show ONLY the login screen; once
 * authenticated we render the workbench inside an `AuthProvider` so role-aware
 * controls can read the current user. "No session, no page" is enforced by the
 * server (every endpoint returns 401 without a session) — this gate makes the UI
 * honour the same rule.
 */
export default function App() {
  const [status, setStatus] = useState<AuthStatus>('loading')
  const [user, setUser] = useState<AuthUser | null>(null)
  const [view, setView] = useState<View>('workbench')

  useEffect(() => {
    let cancelled = false
    getMe()
      .then((me) => {
        if (cancelled) return
        setUser(me)
        setStatus(me ? 'authenticated' : 'anonymous')
      })
      .catch(() => {
        // A network/other failure is treated as "not signed in": show login.
        if (!cancelled) setStatus('anonymous')
      })
    return () => {
      cancelled = true
    }
  }, [])

  function handleAuthenticated(me: AuthUser) {
    setUser(me)
    setStatus('authenticated')
  }

  async function handleSignOut() {
    await logout()
    setUser(null)
    setView('workbench')
    setStatus('anonymous')
  }

  const isAdmin = user?.role === 'admin'

  if (status === 'loading') {
    return (
      <div className="login-page" aria-busy="true">
        <p className="muted">Loading…</p>
      </div>
    )
  }

  if (status === 'anonymous') {
    return <Login onAuthenticated={handleAuthenticated} />
  }

  // Forced first-login change (Epic M / T4): an account created or reset with a
  // one-time password must set its own before the workbench is reachable. This is
  // the UI that consumes the `must_change_password` flag; clearing it (on success)
  // falls through to the workbench below.
  if (user?.must_change_password) {
    return (
      <ChangePassword
        username={user.username}
        required
        onChanged={setUser}
        onSignOut={handleSignOut}
      />
    )
  }

  return (
    <AuthProvider value={{ user, signOut: handleSignOut }}>
      {isAdmin && view === 'admin' ? (
        <AdminUsers onBack={() => setView('workbench')} />
      ) : (
        <Home onOpenAdmin={isAdmin ? () => setView('admin') : undefined} />
      )}
    </AuthProvider>
  )
}
