import { createContext, useContext } from 'react'

import type { AuthUser } from './types'

/**
 * Auth context (Epic M / T3): the signed-in user, shared so nested controls can
 * render role-aware (cosmetic) UI without prop-drilling. `signOut` ends the
 * session and returns the app to the login screen.
 *
 * The default value is intentionally permissive (`user: null`): a component
 * rendered outside an `AuthProvider` — e.g. in a unit test — behaves as it did
 * before auth existed (all controls enabled). In the real app, `App` always wraps
 * the tree in a provider with the authenticated user, so the capability helpers
 * below take effect.
 */
export interface AuthState {
  user: AuthUser | null
  signOut: () => void
}

const AuthContext = createContext<AuthState>({ user: null, signOut: () => {} })

export const AuthProvider = AuthContext.Provider

export function useAuth(): AuthState {
  return useContext(AuthContext)
}

// --------------------------------------------------------------------------- //
// Capability helpers (permission matrix §4). SERVER-SIDE `require_role` is the
// real boundary; these only decide what the UI shows/enables. A `null` user
// (no provider) is treated permissively so standalone component tests are
// unaffected.
// --------------------------------------------------------------------------- //

/** Operators (and Admins) upload blobs and run the pipeline. */
export function canUpload(user: AuthUser | null): boolean {
  return user === null || user.role === 'admin' || user.role === 'operator'
}

/** Reviewers (and Admins) work the review queue: confirm/correct/reject/reset. */
export function canReview(user: AuthUser | null): boolean {
  return user === null || user.role === 'admin' || user.role === 'reviewer'
}

/** The reviewer label shown in the results panel (identity is session-derived). */
export function actorName(user: AuthUser | null): string {
  return user?.username ?? 'demo.reviewer'
}
