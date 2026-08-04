import type {
  AdminUser,
  AuditTrail,
  AuthUser,
  CredentialIssued,
  HandoffStatus,
  PackageResult,
  PageRecord,
  ReviewAction,
  Role,
  TaxonomyType,
  UploadPipelineResponse,
} from './types'
// Dev-only request logging. `loggedFetch` is a drop-in for `fetch`; in a
// production build the logging branches compile away (see lib/apiLog.ts).
import { loggedFetch, logAction } from './lib/apiLog'

const BASE = '/api'

// Every request carries the session cookie (Epic M / T3). The dev server proxies
// /api to the backend, and the backend's CORS allows credentials — so a
// credentialed request works in both the proxied and direct-origin setups.
const CREDENTIALS: RequestCredentials = 'include'

// --------------------------------------------------------------------------- //
// Ingest preview harness (upload -> preview -> confirm). Mirrors the response
// models in backend/api/app.py.
// --------------------------------------------------------------------------- //
export interface IngestPage {
  page_number: number
  preview_url: string
  text_excerpt: string
  /**
   * How the preview text was obtained: "native" = embedded text layer shown
   * verbatim; "image" = no embedded text (scan) — OCR runs when the pipeline
   * processes the page, not at upload-preview time. Optional for older uploads.
   */
  text_source?: 'native' | 'image'
}

export interface UploadResponse {
  upload_id: string
  file_name: string
  page_count: number
  preview_kind: 'image' | 'pdf'
  pages: IngestPage[]
}

// GET /preview/{id} returns the same shape that /upload does.
export type PreviewResponse = UploadResponse

export interface ConfirmResponse {
  upload_id: string
  file_name: string
  page_count: number
  saved: boolean
  message: string
}

/** Pull a human-readable message from a failed response (FastAPI `detail`). */
async function errorDetail(resp: Response, fallback: string): Promise<string> {
  try {
    const body = (await resp.json()) as { detail?: unknown }
    if (body && typeof body.detail === 'string') return body.detail
  } catch {
    /* body was not JSON */
  }
  return `${fallback} (HTTP ${resp.status})`
}

/** POST the chosen file to the backend as multipart/form-data (field `file`). */
export async function uploadDocument(file: File): Promise<UploadResponse> {
  const form = new FormData()
  form.append('file', file)
  const resp = await loggedFetch(`${BASE}/ingest/upload`, {
    method: 'POST',
    body: form,
    credentials: CREDENTIALS,
  })
  if (!resp.ok) throw new Error(await errorDetail(resp, 'Upload failed'))
  const result = (await resp.json()) as UploadResponse
  // upload_id + page count, never the file name: a scan is usually named after
  // the member or the document, so the name is identifying data.
  logAction('upload accepted', {
    upload_id: result.upload_id,
    pages: result.page_count,
    preview_kind: result.preview_kind,
  })
  return result
}

/** Fetch stored preview metadata for a previous upload. */
export async function fetchPreview(uploadId: string): Promise<PreviewResponse> {
  const resp = await loggedFetch(`${BASE}/ingest/preview/${uploadId}`, { credentials: CREDENTIALS })
  if (!resp.ok) throw new Error(await errorDetail(resp, 'Preview unavailable'))
  return (await resp.json()) as PreviewResponse
}

/** Persist the reviewer's confirmation (stub on the backend for now). */
export async function confirmUpload(uploadId: string): Promise<ConfirmResponse> {
  const resp = await loggedFetch(`${BASE}/ingest/confirm/${uploadId}`, {
    method: 'POST',
    credentials: CREDENTIALS,
  })
  if (!resp.ok) throw new Error(await errorDetail(resp, 'Confirm failed'))
  return (await resp.json()) as ConfirmResponse
}

/** URL that streams the original uploaded PDF (for embedding / download). */
export function rawUrl(uploadId: string): string {
  return `${BASE}/ingest/raw/${uploadId}`
}

/**
 * URL of the FULL-RESOLUTION rendered image for one page of an upload.
 *
 * Unlike the thumbnail endpoint the page grid uses, this renders on demand at
 * maximum quality (no downsizing) and caches server-side — the review workbench
 * must show a page the reviewer can actually read. `source_page_number` is
 * 1-based over the upload's `original.pdf`, matching this endpoint's contract.
 */
export function pageImageUrl(uploadId: string, pageNumber: number): string {
  return `${BASE}/ingest/page/${uploadId}/${pageNumber}`
}

/**
 * URL that streams one document instance as a byte-preserved standalone PDF —
 * the same bytes that document occupies in the delivery package. Used by the
 * Document view's "Download this document" button.
 */
export function documentPdfUrl(uploadId: string, instanceId: string): string {
  return `${BASE}/ingest/document/${uploadId}/${encodeURIComponent(instanceId)}`
}

/** Fetch a URL and save its bytes to disk with the given filename. */
export async function downloadUrl(url: string, filename: string): Promise<void> {
  const resp = await loggedFetch(url, { credentials: CREDENTIALS })
  if (!resp.ok) throw new Error(await errorDetail(resp, 'Download failed'))
  const blob = await resp.blob()
  const objectUrl = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = objectUrl
  a.download = filename
  document.body.appendChild(a)
  a.click()
  a.remove()
  URL.revokeObjectURL(objectUrl)
}

// --------------------------------------------------------------------------- //
// Full pipeline on an upload (G-1 demo flow) — classify, segment, tag, route,
// export + audit the uploaded PDF; returns tagged pages + artifact URLs.
//
// The run is ASYNCHRONOUS on the server: a scanned/handwritten document's OCR/ICR
// can outlast a reverse proxy's gateway timeout (the old inline request 504'd, and
// starved the worker so the concurrent /auth/me 401'd). So `runPipelineOnUpload`
// starts the run (202), polls its status until it finishes, then fetches the
// result — the same shape the UI has always consumed, so callers are unchanged.
// --------------------------------------------------------------------------- //

/** State of the asynchronous pipeline run — mirrors backend PipelineJobStatus. */
export interface PipelineJobStatus {
  upload_id: string
  status: 'queued' | 'running' | 'succeeded' | 'failed'
  started_at: string | null
  finished_at: string | null
  error: string | null
  /** Pages OCR'd/classified so far, and the total if known — drives page-wise progress. */
  pages_done: number
  pages_total: number | null
}

/** How often, and for how long, we poll the run's status before giving up. */
const PIPELINE_POLL_MS = 2000
const PIPELINE_POLL_TIMEOUT_MS = 20 * 60 * 1000 // 20 min — OCR/ICR can be slow

const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms))

/** Start the pipeline run (async); resolves to the initial job status (HTTP 202). */
async function startPipeline(uploadId: string): Promise<PipelineJobStatus> {
  const resp = await loggedFetch(`${BASE}/ingest/pipeline/${uploadId}`, {
    method: 'POST',
    credentials: CREDENTIALS,
  })
  if (!resp.ok) throw new Error(await errorDetail(resp, 'Pipeline run failed'))
  return (await resp.json()) as PipelineJobStatus
}

/** Current status of an upload's pipeline run. */
export async function fetchPipelineStatus(uploadId: string): Promise<PipelineJobStatus> {
  const resp = await loggedFetch(`${BASE}/ingest/pipeline/${uploadId}/status`, {
    credentials: CREDENTIALS,
  })
  if (!resp.ok) throw new Error(await errorDetail(resp, 'Pipeline status unavailable'))
  return (await resp.json()) as PipelineJobStatus
}

/** Tagged results of a COMPLETED pipeline run (rebuilt server-side from disk). */
export async function fetchPipelineResult(uploadId: string): Promise<UploadPipelineResponse> {
  const resp = await loggedFetch(`${BASE}/ingest/pipeline/${uploadId}/result`, {
    credentials: CREDENTIALS,
  })
  if (!resp.ok) throw new Error(await errorDetail(resp, 'Pipeline results unavailable'))
  return (await resp.json()) as UploadPipelineResponse
}

export async function runPipelineOnUpload(
  uploadId: string,
  onProgress?: (status: PipelineJobStatus) => void,
): Promise<UploadPipelineResponse> {
  onProgress?.(await startPipeline(uploadId))
  logAction('pipeline started', { upload_id: uploadId })
  const startedAt = Date.now()
  const deadline = startedAt + PIPELINE_POLL_TIMEOUT_MS
  let polls = 0
  for (;;) {
    const status = await fetchPipelineStatus(uploadId)
    polls += 1
    onProgress?.(status)
    if (status.status === 'succeeded') {
      const result = await fetchPipelineResult(uploadId)
      logAction('pipeline succeeded', {
        upload_id: uploadId,
        pages: result.pages?.length,
        polls,
        ms: Date.now() - startedAt,
      })
      return result
    }
    if (status.status === 'failed') {
      // The backend's reason, logged before it is thrown: the thrown Error becomes
      // a UI message, and without this the console shows only the HTTP 200 polls
      // that reported the failure — never why the run actually failed.
      console.error('%cpipeline failed%c', 'color:#fff;background:#b91c1c;padding:1px 6px;border-radius:3px', 'color:inherit', {
        upload_id: uploadId,
        error: status.error,
        polls,
        ms: Date.now() - startedAt,
      })
      throw new Error(status.error || 'Pipeline run failed')
    }
    if (Date.now() > deadline) {
      console.error('%cpipeline timed out%c', 'color:#fff;background:#b91c1c;padding:1px 6px;border-radius:3px', 'color:inherit', {
        upload_id: uploadId,
        polls,
        ms: Date.now() - startedAt,
        timeout_ms: PIPELINE_POLL_TIMEOUT_MS,
      })
      throw new Error('Pipeline run timed out — the document is taking too long to process.')
    }
    await sleep(PIPELINE_POLL_MS)
  }
}

/** Confirm/correct one page of an upload's run (E-1); returns the refreshed results. */
export async function reviewUploadPage(
  uploadId: string,
  action: ReviewAction,
): Promise<UploadPipelineResponse> {
  const resp = await loggedFetch(`${BASE}/ingest/review/${uploadId}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(action),
    credentials: CREDENTIALS,
  })
  if (!resp.ok) throw new Error(await errorDetail(resp, 'Review action failed'))
  return (await resp.json()) as UploadPipelineResponse
}

/**
 * Undo a prior review decision on one page (E-1 reset); returns the refreshed
 * results with the page back under review. Reverts the effect of the reviewer's
 * confirm/correct/reject — restoring the original type and routing.
 */
export async function resetUploadPageReview(
  uploadId: string,
  reset: { page_id: string; reviewer_id: string },
): Promise<UploadPipelineResponse> {
  const resp = await loggedFetch(`${BASE}/ingest/review/${uploadId}/reset`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(reset),
    credentials: CREDENTIALS,
  })
  if (!resp.ok) throw new Error(await errorDetail(resp, 'Reset failed'))
  return (await resp.json()) as UploadPipelineResponse
}

// --------------------------------------------------------------------------- //
// End-State Delivery (N-COMBINED-2): completion-view drill-down (N-5), package
// build + direct hand-off (N-6). Mirror the /api/ingest routes in app.py.
// --------------------------------------------------------------------------- //

/**
 * A document's (or page's) audit trail for the completion-view drill-down (N-5).
 * Pass a `page_id` for one page or an `instance_id` for a whole document.
 */
export async function fetchDocumentAudit(
  uploadId: string,
  selector: { page_id?: string; instance_id?: string },
): Promise<AuditTrail> {
  const params = new URLSearchParams(selector as Record<string, string>)
  const resp = await loggedFetch(`${BASE}/ingest/audit/${uploadId}?${params}`, {
    credentials: CREDENTIALS,
  })
  if (!resp.ok) throw new Error(await errorDetail(resp, 'Audit trail unavailable'))
  return (await resp.json()) as AuditTrail
}

/** Build the repository-ready delivery package for a run (N-6); returns the summary + reconciliation. */
export async function buildPackage(uploadId: string): Promise<PackageResult> {
  const resp = await loggedFetch(`${BASE}/ingest/package/${uploadId}`, {
    method: 'POST',
    credentials: CREDENTIALS,
  })
  if (!resp.ok) throw new Error(await errorDetail(resp, 'Package build failed'))
  return (await resp.json()) as PackageResult
}

/** Deliver the package to the client's ingestion (N-6); returns the delivery outcome. */
export async function runHandoff(uploadId: string): Promise<HandoffStatus> {
  const resp = await loggedFetch(`${BASE}/ingest/handoff/${uploadId}`, {
    method: 'POST',
    credentials: CREDENTIALS,
  })
  if (!resp.ok) throw new Error(await errorDetail(resp, 'Hand-off failed'))
  return (await resp.json()) as HandoffStatus
}

/** The persisted last hand-off outcome (N-6), so the panel rehydrates after a reload. */
export async function fetchHandoffStatus(uploadId: string): Promise<HandoffStatus> {
  const resp = await loggedFetch(`${BASE}/ingest/handoff/${uploadId}`, { credentials: CREDENTIALS })
  if (!resp.ok) throw new Error(await errorDetail(resp, 'Hand-off status unavailable'))
  return (await resp.json()) as HandoffStatus
}

/** The configured document types (03) — feeds the correction dropdown. */
export async function fetchTaxonomyTypes(): Promise<TaxonomyType[]> {
  const resp = await loggedFetch(`${BASE}/taxonomy/types`, { credentials: CREDENTIALS })
  if (!resp.ok) throw new Error(await errorDetail(resp, 'Taxonomy unavailable'))
  return (await resp.json()) as TaxonomyType[]
}

// --------------------------------------------------------------------------- //
// Review queue (C7) — existing scaffold endpoint.
// --------------------------------------------------------------------------- //
export async function fetchReviewQueue(): Promise<PageRecord[]> {
  const resp = await loggedFetch(`${BASE}/review/queue`, { credentials: CREDENTIALS })
  if (!resp.ok) {
    throw new Error(`Review queue unavailable (HTTP ${resp.status})`)
  }
  return (await resp.json()) as PageRecord[]
}

/**
 * The next page to review in FIFO queue order (H-1 AC7), or `null` when the
 * queue is empty (AC8). A thin adapter over `/review/queue` for a one-page-at-a-
 * time workflow; H-2 replaces the server side with priority/lock-aware ordering.
 */
export async function fetchReviewQueueNext(): Promise<PageRecord | null> {
  const resp = await loggedFetch(`${BASE}/review/queue/next`, { credentials: CREDENTIALS })
  if (!resp.ok) {
    throw new Error(`Review queue unavailable (HTTP ${resp.status})`)
  }
  return (await resp.json()) as PageRecord | null
}

// --------------------------------------------------------------------------- //
// Auth (Epic M / T3) — session login/logout + "who am I". The cookie is set by
// the backend on login and cleared on logout; identity/role are read from the
// server, never trusted from the client.
// --------------------------------------------------------------------------- //

/** The signed-in user, or `null` when there is no valid session (401). */
export async function getMe(): Promise<AuthUser | null> {
  const resp = await loggedFetch(`${BASE}/auth/me`, { credentials: CREDENTIALS })
  if (resp.status === 401) return null
  if (!resp.ok) throw new Error(await errorDetail(resp, 'Could not load the current user'))
  return (await resp.json()) as AuthUser
}

/** Sign in with a username + password; resolves to the authenticated user. */
export async function login(username: string, password: string): Promise<AuthUser> {
  const resp = await loggedFetch(`${BASE}/auth/login`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ username, password }),
    credentials: CREDENTIALS,
  })
  if (!resp.ok) throw new Error(await errorDetail(resp, 'Sign in failed'))
  const user = (await resp.json()) as AuthUser
  // Role, not username: the role is what gates the UI and is worth seeing while
  // debugging permissions. The username is the person — kept out of the console.
  logAction('signed in', { role: user.role, must_change_password: user.must_change_password })
  return user
}

/** End the current session (server-side row removed). */
export async function logout(): Promise<void> {
  await loggedFetch(`${BASE}/auth/logout`, { method: 'POST', credentials: CREDENTIALS })
}

/**
 * Change one's own password (Epic M / T4). Requires the current password — a
 * stolen session alone cannot rotate the credential — and on success the server
 * clears the `must_change_password` flag, completing the forced first-login change
 * an admin's create/reset imposes. Resolves to the refreshed user.
 */
export async function changePassword(
  currentPassword: string,
  newPassword: string,
): Promise<AuthUser> {
  const resp = await loggedFetch(`${BASE}/auth/change-password`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ current_password: currentPassword, new_password: newPassword }),
    credentials: CREDENTIALS,
  })
  if (!resp.ok) throw new Error(await errorDetail(resp, 'Change password failed'))
  return (await resp.json()) as AuthUser
}

// --------------------------------------------------------------------------- //
// Admin account lifecycle (Epic M / T4 endpoints) — Admin-only on the server.
// The UI (T5) surfaces these; `require_role(Role.ADMIN)` is the real boundary.
// --------------------------------------------------------------------------- //

/** All accounts (active and deactivated) for the admin screen. */
export async function listUsers(): Promise<AdminUser[]> {
  const resp = await loggedFetch(`${BASE}/admin/users`, { credentials: CREDENTIALS })
  if (!resp.ok) throw new Error(await errorDetail(resp, 'Could not load users'))
  return (await resp.json()) as AdminUser[]
}

/** Create an account; the response carries the one-time temporary password. */
export async function createUser(username: string, role: Role): Promise<CredentialIssued> {
  const resp = await loggedFetch(`${BASE}/admin/users`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ username, role }),
    credentials: CREDENTIALS,
  })
  if (!resp.ok) throw new Error(await errorDetail(resp, 'Create account failed'))
  return (await resp.json()) as CredentialIssued
}

/** Deactivate an account (preserves history); returns the updated account. */
export async function deactivateUser(userId: string): Promise<AdminUser> {
  const resp = await loggedFetch(`${BASE}/admin/users/${userId}/deactivate`, {
    method: 'POST',
    credentials: CREDENTIALS,
  })
  if (!resp.ok) throw new Error(await errorDetail(resp, 'Deactivate failed'))
  return (await resp.json()) as AdminUser
}

/** Reset an account's password; the response carries a new one-time password. */
export async function resetUserPassword(userId: string): Promise<CredentialIssued> {
  const resp = await loggedFetch(`${BASE}/admin/users/${userId}/reset`, {
    method: 'POST',
    credentials: CREDENTIALS,
  })
  if (!resp.ok) throw new Error(await errorDetail(resp, 'Reset failed'))
  return (await resp.json()) as CredentialIssued
}
