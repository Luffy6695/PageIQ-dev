/**
 * Dev-only request logging for the API client.
 *
 * Why this exists: the console previously showed *only* failures, because the
 * browser reports 4xx/5xx automatically and nothing logged the successes. That
 * makes the console misleading — a working request is invisible, so a developer
 * cannot see the sequence of calls that led to a failure, only the failure.
 *
 * What it deliberately does NOT log: request and response BODIES. This app moves
 * scanned member records — names, dates of birth, document contents. Logging a
 * body would print that into the browser console, where it survives in
 * screenshots, screen shares, and support tickets. The backend already enforces
 * this discipline with a PII-safe field allowlist (backend/observability/redact.py);
 * bypassing it on the client would defeat it. Method, path, status, and duration
 * are enough to see the flow and locate a failure.
 *
 * Stripped from production builds: every call site is behind `import.meta.env.DEV`,
 * which Vite statically replaces with `false` for `npm run build`, so the bundler
 * removes these branches entirely. No logging ships to the deployed UI.
 */

/** Header the backend stamps on every response (see backend/api/middleware.py). */
const CORRELATION_HEADER = 'x-correlation-id'

/** True only in a dev server build; Vite compiles this to a constant. */
export const API_LOG_ENABLED = import.meta.env.DEV

/** Milliseconds above which a request is called out as slow rather than normal. */
const SLOW_MS = 1000

const BADGE = 'color:#fff;padding:1px 6px;border-radius:3px;font-weight:600'
const STYLE_BADGE_OK = `${BADGE};background:#15803d` // 2xx/3xx — green
const STYLE_BADGE_INFO = `${BADGE};background:#2563eb` // expected 401 — blue
const STYLE_BADGE_WARN = `${BADGE};background:#b45309` // 4xx — amber
const STYLE_BADGE_ERR = `${BADGE};background:#b91c1c` // 5xx / no response — red
const STYLE_DIM = 'color:#6b7280;background:transparent;font-weight:400'
const STYLE_RESET = 'color:inherit;background:transparent;font-weight:400'

/** Short reason text so a bare number is never the only explanation. */
function statusText(status: number): string {
  const known: Record<number, string> = {
    0: 'NO RESPONSE',
    200: 'OK',
    201: 'Created',
    204: 'No Content',
    400: 'Bad Request',
    401: 'Unauthorized',
    403: 'Forbidden',
    404: 'Not Found',
    409: 'Conflict',
    422: 'Validation Error',
    429: 'Too Many Requests',
    500: 'Internal Server Error',
    502: 'Bad Gateway',
    503: 'Service Unavailable',
    504: 'Gateway Timeout',
  }
  return known[status] ?? (status >= 500 ? 'Server Error' : status >= 400 ? 'Client Error' : 'OK')
}

/**
 * Log one completed request.
 *
 * `status` 0 means the request never got a response at all (network failure, the
 * dev server down, CORS refusing it) — worth distinguishing from an HTTP error,
 * because the causes are completely different.
 */
export function logApi(
  method: string,
  path: string,
  status: number,
  startedAt: number,
  correlationId: string | null,
): void {
  if (!API_LOG_ENABLED) return

  const ms = Math.round(performance.now() - startedAt)

  // 401 on /auth/me is the app asking "is anyone signed in?" before the login
  // screen renders. It is the expected answer, not a fault, so it must not be
  // logged as an error — that is exactly the false alarm this module fixes.
  const expected401 = status === 401 && path.includes('/auth/me')

  const style =
    status === 0 || status >= 500
      ? STYLE_BADGE_ERR
      : expected401
        ? STYLE_BADGE_INFO
        : status >= 400
          ? STYLE_BADGE_WARN
          : STYLE_BADGE_OK

  // The status code leads the line, in the badge itself. Putting it inside a
  // trailing object made Chrome collapse it to `{status: 200, …}`, so the number
  // — the first thing you scan a request log for — had to be expanded to be read.
  // A slow marker beats a bare duration: it turns "is 1400ms bad?" into a signal
  // you can scan for without knowing each endpoint's normal latency.
  const slow = ms > SLOW_MS ? ' ⚠ SLOW' : ''
  const head = `%c ${status || '---'} %c ${method.toUpperCase()} ${path} %c${ms}ms${slow}`
  const tail = expected401 ? ' (no session yet — expected)' : ''
  const args: unknown[] = [head + tail, style, STYLE_RESET, STYLE_DIM]

  // Correlation id last, and only when present: it is what ties this line to the
  // backend log entry for the same request (grep the server log for the id).
  if (correlationId) args.push(`\n         ↳ ${statusText(status)} · ${correlationId}`)
  else args.push(`\n         ↳ ${statusText(status)}`)

  // console.log, NOT console.debug, for the success case. Chrome's console hides
  // debug-level messages unless "Verbose" is ticked in the log-level filter, which
  // is off by default — so every 2xx was being written and then filtered out,
  // leaving a console that showed only failures. That is the exact problem this
  // module exists to fix, so it must not depend on a DevTools setting being changed.
  if (status === 0 || status >= 500) console.error(...args)
  else if (status >= 400 && !expected401) console.warn(...args)
  else console.log(...args)
}

/**
 * `fetch` with dev logging. Drop-in replacement — same signature, same return.
 *
 * Wrapping in one place means all ~24 call sites in api.ts are instrumented
 * without touching any of them, and there is a single place to change the policy
 * on what gets logged.
 */
export async function loggedFetch(
  input: string,
  init?: RequestInit,
): Promise<Response> {
  if (!API_LOG_ENABLED) return fetch(input, init)

  const method = init?.method ?? 'GET'
  const startedAt = performance.now()
  try {
    const resp = await fetch(input, init)
    logApi(method, input, resp.status, startedAt, resp.headers.get(CORRELATION_HEADER))
    return resp
  } catch (err) {
    // status 0: the request never reached a response.
    logApi(method, input, 0, startedAt, null)
    throw err
  }
}

/**
 * Log a completed user-facing action (sign-in, upload, run finished).
 *
 * Separate from `logApi` on purpose: one action is often several requests, and
 * "upload succeeded" is the line a developer scans for. Fields must stay
 * non-identifying — counts, ids, and statuses, never file names or page text.
 */
export function logAction(action: string, fields?: Record<string, unknown>): void {
  if (!API_LOG_ENABLED) return
  console.info(
    `%c✓ ${action}%c`,
    'color:#fff;background:#15803d;padding:1px 6px;border-radius:3px',
    STYLE_RESET,
    fields ?? '',
  )
}
