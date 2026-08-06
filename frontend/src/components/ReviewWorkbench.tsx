import { useCallback, useEffect, useMemo, useRef, useState } from 'react'

import {
  fetchTaxonomyTypes,
  pageImageUrl,
  resetUploadPageReview,
  reviewUploadPage,
} from '../api'
import { actorName, canReview, useAuth } from '../auth'
import type { PageRecord, TaxonomyType, UploadPipelineResponse } from '../types'
import TaxonomyPicker from './TaxonomyPicker'

interface Props {
  result: UploadPipelineResponse
  onUpdated: (updated: UploadPipelineResponse) => void
  /**
   * When set, the workbench shows this EXACT page (by page id) instead of the
   * front of the needs-review queue — the hand-off target when a reviewer clicks
   * "Review Page" on any results row. A focused page that is already decided
   * (auto-approved / reviewed / rejected / skipped) is shown read-only with a
   * Reset control; a needs-review focused page gets the full decision controls.
   * Cleared (via `onClearFocus`) once the reviewer acts, so the queue resumes.
   */
  focusedPageId?: string | null
  /** Clear the focused page so the workbench falls back to the pending queue. */
  onClearFocus?: () => void
  /**
   * Focus a specific page by id — the reuse point for Prev/Next page navigation.
   * The workbench computes the adjacent page and asks the parent to focus it, so
   * the same `focusedPageId` plumbing that "Review Page" uses drives paging too
   * (no separate page-switching state to keep in sync).
   */
  onNavigatePage?: (pageId: string) => void
}

/** A review decision as the backend understands it. */
type ReviewVerb = 'confirm' | 'correct' | 'reject' | 'skip'

function pct(confidence: number): string {
  return `${Math.round(confidence * 100)}%`
}

function pageIdOf(page: PageRecord): string {
  return `${page.source_file_id}#p${page.source_page_number}`
}

/**
 * Semantic confidence tier for the prediction — surfaced as a status chip so a
 * reviewer sees at a glance how much to trust the model (enterprise apps expose
 * status, not just a raw number). Thresholds are display-only and intentionally
 * coarse; routing thresholds live server-side.
 */
function confidenceTier(confidence: number): { label: string; tone: 'high' | 'medium' | 'low' } {
  if (confidence >= 0.85) return { label: 'High confidence', tone: 'high' }
  if (confidence >= 0.6) return { label: 'Medium confidence', tone: 'medium' }
  return { label: 'Low confidence', tone: 'low' }
}

/** Human label for a page's already-decided disposition (for the read-only card). */
function decidedLabel(status: PageRecord['review_status']): string {
  switch (status) {
    case 'auto_approved':
      return 'auto-approved'
    case 'reviewed':
      return 'reviewed'
    case 'rejected':
      return 'rejected'
    case 'skipped':
      return 'skipped'
    default:
      return status
  }
}

/** Turn a snake_case reason/signal into a human Title Case label. */
function titleCase(value: string): string {
  return value
    .split('_')
    .map((w) => (w ? w[0].toUpperCase() + w.slice(1) : w))
    .join(' ')
}

/** Does a keyboard event originate from an element that owns Enter/typing itself? */
function isInteractiveTarget(target: EventTarget | null): boolean {
  const el = target as HTMLElement | null
  if (!el) return false
  if (el.isContentEditable) return true
  return ['INPUT', 'SELECT', 'TEXTAREA', 'BUTTON', 'A'].includes(el.tagName)
}

/**
 * H-1 Review Workbench — the focused, page-at-a-time review surface (AC1/AC7/AC8).
 *
 * Renders ONE flagged page at a time as a split panel: the source-page image on
 * the left, the prediction panel (type, family, confidence, up to 5 alternatives)
 * and the confirm/correct/skip controls on the right — the layout the story calls
 * for ("image left, prediction right"). Each decision auto-advances to the next
 * `needs_review` page without a full reload (AC7); when none remain it shows a
 * clear "No more pages to review" message (AC8).
 *
 * It shares the batch table's backend contract (`reviewUploadPage`) so a decision
 * here updates the same run the results table shows. Identity is session-derived
 * (Epic M): the server records the signed-in reviewer regardless of the body.
 * Skip is client-only (AC4): it defers the page locally without touching the
 * record, so the page stays in the queue for later.
 *
 * Accessibility: the error is an `alert`, the progress a `progressbar`, and every
 * auto-advance / completion is announced through a polite live region. Focus moves
 * to the page heading on advance so keyboard and screen-reader users keep their
 * place. Keyboard shortcuts never hijack a focused control (they bail on any
 * interactive target) and ignore auto-repeat so a held key can't blow through the
 * queue.
 */
export default function ReviewWorkbench({
  result,
  onUpdated,
  focusedPageId = null,
  onClearFocus,
  onNavigatePage,
}: Props) {
  const { user } = useAuth()
  const reviewerId = actorName(user)
  const reviewAllowed = canReview(user)

  const [types, setTypes] = useState<TaxonomyType[]>([])
  // The reviewer's staged correction for the current page (by page id).
  const [selection, setSelection] = useState<Record<string, string>>({})
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  // Per-page image lifecycle, keyed by page id so it resets cleanly on advance.
  const [imageState, setImageState] = useState<Record<string, 'loading' | 'ready' | 'error'>>({})
  // Per-page reload counter: bumped on Reset so the source image is genuinely
  // re-fetched (cache-busted) and re-mounted, instead of reusing the cached — and
  // possibly errored — image from before the page was rejected/skipped.
  const [reloadNonce, setReloadNonce] = useState<Record<string, number>>({})
  // Reject is a terminal action, so it is two-step: the first Reject (button or the
  // `R` shortcut) ARMS a confirmation; only a confirm actually rejects. A stray key
  // can't refuse a page. Holds the armed page id, or null when disarmed.
  const [rejectArmedFor, setRejectArmedFor] = useState<string | null>(null)
  // The reviewer chose "Done for now" at the end-of-first-pass skipped prompt, so
  // it stays dismissed (plain done state) until a fresh skip re-arms it.
  const [skippedDismissed, setSkippedDismissed] = useState(false)

  // The pending queue for this run, in page order. A skip is now a persisted
  // decision (status becomes 'skipped'), so a skipped page simply leaves
  // 'needs_review' and drops out of the queue here — no local tracking needed.
  const pending = useMemo(
    () => result.pages.filter((p) => p.review_status === 'needs_review'),
    [result.pages],
  )
  // Progress counts every page this run flagged for review — pending plus those
  // already dispositioned (reviewed / rejected / skipped) — so the total is stable
  // as the reviewer works and doesn't shrink under them.
  const flagged = useMemo(
    () =>
      result.pages.filter((p) =>
        ['needs_review', 'reviewed', 'rejected', 'skipped'].includes(p.review_status),
      ),
    [result.pages],
  )
  const skippedCount = useMemo(
    () => result.pages.filter((p) => p.review_status === 'skipped').length,
    [result.pages],
  )
  const total = flagged.length

  // The page the reviewer explicitly navigated to via "Review Page" (any status),
  // if it still exists in the run. Takes precedence over the queue front.
  const focused = useMemo(
    () => (focusedPageId ? result.pages.find((p) => pageIdOf(p) === focusedPageId) ?? null : null),
    [focusedPageId, result.pages],
  )
  // The page actually shown: the focused one when navigated to, else the front of
  // the needs-review queue (the original auto-advance behaviour).
  const queueFront = pending[0] ?? null
  const current = focused ?? queueFront
  const currentId = current ? pageIdOf(current) : null
  // A focused page that is already decided is shown read-only (undo via Reset);
  // only a needs-review page offers the confirm / correct / skip / reject controls.
  const editable = current != null && current.review_status === 'needs_review'
  const reviewedCount = total - pending.length

  // Every page of the document, in source-page order — the set Prev/Next walk so a
  // reviewer can page through the whole document (any status) without leaving the
  // workbench. Sorted defensively; the backend already emits them in order.
  const orderedPages = useMemo(
    () => [...result.pages].sort((a, b) => a.source_page_number - b.source_page_number),
    [result.pages],
  )
  const currentIndex = currentId
    ? orderedPages.findIndex((p) => pageIdOf(p) === currentId)
    : -1
  const prevPage = currentIndex > 0 ? orderedPages[currentIndex - 1] : null
  const nextPage =
    currentIndex >= 0 && currentIndex < orderedPages.length - 1
      ? orderedPages[currentIndex + 1]
      : null

  /**
   * Page to a document neighbour (Prev/Next). Reuses the focus plumbing: it just
   * points `focusedPageId` at the adjacent page, so the same render path that
   * "Review Page" uses shows it — decided pages read-only with Reset, needs-review
   * pages with the full controls. Staged corrections survive because `selection`
   * is keyed by page id, so navigating away and back keeps an unsaved edit.
   */
  function goToPage(page: PageRecord | null) {
    // Ignore paging while a decision is in flight — the buttons are disabled on
    // `busy`, this guards the same-frame click before that disable takes effect.
    if (!page || !onNavigatePage || busy) return
    onNavigatePage(pageIdOf(page))
  }

  // Load the taxonomy once for the free-pick dropdown (AC5).
  useEffect(() => {
    fetchTaxonomyTypes().then(setTypes).catch(() => setTypes([]))
  }, [])

  // ------------------------------------------------------------------ focus / announce
  const headingRef = useRef<HTMLHeadingElement>(null)
  const [announcement, setAnnouncement] = useState('')
  // Skip the focus-move on the very first render (mount), so we don't yank focus
  // to the workbench when the page first loads — only on a genuine advance.
  const mountedRef = useRef(false)

  // On advance (the current page changes), move focus to the page heading and
  // announce the new position so keyboard / screen-reader users keep their place.
  useEffect(() => {
    // A pending reject confirmation never carries across an advance.
    setRejectArmedFor(null)
    if (!mountedRef.current) {
      mountedRef.current = true
      return
    }
    if (current) {
      headingRef.current?.focus()
      // Announce the document position (matches the visible pager), so it's correct
      // for any page the reviewer navigates to — including auto-approved pages that
      // aren't in the flagged review set.
      setAnnouncement(
        `Page ${currentIndex + 1} of ${orderedPages.length}. ` +
          `Predicted ${current.document_type}, ` +
          `confidence ${pct(current.classification_confidence)}.`,
      )
    } else if (skippedCount > 0 && !skippedDismissed) {
      // First pass done, skipped pages remain: prompt to review them (manual).
      setAnnouncement(
        `First pass complete. ${skippedCount} skipped ` +
          `page${skippedCount === 1 ? '' : 's'} to review — use "Review skipped pages".`,
      )
    } else {
      setAnnouncement('No more pages to review.')
    }
    // Announce on page-id change (advance), not on every render.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [currentId])

  // ------------------------------------------------------------------ actions
  // A ref mirror of the live inputs the keyboard handler needs, so the document
  // listener is bound ONCE yet always acts on current state — no stale closures,
  // no rebinding churn.
  const submitRef = useRef<{
    review: (page: PageRecord, action: ReviewVerb) => void
    skip: (page: PageRecord | null) => void
    armReject: (page: PageRecord | null) => void
    confirmReject: (page: PageRecord) => void
    cancelReject: () => void
    rejectArmed: boolean
    current: PageRecord | null
    canAct: boolean
  }>()

  const review = useCallback(
    async (page: PageRecord, action: ReviewVerb) => {
      setBusy(true)
      setError(null)
      try {
        const updated = await reviewUploadPage(result.upload_id, {
          page_id: pageIdOf(page),
          action,
          reviewer_id: reviewerId.trim() || 'demo.reviewer',
          corrected_type: action === 'correct' ? selection[pageIdOf(page)] : null,
        })
        // Deciding the page ends the navigation intent: drop the focus so the
        // workbench resumes the pending queue and auto-advances (AC7) rather than
        // holding the now-decided page.
        onClearFocus?.()
        onUpdated(updated) // the record leaves needs_review -> the next page becomes current (AC7)
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Review action failed')
      } finally {
        setBusy(false)
      }
    },
    [result.upload_id, reviewerId, selection, onUpdated, onClearFocus],
  )

  /**
   * Undo the decision on a decided page the reviewer navigated to (Reset). Returns
   * it to needs_review with its original prediction; the same page then becomes
   * editable in place (its full controls appear), so the reviewer can re-decide it
   * without leaving the workbench.
   */
  const resetCurrent = useCallback(
    async (page: PageRecord) => {
      setBusy(true)
      setError(null)
      try {
        const updated = await resetUploadPageReview(result.upload_id, {
          page_id: pageIdOf(page),
          reviewer_id: reviewerId.trim() || 'demo.reviewer',
        })
        // Re-fetch the source image for this page: clear its cached load status and
        // bump its reload nonce so the <img> re-mounts and hits the network again.
        // Without this a page whose image errored (or was cached) before it was
        // rejected would keep showing the stale/"unavailable" image after reset.
        const pid = pageIdOf(page)
        setImageState((s) => {
          const next = { ...s }
          delete next[pid]
          return next
        })
        setReloadNonce((n) => ({ ...n, [pid]: (n[pid] ?? 0) + 1 }))
        onUpdated(updated)
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Reset failed')
      } finally {
        setBusy(false)
      }
    },
    [result.upload_id, reviewerId, onUpdated],
  )

  /** Apply the review field: confirm if unchanged, else correct to the chosen type (AC2/AC3). */
  const applyReview = useCallback(
    (page: PageRecord) => {
      const chosen = selection[pageIdOf(page)] ?? page.document_type
      review(page, chosen === page.document_type ? 'confirm' : 'correct')
    },
    [selection, review],
  )

  /**
   * Bring skipped pages back for review, ONE AT A TIME (end-of-first-pass
   * loop-back). Triggered by the "Review skipped pages" button — never
   * automatically. Reopens only the FIRST still-skipped page (reset to
   * needs_review) so the reviewer sees exactly one skipped page, in original
   * order — never mixed with the already-decided ones. After they disposition it
   * the main queue empties again and the prompt reappears with the remaining
   * skipped count, so they click through the skipped set one by one. Only
   * 'skipped' pages are ever reopened; reviewed/rejected pages are untouched.
   */
  const reviewSkipped = useCallback(async () => {
    const next = result.pages.find((p) => p.review_status === 'skipped')
    if (!next) return
    setBusy(true)
    setError(null)
    try {
      const latest = await resetUploadPageReview(result.upload_id, {
        page_id: pageIdOf(next),
        reviewer_id: reviewerId.trim() || 'demo.reviewer',
      })
      onUpdated(latest) // the reopened page becomes the current page to review
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not reopen the skipped page')
    } finally {
      setBusy(false)
    }
  }, [result.pages, result.upload_id, reviewerId, onUpdated])

  /**
   * Skip (H-1): defer this page. Now a persisted decision — the record's status
   * becomes 'skipped' (prediction untouched) and it is audited, so the skip shows
   * in the output and survives a reload. The page drops out of the queue; it can
   * be brought back with Reset from the Pipeline Results table.
   */
  const skip = useCallback(
    (page: PageRecord | null) => {
      if (!page) return
      // A fresh skip re-arms the end-of-pass prompt even if it was dismissed.
      setSkippedDismissed(false)
      review(page, 'skip')
    },
    [review],
  )

  // Reject is two-step (destructive-action guard). Arm shows the confirmation;
  // confirm performs the reject; cancel dismisses it.
  const armReject = useCallback((page: PageRecord | null) => {
    if (page) setRejectArmedFor(pageIdOf(page))
  }, [])
  const cancelReject = useCallback(() => setRejectArmedFor(null), [])
  const confirmReject = useCallback(
    (page: PageRecord) => {
      setRejectArmedFor(null)
      review(page, 'reject')
    },
    [review],
  )

  const rejectArmed = current != null && rejectArmedFor === currentId

  submitRef.current = {
    review,
    skip,
    armReject,
    confirmReject,
    cancelReject,
    rejectArmed,
    current,
    // Shortcuts act only on an editable (needs-review) page; a decided page the
    // reviewer navigated to is read-only, so Enter/Y/S/R must not fire.
    canAct: !busy && reviewAllowed && editable,
  }

  // Keyboard shortcuts (AC2/AC4): Enter or Y applies, S skips. Bound once to the
  // document via a ref so it never goes stale. Bails when: a key repeats (held key
  // must not blow through the queue), a modifier is held, the event comes from an
  // interactive control (so Enter activates the focused button normally rather than
  // being hijacked into Apply), a call is in flight, the role can't review, or
  // there is no current page.
  useEffect(() => {
    function onKey(e: KeyboardEvent) {
      if (e.repeat || e.ctrlKey || e.metaKey || e.altKey) return
      if (isInteractiveTarget(e.target)) return
      const ctx = submitRef.current
      if (!ctx || !ctx.current) return
      const key = e.key.toLowerCase()
      // Escape always cancels an armed reject, even mid-flight, so a reviewer can
      // always back out.
      if (e.key === 'Escape' && ctx.rejectArmed) {
        e.preventDefault()
        ctx.cancelReject()
        return
      }
      if (!ctx.canAct) return
      // While a reject is armed, R (or Enter) confirms it and every other shortcut
      // is suspended — the reviewer must resolve the confirmation first.
      if (ctx.rejectArmed) {
        if (key === 'r' || e.key === 'Enter') {
          e.preventDefault()
          ctx.confirmReject(ctx.current)
        }
        return
      }
      if (e.key === 'Enter' || key === 'y') {
        e.preventDefault()
        ctx.review(ctx.current, applyVerb(ctx.current))
      } else if (key === 's') {
        e.preventDefault()
        ctx.skip(ctx.current)
      } else if (key === 'r') {
        // First R arms the confirmation (destructive-action guard); it does not
        // reject on its own.
        e.preventDefault()
        ctx.armReject(ctx.current)
      }
    }
    // Resolve Apply -> confirm/correct against the freshest selection at press time.
    function applyVerb(page: PageRecord): ReviewVerb {
      const chosen = selectionRef.current[pageIdOf(page)] ?? page.document_type
      return chosen === page.document_type ? 'confirm' : 'correct'
    }
    document.addEventListener('keydown', onKey)
    return () => document.removeEventListener('keydown', onKey)
  }, [])

  // The keyboard path reads selection through a ref so it stays bound-once.
  const selectionRef = useRef(selection)
  selectionRef.current = selection

  // ------------------------------------------------------------------ image helpers
  const imgStatus = currentId ? imageState[currentId] : undefined
  // The source-page URL, cache-busted after a Reset (nonce > 0) so the browser
  // re-fetches rather than serving the pre-reset (possibly errored) cached image.
  const imageSrc = current
    ? (() => {
        const base = pageImageUrl(result.upload_id, current.source_page_number)
        const n = currentId ? reloadNonce[currentId] ?? 0 : 0
        return n > 0 ? `${base}?reload=${n}` : base
      })()
    : ''
  const markImage = useCallback((id: string, state: 'loading' | 'ready' | 'error') => {
    setImageState((s) => (s[id] === state ? s : { ...s, [id]: state }))
  }, [])

  // Mark the current image as loading as soon as it becomes current (before onLoad),
  // so the skeleton shows immediately on advance rather than a blank gap.
  useEffect(() => {
    if (currentId && imageState[currentId] === undefined) markImage(currentId, 'loading')
  }, [currentId, imageState, markImage])

  const progressLabel = `${reviewedCount} of ${total} reviewed${
    skippedCount > 0 ? ` · ${skippedCount} skipped` : ''
  }`

  return (
    <section id="workbench" className="workbench panel" aria-labelledby="workbench-title">
      <header className="workbench-toolbar">
        <div className="workbench-toolbar-lead">
          <span className="workbench-icon" aria-hidden="true">
            <i className="bi bi-clipboard2-check" />
          </span>
          <div>
            <h2 id="workbench-title">Review workbench</h2>
            <p className="workbench-tagline">
              Validate each flagged page against its source, then confirm, correct, or skip.
            </p>
          </div>
        </div>
        <div className="workbench-toolbar-meta">
          <span
            className={`workbench-queue-pill${pending.length === 0 ? ' is-clear' : ''}`}
            title="Pages still awaiting your review in this run"
          >
            <i className="bi bi-inboxes" aria-hidden="true" />
            {pending.length} pending
          </span>
          <span
            className="workbench-actor"
            title="Actions are recorded against your signed-in account"
          >
            <i className="bi bi-person-badge" aria-hidden="true" /> {reviewerId}
          </span>
        </div>
      </header>

      {/* Polite live region: announces each advance and the done state to AT users
          without stealing focus. Visually hidden; screen-reader only. */}
      <p className="sr-only" role="status" aria-live="polite">
        {announcement}
      </p>

      {/* Progress: reviewed / total flagged for this run (AC — H-2 progress, done
          here so the workbench shows burn-down). Real progressbar semantics. */}
      {total > 0 && (
        <div className="workbench-progress">
          <div
            className="workbench-progress-bar"
            role="progressbar"
            aria-valuenow={reviewedCount}
            aria-valuemin={0}
            aria-valuemax={total}
            aria-valuetext={progressLabel}
          >
            <div
              className="workbench-progress-fill"
              style={{ width: total ? `${Math.round((reviewedCount / total) * 100)}%` : '0%' }}
            />
          </div>
          <span className="muted">{progressLabel}</span>
        </div>
      )}

      {error && (
        <p className="notice" role="alert">
          {error}
        </p>
      )}

      {current ? (
        <div className="workbench-split" aria-busy={busy}>
          <aside className="review-queue-panel" aria-label="Review queue">
            <div className="review-queue-head">
              <strong>Review Queue</strong>
              <span>{pending.length}</span>
            </div>
            <p className="review-queue-progress">{reviewedCount} of {total} flagged pages resolved</p>
            <div className="review-queue-list">
              {orderedPages.map((page) => {
                const id = pageIdOf(page)
                const active = id === currentId
                const status = page.review_status === 'needs_review' ? 'In Review' : decidedLabel(page.review_status)
                return (
                  <button
                    type="button"
                    key={id}
                    className={`review-queue-item${active ? ' is-active' : ''}`}
                    onClick={() => goToPage(page)}
                    disabled={busy}
                    aria-current={active ? 'page' : undefined}
                  >
                    <i className="bi bi-file-earmark-text" aria-hidden="true" />
                    <span><strong>{page.source_file_name}</strong><small>Page {page.source_page_number}</small></span>
                    <em>{status}</em>
                  </button>
                )
              })}
            </div>
          </aside>
          {/* Left: the source page image the reviewer validates against (AC1). */}
          <div className="workbench-image">
            <div className="workbench-image-head">
              <h3 className="workbench-page-title" ref={headingRef} tabIndex={-1}>
                Source page {current.source_page_number}
              </h3>
              <span className="muted">{current.source_file_name}</span>
            </div>
            {imgStatus === 'error' ? (
              <p className="notice page-preview-error" role="status">
                Image unavailable for page {current.source_page_number}. The source file
                may be missing or could not be rendered.
              </p>
            ) : (
              <div className="workbench-image-frame" data-loading={imgStatus !== 'ready'}>
                {imgStatus !== 'ready' && (
                  <div className="workbench-image-loading" aria-hidden="true">
                    <span className="spinner" />
                    <span className="muted">Rendering page…</span>
                  </div>
                )}
                {/* The image stays in the accessibility tree while loading (its alt
                    text is available to AT); the skeleton overlays it visually and
                    the img fades in once decoded, so there's no blank flash or CLS. */}
                <img
                  // Include the reload nonce so a Reset re-mounts the element and a
                  // cache-busted URL forces a genuine re-fetch of the page image.
                  key={`${currentId ?? ''}#${currentId ? reloadNonce[currentId] ?? 0 : 0}`}
                  className="workbench-image-img"
                  data-ready={imgStatus === 'ready'}
                  src={imageSrc}
                  alt={`Source page ${current.source_page_number} of ${current.source_file_name}`}
                  loading="lazy"
                  decoding="async"
                  onLoad={() => currentId && markImage(currentId, 'ready')}
                  onError={() => currentId && markImage(currentId, 'error')}
                />
              </div>
            )}
          </div>

          {/* Right: the prediction panel + decision controls (AC1/AC2/AC3/AC4/AC5). */}
          <div className="workbench-panel">
            <div className="prediction-card">
              <div className="prediction-card-head">
                <span className="prediction-eyebrow">Predicted document type</span>
                {(() => {
                  const tier = confidenceTier(current.classification_confidence)
                  return (
                    <span className={`conf-chip conf-chip-${tier.tone}`} title={tier.label}>
                      <span className="conf-chip-dot" aria-hidden="true" />
                      {tier.label}
                    </span>
                  )
                })()}
              </div>

              <div className="prediction-type">{current.document_type}</div>
              <div className="prediction-family">
                <i className="bi bi-diagram-3" aria-hidden="true" /> {current.document_family}
              </div>

              <div className="prediction-conf">
                <div className="prediction-conf-track">
                  <div
                    className="conf-bar"
                    role="progressbar"
                    aria-label="Classification confidence"
                    aria-valuenow={Math.round(current.classification_confidence * 100)}
                    aria-valuemin={0}
                    aria-valuemax={100}
                    aria-valuetext={pct(current.classification_confidence)}
                  >
                    <div
                      className={`conf-fill conf-fill-${
                        confidenceTier(current.classification_confidence).tone
                      }`}
                      style={{ width: pct(current.classification_confidence) }}
                    />
                  </div>
                </div>
                <span className="conf-num">{pct(current.classification_confidence)}</span>
              </div>

              {/* Metadata strip — the operational context enterprise reviewers
                  expect at a glance (grouping, page-of-document, routing, signals). */}
              <ul className="prediction-meta" aria-label="Page metadata">
                <li>
                  <span className="meta-key">Document</span>
                  <span className="meta-val">{current.page_of_document}</span>
                </li>
                {current.routing_reason && (
                  <li>
                    <span className="meta-key">Flagged</span>
                    <span className="meta-val">{titleCase(current.routing_reason)}</span>
                  </li>
                )}
                {current.form_code && (
                  <li>
                    <span className="meta-key">Form</span>
                    <span className="meta-val">{current.form_code}</span>
                  </li>
                )}
                {current.ocr_quality_score != null && (
                  <li>
                    <span className="meta-key">OCR</span>
                    <span className="meta-val">{pct(current.ocr_quality_score)}</span>
                  </li>
                )}
              </ul>
            </div>

            {current.alternatives.length > 0 && (
              <div className="prediction-alts">
                <span className="prediction-alts-label" id={`alts-${currentId}`}>
                  Alternatives
                </span>
                <ul aria-labelledby={`alts-${currentId}`}>
                  {/* Up to 5 (AC1); each is one-click selectable into the correction
                      field (AC3). */}
                  {current.alternatives.slice(0, 5).map((a) => (
                    <li key={a.document_type}>
                      <button
                        type="button"
                        className="alt-pick"
                        disabled={busy || !reviewAllowed}
                        onClick={() =>
                          setSelection((s) => ({ ...s, [pageIdOf(current)]: a.document_type }))
                        }
                        aria-label={`Correct to ${a.document_type}, confidence ${pct(a.confidence)}`}
                      >
                        {a.document_type}
                      </button>{' '}
                      <span className="muted" aria-hidden="true">
                        ({pct(a.confidence)})
                      </span>
                    </li>
                  ))}
                </ul>
              </div>
            )}

            <div className="decision-card">
              {!editable ? (
                /* A page the reviewer navigated to that is already decided
                   (auto-approved / reviewed / rejected / skipped): shown read-only
                   with its disposition and an undo, rather than the confirm /
                   correct / skip / reject controls. Reset returns it to the queue,
                   after which it becomes editable in place. */
                <div className="decision-decided" role="status">
                  <p className="decision-decided-msg">
                    <i className="bi bi-lock decision-decided-icon" aria-hidden="true" />
                    <span>
                      This page is already <strong>{decidedLabel(current.review_status)}</strong>
                      {current.reviewer_id ? ` by ${current.reviewer_id}` : ''}. Reset it to
                      review it again.
                    </span>
                  </p>
                  {reviewAllowed ? (
                    <div className="workbench-buttons">
                      <button
                        type="button"
                        className="btn btn-primary"
                        disabled={busy}
                        onClick={() => resetCurrent(current)}
                        title="Undo this decision and return the page to needs-review"
                      >
                        <i className="bi bi-arrow-counterclockwise" aria-hidden="true" />
                        {busy ? 'Resetting…' : 'Reset changes'}
                      </button>
                      {busy && <span className="spinner" aria-label="Resetting" />}
                    </div>
                  ) : (
                    <p className="muted">
                      Your role ({user?.role}) can view this page but cannot change its decision.
                    </p>
                  )}
                </div>
              ) : (
                <>
              <div className="review-field">
                <span className="review-field-label" id={`correct-to-${currentId}`}>
                  Correct to (or search any type)
                </span>
                {/* AC5: searchable type-ahead picker over the full taxonomy. Free-pick
                    of any type is inherent — typing filters all types, and a staged
                    alternative or legacy value is always shown as the current value. */}
                <TaxonomyPicker
                  types={types}
                  value={selection[pageIdOf(current)] ?? current.document_type}
                  disabled={busy || !reviewAllowed}
                  ariaLabel="Correct to (search any document type)"
                  onChange={(name) =>
                    setSelection((s) => ({ ...s, [pageIdOf(current)]: name }))
                  }
                />
              </div>

              {rejectArmed ? (
                // Reject confirmation (destructive-action guard): armed by the
                // Reject button or the R key; a second R / Confirm rejects, Escape
                // or Cancel backs out.
                <div className="reject-confirm" role="alertdialog" aria-label="Confirm reject">
                  <p className="reject-confirm-msg">
                    <i className="bi bi-exclamation-triangle" aria-hidden="true" />
                    Reject this page? It will be refused and its prediction left untouched.
                  </p>
                  <div className="workbench-buttons">
                    <button
                      type="button"
                      className="btn btn-danger"
                      disabled={busy}
                      onClick={() => confirmReject(current)}
                      title="Confirm rejection (R or Enter)"
                    >
                      <i className="bi bi-x-lg" aria-hidden="true" />
                      {busy ? 'Rejecting…' : 'Confirm reject'}
                    </button>
                    <button
                      type="button"
                      className="btn btn-skip"
                      disabled={busy}
                      onClick={cancelReject}
                      title="Keep this page (Escape)"
                    >
                      Cancel
                    </button>
                    {busy && <span className="spinner" aria-label="Rejecting" />}
                  </div>
                  <p className="decision-hint" aria-hidden="true">
                    <kbd>R</kbd> / <kbd>Enter</kbd> confirm · <kbd>Esc</kbd> cancel
                  </p>
                </div>
              ) : (
                <>
                  <div className="workbench-buttons">
                    <button
                      type="button"
                      className="btn btn-primary"
                      disabled={busy || !reviewAllowed}
                      onClick={() => applyReview(current)}
                      title="Confirm the prediction, or correct to the chosen type (Enter / Y)"
                    >
                      <i className="bi bi-check-lg" aria-hidden="true" />
                      {busy ? 'Applying…' : 'Apply'}
                    </button>
                    <button
                      type="button"
                      className="btn btn-skip"
                      disabled={busy || !reviewAllowed}
                      onClick={() => skip(current)}
                      title="Skip — leave this page in the queue for later (S)"
                    >
                      <i className="bi bi-skip-forward" aria-hidden="true" />
                      Skip
                    </button>
                    <button
                      type="button"
                      className="btn btn-danger"
                      disabled={busy || !reviewAllowed}
                      onClick={() => armReject(current)}
                      title="Refuse this page — asks for confirmation first (R)"
                    >
                      <i className="bi bi-x-lg" aria-hidden="true" />
                      Reject
                    </button>
                    {busy && <span className="spinner" aria-label="Applying" />}
                  </div>

                  {reviewAllowed ? (
                    <p className="decision-hint" aria-hidden="true">
                      <kbd>Enter</kbd> / <kbd>Y</kbd> confirm · <kbd>S</kbd> skip ·{' '}
                      <kbd>R</kbd> reject
                    </p>
                  ) : (
                    <p className="muted">
                      Your role ({user?.role}) can view the queue but cannot record decisions.
                    </p>
                  )}
                </>
              )}
                </>
              )}
            </div>

            {/* Prev/Next page navigation (req 2/3): a footer under the decision
                panel that steps through every page of the document in order,
                staying in the workbench. Disabled at the first and last page
                (req 5). Only shown when paging is wired and there's more than one
                page. */}
            {onNavigatePage && orderedPages.length > 1 && (
              <div className="workbench-pager" role="group" aria-label="Page navigation">
                <button
                  type="button"
                  className="btn workbench-pager-btn"
                  onClick={() => goToPage(prevPage)}
                  disabled={busy || !prevPage}
                  aria-label={
                    prevPage
                      ? `Previous page (page ${prevPage.source_page_number})`
                      : 'Previous page (already at the first page)'
                  }
                  title="Go to the previous page of this document"
                >
                  <i className="bi bi-chevron-left" aria-hidden="true" /> Previous page
                </button>
                <span className="workbench-pager-pos" aria-hidden="true">
                  {currentIndex + 1} / {orderedPages.length}
                </span>
                <button
                  type="button"
                  className="btn workbench-pager-btn"
                  onClick={() => goToPage(nextPage)}
                  disabled={busy || !nextPage}
                  aria-label={
                    nextPage
                      ? `Next page (page ${nextPage.source_page_number})`
                      : 'Next page (already at the last page)'
                  }
                  title="Go to the next page of this document"
                >
                  Next page <i className="bi bi-chevron-right" aria-hidden="true" />
                </button>
              </div>
            )}
          </div>
        </div>
      ) : skippedCount > 0 && !skippedDismissed ? (
        // First pass done, pages remain skipped — the end-of-pass loop-back prompt.
        // The reviewer clicks "Review skipped pages" to bring the skipped set back,
        // ONE AT A TIME in original order (never the accepted/rejected pages). After
        // each decision the queue empties again and this prompt reappears with the
        // remaining count. "Done for now" dismisses it (pages stay skipped in the
        // output); a fresh skip re-arms it. A view-only role gets a static notice.
        <div className="workbench-empty workbench-empty-skipped" role="status">
          <i className="bi bi-arrow-repeat workbench-empty-icon is-skipped" aria-hidden="true" />
          {reviewAllowed ? (
            <>
              <p className="workbench-empty-title">
                {skippedCount} skipped page{skippedCount === 1 ? '' : 's'} to revisit.
              </p>
              <p className="muted">
                First pass complete. Review your skipped page
                {skippedCount === 1 ? '' : 's'} one at a time — only the pages you deferred, not
                the ones you already decided. Accept, reject, or skip each again.
              </p>
              <div className="workbench-empty-actions">
                <button
                  type="button"
                  className="btn btn-primary"
                  disabled={busy}
                  onClick={reviewSkipped}
                >
                  {busy
                    ? 'Reopening…'
                    : skippedCount === 1
                      ? 'Review skipped page'
                      : 'Review skipped pages'}
                </button>
                <button
                  type="button"
                  className="btn btn-skip"
                  disabled={busy}
                  onClick={() => setSkippedDismissed(true)}
                >
                  Done for now
                </button>
                {busy && <span className="spinner" aria-label="Reopening skipped page" />}
              </div>
            </>
          ) : (
            <>
              <p className="workbench-empty-title">
                {skippedCount} skipped page{skippedCount === 1 ? '' : 's'} still awaiting a
                decision.
              </p>
              <p className="muted">
                Your role ({user?.role}) can view the queue but cannot record decisions, so the
                skipped pages can't be re-reviewed here.
              </p>
            </>
          )}
        </div>
      ) : (
        // No pending pages, and nothing skipped (or the reviewer chose "Done for
        // now"). The plain done state; if pages were left skipped, point at Reset.
        <div className="workbench-empty">
          <i className="bi bi-check2-circle workbench-empty-icon" aria-hidden="true" />
          <p className="workbench-empty-title">No more pages to review.</p>
          {skippedCount > 0 && (
            <p className="muted">
              {skippedCount} skipped page{skippedCount === 1 ? '' : 's'} left as-is. Use{' '}
              <strong>Reset</strong> on a skipped page in the results below to review it, or a
              fresh skip will bring the prompt back.
            </p>
          )}
        </div>
      )}
    </section>
  )
}
