import { useEffect, useState } from 'react'

import { buildPackage, fetchHandoffStatus, runHandoff } from '../api'
import { canUpload, useAuth } from '../auth'
import type { HandoffStatus, PackageResult } from '../types'

interface Props {
  uploadId: string
}

/**
 * One-line reconciliation balance, e.g. "12 in = 9 out + 1 dropped + 2 held".
 *
 * The quarantine term (O-5) is appended only when there are quarantined pages: a
 * clean package would otherwise carry a permanent "+ 0 quarantined" that reads as
 * noise, while a package that DOES hold failed pages must never hide them.
 */
function balanceLine(r: {
  pages_in: number
  pages_out: number
  dropped: number
  held: number
  quarantined?: number
}): string {
  const base = `${r.pages_in} in = ${r.pages_out} out + ${r.dropped} dropped + ${r.held} held`
  return r.quarantined ? `${base} + ${r.quarantined} quarantined` : base
}

/**
 * Deliver-to-ingestion panel (N-COMBINED-2 / N-6). Sits inside the completion
 * section. Shows the configured connector + destination (from the last outcome),
 * lets an Operator build the package (surfacing the reconciliation certificate,
 * AC2) and hand it off (AC4), and shows a success/failure badge with the balance
 * and destination. Rehydrates the last outcome on mount so a reload still shows it
 * (AC6). Reconciliation gates the delivery on the server; a refusal comes back as a
 * recorded failure (AC5/AC7), surfaced here rather than thrown away.
 */
export default function HandoffPanel({ uploadId }: Props) {
  const { user } = useAuth()
  const canDeliver = canUpload(user) // delivering a batch is an Operator capability (§4)
  const [status, setStatus] = useState<HandoffStatus | null>(null)
  const [pkg, setPkg] = useState<PackageResult | null>(null)
  const [busy, setBusy] = useState<'package' | 'handoff' | null>(null)
  const [error, setError] = useState<string | null>(null)

  // Rehydrate the last delivery outcome on mount (AC6): a reload still shows it.
  useEffect(() => {
    let alive = true
    fetchHandoffStatus(uploadId)
      .then((s) => {
        if (alive && s.attempted) setStatus(s)
      })
      .catch(() => {
        /* no prior hand-off — leave the panel in its initial state */
      })
    return () => {
      alive = false
    }
  }, [uploadId])

  async function onBuild() {
    setBusy('package')
    setError(null)
    try {
      setPkg(await buildPackage(uploadId))
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Package build failed')
    } finally {
      setBusy(null)
    }
  }

  async function onHandoff() {
    setBusy('handoff')
    setError(null)
    try {
      const result = await runHandoff(uploadId)
      setStatus(result)
      if (result.reconciliation) {
        setPkg((p) => p ?? null) // keep any prior package summary; status carries recon
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Hand-off failed')
    } finally {
      setBusy(null)
    }
  }

  // The reconciliation to show: prefer a fresh package build, else the last outcome.
  const recon = pkg?.reconciliation ?? status?.reconciliation ?? null

  return (
    <div className="handoff panel-sub" aria-label="Deliver to client ingestion">
      <div className="panel-title">
        <h3>Deliver to ingestion</h3>
        {status && (
          <span
            className={`badge ${status.success ? 'badge-ok' : 'badge-rejected'}`}
            role="status"
          >
            {status.success ? 'Delivered ✓' : 'Delivery failed ✕'}
          </span>
        )}
      </div>
      <p className="subtitle">
        Hand the finished package off to the client's on-prem ingestion. Reconciliation
        must balance before anything is delivered.
      </p>

      {recon && (
        <div className="summary-chips">
          <span className={recon.ok ? 'chip chip-ok' : 'chip chip-review'}>
            {recon.ok ? '✓ reconciled' : '✕ does not reconcile'}
          </span>
          <span className="chip">{balanceLine(recon)}</span>
          {recon.remainder !== 0 && (
            <span className="chip chip-review">remainder {recon.remainder}</span>
          )}
        </div>
      )}

      {status && (
        <dl className="handoff-meta">
          <div>
            <dt>Connector</dt>
            <dd>{status.connector || '—'}</dd>
          </div>
          <div>
            <dt>Destination</dt>
            <dd className="mono">{status.destination || '—'}</dd>
          </div>
          <div>
            <dt>Files delivered</dt>
            <dd>{status.delivered_files}</dd>
          </div>
        </dl>
      )}
      {status?.message && <p className="handoff-message">{status.message}</p>}

      {error && (
        <p className="notice" role="alert">
          {error}
        </p>
      )}

      {canDeliver ? (
        <div className="handoff-actions">
          <button type="button" className="btn" onClick={onBuild} disabled={busy !== null}>
            {busy === 'package' ? 'Building…' : 'Build package'}
          </button>
          <button
            type="button"
            className="btn btn-primary"
            onClick={onHandoff}
            disabled={busy !== null}
          >
            {busy === 'handoff' ? 'Delivering…' : 'Build & hand off'}
          </button>
          {busy !== null && <span className="spinner" aria-label="Working" />}
        </div>
      ) : (
        <p className="notice" role="status">
          Your role can view the completion summary but cannot deliver the package.
        </p>
      )}
    </div>
  )
}
