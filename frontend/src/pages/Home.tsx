import { useState } from 'react'

import type { UploadResponse } from '../api'
import { canUpload, useAuth } from '../auth'
import Brand from '../components/Brand'
import DocSortLogo from '../components/DocSortLogo'
import FileUploader from '../components/FileUploader'
import PreviewList from '../components/PreviewList'
import SectionNav from '../components/SectionNav'

const STEPS = [
  { icon: 'bi-cloud-arrow-up', title: 'Upload PDF', desc: 'Choose the document you want to organize.' },
  { icon: 'bi-cpu', title: 'Intelligent Processing', desc: 'AI classifies and segments every page.' },
  { icon: 'bi-check2-circle', title: 'Review & Classify', desc: 'Confirm results before you save.' },
] as const

/**
 * DocSort landing page: premium enterprise shell (fixed header, sticky section
 * nav, hero, 3-step workflow, upload card) wrapping the existing upload ->
 * process -> per-page review flow.
 *
 * Behind the auth gate (Epic M, T3): the top bar shows the signed-in identity and
 * a sign-out control, and controls a role can't use are hidden/disabled. That
 * gating is cosmetic — the server's `require_role` is the real boundary.
 */
interface Props {
  /** Open the Admin user-management screen. Provided only for Admins (T5). */
  onOpenAdmin?: () => void
}

export default function Home({ onOpenAdmin }: Props) {
  const [result, setResult] = useState<UploadResponse | null>(null)
  const [hasPipeline, setHasPipeline] = useState(false)
  const [hasReview, setHasReview] = useState(false)
  const [error, setError] = useState('')
  const { user, signOut } = useAuth()
  const uploadAllowed = canUpload(user)

  return (
    <div className="page">
      <header className="topbar">
        <a className="topbar-brand" href="/" aria-label="DocSort — Intelligent Document Classification & Routing">
          <DocSortLogo />
        </a>
        <div className="topbar-dev">
          <img
            className="topbar-dev-logo"
            src="/brand/dwpglobal-logo.png"
            alt="DWP Global Corp"
          />
          {user && (
            <div className="account" aria-label="Signed-in account">
              <span className="account-name">
                {user.username}
                <span className="account-role">{user.role}</span>
              </span>
              {onOpenAdmin && (
                <button type="button" className="btn btn-small" onClick={onOpenAdmin}>
                  <i className="bi bi-people" aria-hidden="true" /> Admin
                </button>
              )}
              <button type="button" className="btn btn-small" onClick={signOut}>
                <i className="bi bi-box-arrow-right" aria-hidden="true" /> Sign out
              </button>
            </div>
          )}
        </div>
      </header>

      <SectionNav hasUpload={result !== null} hasPipeline={hasPipeline} hasReview={hasReview} />

      <main className="app">
        <section id="top" className="hero fade-in">
          <h1 className="hero-title">
            <Brand prefix="Welcome to " className="brand--on-light" />
          </h1>
          <span className="hero-pill">Classify. Segment. Route.</span>
          <p className="hero-sub">
            Choose a PDF, submit it for processing, then review a per-page preview before saving.
          </p>
        </section>

        <section className="workflow fade-in" aria-label="How it works">
          {STEPS.map((step, i) => (
            <div className="workflow-step" key={step.title}>
              <div className="step-card">
                <span className="step-icon" aria-hidden="true">
                  <i className={`bi ${step.icon}`} />
                </span>
                <div className="step-index">Step {i + 1}</div>
                <h3 className="step-title">{step.title}</h3>
                <p className="step-desc">{step.desc}</p>
              </div>
              {i < STEPS.length - 1 && (
                <i className="bi bi-arrow-right workflow-arrow" aria-hidden="true" />
              )}
            </div>
          ))}
        </section>

        {!uploadAllowed && (
          <p className="notice" role="status">
            Your role ({user?.role}) can view results but cannot upload documents or
            run the pipeline.
          </p>
        )}
        <FileUploader
          disabled={!uploadAllowed}
          onUploaded={(r) => {
            setResult(r)
            setHasPipeline(false)
            setError('')
          }}
          onError={setError}
        />

        {error && <p className="notice">{error}</p>}

        {result && (
          <PreviewList
            key={result.upload_id}
            result={result}
            onPipelineChange={setHasPipeline}
            onReviewChange={setHasReview}
          />
        )}
      </main>
    </div>
  )
}
