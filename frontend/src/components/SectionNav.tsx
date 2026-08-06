import { useEffect, useState } from 'react'

interface Props {
  /** True once a document has been uploaded (enables the Preview link). */
  hasUpload: boolean
  /** True once a pipeline run exists (enables Results & Review + Outputs). */
  hasPipeline: boolean
  /** True while pages still need review (enables the Review workbench link). */
  hasReview?: boolean
}

interface NavItem {
  id: string
  label: string
  available: boolean
  icon: string
}

/**
 * Static in-page navigation that sticks under the top bar and jumps to each
 * section of the flow. Links whose section does not exist yet (no upload, or no
 * pipeline run) render disabled, so the bar always shows the full flow as a
 * roadmap without offering dead jumps.
 */
export default function SectionNav({ hasUpload, hasPipeline, hasReview = false }: Props) {
  const items: NavItem[] = [
    { id: 'top', label: 'Overview', available: true, icon: 'bi-grid' },
    { id: 'preview', label: 'Preview', available: hasUpload, icon: 'bi-folder2' },
    { id: 'workbench', label: 'Review', available: hasReview, icon: 'bi-list-check' },
    { id: 'results', label: 'Results', available: hasPipeline, icon: 'bi-file-earmark-text' },
    { id: 'completion', label: 'Dashboard', available: hasPipeline, icon: 'bi-box-seam' },
    { id: 'outputs', label: 'Outputs', available: hasPipeline, icon: 'bi-box-seam' },
  ]

  // Scroll-spy: which section is currently in view, so its nav pill is shaded.
  const [activeId, setActiveId] = useState('top')

  useEffect(() => {
    const ids = [
      'top',
      hasUpload && 'preview',
      hasReview && 'workbench',
      hasPipeline && 'results',
      hasPipeline && 'completion',
      hasPipeline && 'outputs',
    ].filter(Boolean) as string[]

    const sections = ids
      .map((id) => document.getElementById(id))
      .filter((el): el is HTMLElement => el !== null)
    if (sections.length === 0) return

    const observer = new IntersectionObserver(
      (entries) => {
        // Mark the topmost section currently crossing the activation band as
        // active — the one the reader is looking at just below the sticky chrome.
        const visible = entries
          .filter((e) => e.isIntersecting)
          .sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top)
        if (visible[0]) setActiveId(visible[0].target.id)
      },
      // Offset the top by the sticky top bar + nav so a section counts as active
      // once its heading clears the chrome, not when it merely enters the viewport.
      { rootMargin: '-140px 0px -55% 0px', threshold: 0 },
    )
    sections.forEach((s) => observer.observe(s))
    return () => observer.disconnect()
  }, [hasUpload, hasPipeline, hasReview])

  return (
    <nav className="section-nav" aria-label="Page sections">
      <ul className="section-nav-list">
        {items.map((item) => (
          <li key={item.id}>
            {item.available ? (
              <a
                className={`section-nav-link${item.id === activeId ? ' is-active' : ''}`}
                href={`#${item.id}`}
                aria-current={item.id === activeId ? 'true' : undefined}
              >
                <i className={`bi ${item.icon}`} aria-hidden="true" />
                {item.label}
              </a>
            ) : (
              <span
                className="section-nav-link is-disabled"
                aria-disabled="true"
                title="Available after you upload a document and run the pipeline"
              >
                <i className={`bi ${item.icon}`} aria-hidden="true" />
                {item.label}
              </span>
            )}
          </li>
        ))}
      </ul>
      <div className="sidebar-secondary" aria-label="Secondary navigation">
        <span><i className="bi bi-bar-chart" aria-hidden="true" /> Reports</span>
        <span><i className="bi bi-clipboard-check" aria-hidden="true" /> Audit Log</span>
        <span><i className="bi bi-gear" aria-hidden="true" /> Administration</span>
      </div>
    </nav>
  )
}
