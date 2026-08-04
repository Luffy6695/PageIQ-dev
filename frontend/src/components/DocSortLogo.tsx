import Brand from './Brand'

/**
 * The full DocSort banner logo: the official folder/documents icon (cropped
 * from the brand logo, transparent background) beside the "DocSort" wordmark
 * and tagline — laid out horizontally for the header.
 */
export default function DocSortLogo() {
  return (
    <span className="docsort-logo">
      <span className="docsort-mark-chip">
        <img className="docsort-mark" src="/brand/docsort-icon.png" alt="" />
      </span>
      <span className="docsort-text">
        <Brand className="brand--on-dark docsort-wordmark" />
        <span className="docsort-tagline">Intelligent Document Classification &amp; Routing</span>
      </span>
    </span>
  )
}
