import '@testing-library/jest-dom/vitest'

// jsdom has no layout engine, so Element.scrollIntoView is undefined. The
// "Needs review" navigation calls it; stub it so tests can assert it ran.
if (!Element.prototype.scrollIntoView) {
  Element.prototype.scrollIntoView = () => {}
}

// jsdom has no IntersectionObserver; SectionNav (rendered inside Home) uses it to
// highlight the active section. A minimal no-op stub lets components that observe
// sections mount in tests.
if (!('IntersectionObserver' in globalThis)) {
  class IntersectionObserverStub {
    observe() {}
    unobserve() {}
    disconnect() {}
    takeRecords() {
      return []
    }
  }
  ;(globalThis as unknown as { IntersectionObserver: unknown }).IntersectionObserver =
    IntersectionObserverStub
}
