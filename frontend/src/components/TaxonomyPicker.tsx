import { useEffect, useId, useMemo, useRef, useState } from 'react'

import type { TaxonomyType } from '../types'

interface Props {
  /** The full taxonomy (from GET /api/taxonomy/types). */
  types: TaxonomyType[]
  /** Currently selected type name (the staged correction / current type). */
  value: string
  /** Called with the chosen type name when the reviewer selects one. */
  onChange: (typeName: string) => void
  disabled?: boolean
  /** Accessible label for the input (the visible field label lives outside). */
  ariaLabel?: string
  /** Optional id so an external <label htmlFor> can target the input. */
  id?: string
}

/**
 * H-1 AC5 — the searchable / type-ahead taxonomy picker.
 *
 * A plain <select> can't satisfy AC5 ("type-ahead taxonomy picker", "search and
 * select a type not in the alternatives list") and is painful once the catalog
 * grows to dozens of types. This is an accessible combobox: the reviewer types to
 * filter the full taxonomy, arrows to move the active option, Enter to select,
 * Escape to close. It follows the WAI-ARIA combobox (list-autocomplete) pattern so
 * it works with keyboard and screen readers.
 *
 * The value is controlled by the parent (the staged correction). Free-pick of any
 * type is inherent — every taxonomy type is reachable by typing, and the current
 * value is always shown even if it isn't a known type (e.g. a legacy label).
 */
export default function TaxonomyPicker({
  types,
  value,
  onChange,
  disabled = false,
  ariaLabel,
  id,
}: Props) {
  const [open, setOpen] = useState(false)
  // The text in the input. When closed it mirrors the selected value; when the
  // reviewer starts typing it becomes the live query used to filter.
  const [query, setQuery] = useState('')
  // Index of the keyboard-highlighted option in the filtered list (-1 = none).
  const [activeIndex, setActiveIndex] = useState(0)

  const rootRef = useRef<HTMLDivElement>(null)
  const inputRef = useRef<HTMLInputElement>(null)
  const listId = useId()
  const reactId = useId()
  const inputId = id ?? reactId

  // The list shown while open: filtered by the query (case-insensitive substring).
  // When the query is empty (just opened), show the whole taxonomy.
  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase()
    if (!q) return types
    return types.filter((t) => t.name.toLowerCase().includes(q))
  }, [types, query])

  // Keep the highlight in range as the filtered list changes.
  useEffect(() => {
    setActiveIndex((i) => (filtered.length === 0 ? -1 : Math.min(Math.max(i, 0), filtered.length - 1)))
  }, [filtered])

  // Close on an outside click / focus leaving the widget.
  useEffect(() => {
    if (!open) return
    function onDocPointer(e: PointerEvent) {
      if (rootRef.current && !rootRef.current.contains(e.target as Node)) {
        close()
      }
    }
    document.addEventListener('pointerdown', onDocPointer)
    return () => document.removeEventListener('pointerdown', onDocPointer)
  }, [open])

  function openList() {
    if (disabled) return
    setQuery('') // start with the whole list; the field shows a placeholder of the value
    setActiveIndex(Math.max(0, filtered.findIndex((t) => t.name === value)))
    setOpen(true)
  }

  function close() {
    setOpen(false)
    setQuery('')
  }

  function select(typeName: string) {
    onChange(typeName)
    close()
    // Return focus to the input so keyboard flow continues naturally.
    inputRef.current?.focus()
  }

  function onKeyDown(e: React.KeyboardEvent<HTMLInputElement>) {
    // Let the workbench-level shortcuts (Enter=apply, S=skip, R=reject) never fire
    // while the picker owns the keyboard: the combobox handles its own keys and the
    // global handler already bails on INPUT targets.
    if (disabled) return
    switch (e.key) {
      case 'ArrowDown':
        e.preventDefault()
        if (!open) return openList()
        setActiveIndex((i) => (filtered.length ? (i + 1) % filtered.length : -1))
        break
      case 'ArrowUp':
        e.preventDefault()
        if (!open) return openList()
        setActiveIndex((i) => (filtered.length ? (i - 1 + filtered.length) % filtered.length : -1))
        break
      case 'Enter':
        if (open && activeIndex >= 0 && filtered[activeIndex]) {
          e.preventDefault()
          e.stopPropagation() // don't let Enter also trigger Apply on the row
          select(filtered[activeIndex].name)
        }
        break
      case 'Escape':
        if (open) {
          e.preventDefault()
          e.stopPropagation()
          close()
        }
        break
      case 'Tab':
        // Tabbing away commits nothing new (value already controlled) and closes.
        if (open) close()
        break
      default:
        break
    }
  }

  const activeOptionId =
    open && activeIndex >= 0 && filtered[activeIndex]
      ? `${listId}-opt-${activeIndex}`
      : undefined

  return (
    <div className="taxo-picker" ref={rootRef}>
      <div className="taxo-picker-control" data-open={open} data-disabled={disabled}>
        <input
          id={inputId}
          ref={inputRef}
          type="text"
          className="taxo-picker-input"
          role="combobox"
          aria-expanded={open}
          aria-controls={listId}
          aria-autocomplete="list"
          aria-activedescendant={activeOptionId}
          aria-label={ariaLabel}
          autoComplete="off"
          disabled={disabled}
          // When closed, the input displays the selected value; when open, it shows
          // what the reviewer is typing (query) with the value as a placeholder.
          value={open ? query : value}
          placeholder={open ? value : undefined}
          onChange={(e) => {
            setQuery(e.target.value)
            if (!open) setOpen(true)
          }}
          onKeyDown={onKeyDown}
          onFocus={() => !open && undefined}
          onClick={openList}
        />
        <button
          type="button"
          className="taxo-picker-toggle"
          tabIndex={-1}
          aria-hidden="true"
          disabled={disabled}
          onClick={() => (open ? close() : openList())}
        >
          <i className="bi bi-chevron-down" />
        </button>
      </div>

      {open && (
        <ul className="taxo-picker-list" id={listId} role="listbox" aria-label={ariaLabel}>
          {filtered.length === 0 ? (
            <li className="taxo-picker-empty" role="presentation">
              No matching type
            </li>
          ) : (
            filtered.map((t, i) => (
              <li
                key={t.name}
                id={`${listId}-opt-${i}`}
                role="option"
                aria-selected={t.name === value}
                className={`taxo-picker-option${i === activeIndex ? ' is-active' : ''}${
                  t.name === value ? ' is-selected' : ''
                }`}
                // Pointer (not click) so the input's blur doesn't close the list first.
                onPointerDown={(e) => {
                  e.preventDefault()
                  select(t.name)
                }}
                onMouseEnter={() => setActiveIndex(i)}
              >
                <span className="taxo-picker-option-name">{t.name}</span>
                {t.family && <span className="taxo-picker-option-family">{t.family}</span>}
              </li>
            ))
          )}
        </ul>
      )}
    </div>
  )
}
