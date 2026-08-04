interface Props {
  /** Optional leading text rendered in dark navy, e.g. "Welcome to ". */
  prefix?: string
  /** Extra class on the wrapper (size/context variants). */
  className?: string
}

/**
 * The official DocSort wordmark: "Doc" in white, "Sort" in blue — never a single
 * color. An optional dark-navy `prefix` supports the hero's "Welcome to DocSort".
 *
 * Colors come from CSS variables so the mark reads correctly on both the dark
 * header gradient and the light hero surface (see `.brand--on-*` modifiers).
 */
export default function Brand({ prefix, className = '' }: Props) {
  return (
    <span className={`brand ${className}`.trim()}>
      {prefix && <span className="brand-prefix">{prefix}</span>}
      <span className="brand-doc">Doc</span>
      <span className="brand-sort">Sort</span>
    </span>
  )
}
