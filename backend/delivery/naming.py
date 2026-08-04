"""N-COMBINED T4 — convention-template naming engine.

Naming and folders are **config, not code** (N-COMBINED §1 / AC4): the output path
for each document comes from ``delivery.naming_template`` rendered against the
document's record fields — changing the convention is a config edit, never a
redeploy. This module is that renderer; it commits to no I/O (writing the package
tree is T5).

What it does
------------
:func:`resolve_output_path` renders a template like::

    {family}/{type}/{document_date}_{form_code}_{instance_id}.pdf

into a POSIX-style relative path, applying three rules:

* **Null-field placeholder (§0.7).** ``document_date`` and ``form_code`` are nullable
  on :class:`~backend.models.PageRecord`; a null (or empty-after-sanitize) field
  renders ``delivery.null_field_placeholder`` (default ``"NA"``) — never the literal
  ``"None"`` and never an empty segment that would collapse the path. Dates render
  ``YYYY-MM-DD``.
* **Sanitization.** Illegal filename characters (``<>:"/\\|?*`` and control chars) in
  a *field value* are replaced with ``delivery.sanitize_replacement`` (default ``_``)
  so a value like ``"Physician/Medical"`` cannot inject a spurious folder. The
  template's own ``/`` remain real folder separators.
* **Deterministic, logged collision resolution.** If the rendered path is already in
  ``taken``, a stable ``-2``, ``-3``, … suffix is appended before the extension until
  free; each resolution is logged. Given the split stage's stable instance order,
  this makes the whole naming pass reproducible (AC5 idempotency).

Placeholder aliases: the template may use the short names ``{family}``/``{type}``/
``{instance_id}`` or the record-field names ``{document_family}``/``{document_type}``/
``{document_instance_id}`` interchangeably; ``{document_date}`` and ``{form_code}``
match the field names directly.
"""
from __future__ import annotations

import logging
import re
from pathlib import PurePosixPath

from backend.models import PageRecord

logger = logging.getLogger(__name__)

# Characters illegal in a filename segment on the common filesystems (the Windows
# reserved set is the strict superset of POSIX's, so honouring it keeps packages
# portable) plus ASCII control characters. Applied to field VALUES only — the
# template's own "/" are preserved as folder separators.
_ILLEGAL_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')

# Default naming knobs (mirror DeliveryConfig / DeliverySchema defaults) so the
# renderer is usable standalone in tests without building a full Settings.
_DEFAULT_NULL_PLACEHOLDER = "NA"
_DEFAULT_SANITIZE_REPLACEMENT = "_"


def _render_field(
    value: object | None,
    *,
    null_placeholder: str,
    sanitize_replacement: str,
) -> str:
    """Render one template field: null/empty -> placeholder, else sanitized text.

    ``date`` values render ISO ``YYYY-MM-DD``. Illegal filename characters are
    replaced; leading/trailing whitespace and trailing dots (illegal at the end of a
    Windows name) are stripped. A value that is null, or collapses to empty after
    sanitizing, renders the placeholder — never ``"None"`` and never an empty path
    segment (§0.7).
    """
    if value is None:
        return null_placeholder
    # date/datetime -> YYYY-MM-DD (date.isoformat); everything else via str().
    text = value.isoformat() if hasattr(value, "isoformat") else str(value)
    sanitized = _ILLEGAL_CHARS.sub(sanitize_replacement, text).strip().rstrip(". ")
    return sanitized or null_placeholder


def resolve_output_path(
    record: PageRecord,
    template: str,
    *,
    taken: set[str],
    null_placeholder: str = _DEFAULT_NULL_PLACEHOLDER,
    sanitize_replacement: str = _DEFAULT_SANITIZE_REPLACEMENT,
) -> str:
    """Render ``template`` for ``record`` into a collision-free relative path.

    Returns a POSIX-style relative path (``/`` separators) filed under the folder
    tree the template describes. Null template fields render ``null_placeholder``,
    illegal characters are replaced with ``sanitize_replacement``, and a path already
    present in ``taken`` gets a deterministic ``-2``/``-3``/… suffix. ``taken`` is
    **mutated** to include the chosen path, so calling this over a run's documents in
    order yields a unique, reproducible name for each.

    Raises :class:`ValueError` if the template references an unknown placeholder.
    """
    values = _field_values(
        record, null_placeholder=null_placeholder, sanitize_replacement=sanitize_replacement
    )
    try:
        rendered = template.format_map(values)
    except KeyError as exc:
        raise ValueError(
            f"unknown placeholder {exc} in delivery.naming_template {template!r}; "
            f"available: {sorted(values)}"
        ) from exc

    chosen = _dedupe(rendered, taken)
    taken.add(chosen)
    return chosen


def _field_values(
    record: PageRecord, *, null_placeholder: str, sanitize_replacement: str
) -> dict[str, str]:
    """The rendered, sanitized substitution map for a record (short + field-name keys)."""

    def render(value: object | None) -> str:
        return _render_field(
            value, null_placeholder=null_placeholder, sanitize_replacement=sanitize_replacement
        )

    family = render(record.document_family)
    doc_type = render(record.document_type)
    instance_id = render(record.document_instance_id)
    document_date = render(record.document_date)
    form_code = render(record.form_code)
    return {
        # short aliases (as used by the shipped default template) ...
        "family": family,
        "type": doc_type,
        "instance_id": instance_id,
        # ... and the record-field names, so either spelling works.
        "document_family": family,
        "document_type": doc_type,
        "document_instance_id": instance_id,
        "document_date": document_date,
        "form_code": form_code,
    }


def _dedupe(rendered: str, taken: set[str]) -> str:
    """Return ``rendered`` if free, else a stable ``-2``/``-3``/… variant, logged."""
    if rendered not in taken:
        return rendered

    path = PurePosixPath(rendered)
    stem, suffix, parent = path.stem, path.suffix, path.parent
    counter = 2
    candidate = str(parent / f"{stem}-{counter}{suffix}")
    while candidate in taken:
        counter += 1
        candidate = str(parent / f"{stem}-{counter}{suffix}")
    logger.info("delivery.naming: collision on %s resolved to %s", rendered, candidate)
    return candidate
