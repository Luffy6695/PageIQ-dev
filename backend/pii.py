"""D-2 — Member PII extraction (off by default, policy-controlled).

A **conditional** pipeline stage: it extracts ``member_identifier`` and
``member_name`` from page text ONLY when policy enables it
(``settings.pii.enabled`` — the ``ENABLE_PII_EXTRACTION`` flag — plus the
per-field flag). When disabled it is a strict no-op returning ``(None, None)``,
so the safe default is "capture nothing" (07 §defaults, 04 §PII note).

Approach: a **regex** extractor driven by ``settings.pii`` patterns (config, not
code). The story allows "regex/NER"; regex is the supported approach here — the
on-prem/no-new-dependency posture rules out pulling in a heavyweight NER model,
and the design keeps a clean seam (:class:`PIIExtractor`) so a client-approved
NER backend could be dropped in behind the same interface later.

Privacy invariant: this module NEVER writes PII to disk or any intermediate
store. It returns values to the caller (C5 Tag), which places them on the
in-memory :class:`~backend.models.PageRecord`; whether they are ever serialized
is gated downstream by the export layer's role check (:mod:`backend.export`).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from backend.config import PIIConfig
from backend.models import ExtractedPage


@dataclass(frozen=True)
class PIIResult:
    """Extracted PII values. ``None`` means "not extracted / not found"."""

    member_identifier: str | None = None
    member_name: str | None = None


# L-3: PII-adjacent key-field names whose extraction/output is governed by the D-2
# policy. Declared here so this module stays the single PII authority — key-field
# extraction (backend.keyfield) and the export layer reuse this set and the gate
# below rather than each deciding "is this field PII" on their own.
PII_KEY_FIELDS: frozenset[str] = frozenset({"member_identifier", "member_name"})


def pii_field_allowed(config: PIIConfig, field_name: str) -> bool:
    """Whether a PII-adjacent field may be extracted/output under the D-2 policy.

    The single shared gate: it dispatches to the SAME ``PIIConfig.*_enabled()``
    checks the D-2 extractor already uses, so D-2 and L-3 can never drift on "is
    this PII field permitted". A non-PII (or unknown) field name returns False —
    this gate governs only PII-adjacent fields; callers handle everything else.
    """
    if field_name == "member_identifier":
        return config.identifier_enabled()
    if field_name == "member_name":
        return config.name_enabled()
    return False


def _first_match(patterns: list[re.Pattern], text: str) -> str | None:
    """First capturing-group hit across ``patterns`` in ``text`` (else None).

    Uses group(1) when the pattern defines a capturing group (the value, minus its
    label), else the whole match. Returned value is whitespace-stripped.
    """
    for pattern in patterns:
        m = pattern.search(text)
        if m:
            value = m.group(1) if m.groups() else m.group(0)
            value = value.strip()
            if value:
                return value
    return None


class PIIExtractor:
    """Regex-based member-PII extractor, gated by :class:`PIIConfig`.

    Construct once with the loaded PII config; call :meth:`extract` per page. When
    PII is disabled (or the specific field's flag is off) the corresponding field
    is left ``None`` — the extractor does no work it is not permitted to do.
    """

    def __init__(self, config: PIIConfig) -> None:
        self.config = config

    def extract(self, page: ExtractedPage) -> PIIResult:
        """Return the PII found on ``page`` under the current policy.

        No-op fast path: if no PII field is enabled, returns an empty result
        without scanning any text.
        """
        if not self.config.any_enabled():
            return PIIResult()

        text = page.page_text or ""
        identifier = (
            _first_match(self.config.identifier_patterns, text)
            if self.config.identifier_enabled()
            else None
        )
        name = (
            _first_match(self.config.name_patterns, text)
            if self.config.name_enabled()
            else None
        )
        return PIIResult(member_identifier=identifier, member_name=name)
