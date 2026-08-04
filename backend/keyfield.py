"""L-3 — Optional key-field extraction for selected document types.

After a page is classified and tagged, extract a small, per-type, client-approved
set of KEY FIELDS (e.g. document date, form code, and — only when the D-2 PII
policy allows — member-visible fields such as member name / identifier) and surface
them, each with its OWN confidence, into the migration feed's ``extracted_fields``
block (04 §4.1 / F-1 export).

Strictly bounded — this is NOT a general entity-extraction system:
  * Only the fields configured per type in ``settings.extraction`` are attempted;
    an unlisted or ``enabled: false`` type gets nothing.
  * Only field names with a registered extractor are valid — an unknown name is a
    startup config error (see :func:`backend.config._project_extraction`).
  * PII-adjacent fields (member name / identifier) are governed by the EXISTING
    D-2 PII gate (:func:`backend.pii.pii_field_allowed`) — off by default; this
    feature never creates a second PII pathway.
  * Each field's confidence is INDEPENDENT per field and is never derived from or
    averaged with the page's classification confidence.
  * Best-effort: a field that cannot be found is simply omitted (never a fabricated
    value), and extraction never affects the classification result.

Extractor inputs are the SAME C2 text/layout signals the pipeline already produced
(:class:`~backend.models.ExtractedPage`) — pages are never re-parsed or re-OCR'd.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from backend.config import ExtractionConfig, PIIConfig
from backend.models import ExtractedPage
from backend.pii import PII_KEY_FIELDS, PIIExtractor, PIIResult, pii_field_allowed


@dataclass(frozen=True)
class ExtractedField:
    """One extracted key field: its value and its OWN extraction confidence."""

    name: str
    value: str
    confidence: float


# Per-field confidence constants. These are EXTRACTION confidences, independent of
# the page's classification confidence (L-3 constraint). They differ per field/case
# so a page can carry, e.g., a high-confidence form code beside a lower-confidence
# date — never a single averaged score.
#
# document_date: reused from C2's parsed layout date — a value that already parsed
# to a plausible calendar date is a confident extraction.
_DATE_CONFIDENCE = 0.9
# form_code: a single unambiguous candidate is a strong signal; several candidates
# on one page are more ambiguous, so the extraction is less certain.
_FORM_CODE_CONFIDENCE_SINGLE = 0.95
_FORM_CODE_CONFIDENCE_AMBIGUOUS = 0.7
# PII-adjacent fields: a labelled regex hit from the reused D-2 extractor.
_PII_FIELD_CONFIDENCE = 0.9


def _extract_document_date(page: ExtractedPage) -> ExtractedField | None:
    """``document_date`` — reuse C2's already-parsed layout date (never re-parse)."""
    parsed = page.layout.document_date
    if parsed is None:
        return None
    return ExtractedField("document_date", parsed.isoformat(), _DATE_CONFIDENCE)


def _extract_form_code(page: ExtractedPage) -> ExtractedField | None:
    """``form_code`` — reuse C2's form-code candidates (B-1/D-1); first candidate wins."""
    candidates = page.layout.form_code_candidates
    if not candidates:
        return None
    confidence = (
        _FORM_CODE_CONFIDENCE_SINGLE
        if len(candidates) == 1
        else _FORM_CODE_CONFIDENCE_AMBIGUOUS
    )
    return ExtractedField("form_code", candidates[0], confidence)


# Non-PII field extractors, keyed by the field name used in ``settings.extraction``.
# Deliberately small (document date + form code, the fields already detected in v1);
# a client-approved addition is a new entry here, not a general NER model.
_FIELD_EXTRACTORS: dict[str, Callable[[ExtractedPage], "ExtractedField | None"]] = {
    "document_date": _extract_document_date,
    "form_code": _extract_form_code,
}


def known_field_names() -> frozenset[str]:
    """Every field name a client may list in ``settings.extraction[type].fields``.

    The union of the non-PII extractor registry and the PII-adjacent fields (which
    are extracted via the reused D-2 extractor). :mod:`backend.config` validates the
    configured field names against this set at startup, so an unknown name fails
    fast rather than silently no-op'ing (TC-L3-02).
    """
    return frozenset(_FIELD_EXTRACTORS) | PII_KEY_FIELDS


def _pii_field(name: str, result: PIIResult) -> ExtractedField | None:
    """Build an :class:`ExtractedField` for a PII-adjacent field from a D-2 result."""
    value = (
        result.member_identifier
        if name == "member_identifier"
        else result.member_name
    )
    if not value:
        return None
    return ExtractedField(name, value, _PII_FIELD_CONFIDENCE)


class KeyFieldExtractor:
    """Extract the configured key fields for a page's document type (L-3).

    Constructed once per run with the extraction config and the D-2 PII config; call
    :meth:`extract` per page. Any PII-adjacent field is produced by the reused D-2
    :class:`~backend.pii.PIIExtractor`, so there is exactly one PII pathway.
    """

    def __init__(self, extraction: ExtractionConfig, pii: PIIConfig) -> None:
        self.extraction = extraction
        self.pii = pii
        self._pii_extractor = PIIExtractor(pii)

    def extract(
        self, page: ExtractedPage, document_type: str
    ) -> dict[str, ExtractedField]:
        """Return ``{field_name: ExtractedField}`` for ``document_type`` (may be empty).

        Empty when the type is unlisted / disabled, when no configured field is found
        on the page, or when a PII-adjacent field is withheld by the D-2 gate. The
        PII extractor runs at most once per page and only if a PII-adjacent field is
        both configured AND permitted by policy.
        """
        field_names = self.extraction.fields_for(document_type)
        if not field_names:
            return {}
        out: dict[str, ExtractedField] = {}
        pii_result: PIIResult | None = None
        for name in field_names:
            if name in PII_KEY_FIELDS:
                # D-2 gate (reused): off by default; extract only when policy allows.
                if not pii_field_allowed(self.pii, name):
                    continue
                if pii_result is None:
                    pii_result = self._pii_extractor.extract(page)
                found = _pii_field(name, pii_result)
            else:
                extractor = _FIELD_EXTRACTORS.get(name)
                if extractor is None:
                    # Defensive: config is validated at startup, so this cannot
                    # normally happen. Skip rather than crash a batch.
                    continue
                found = extractor(page)
            if found is not None:
                out[name] = found
        return out
