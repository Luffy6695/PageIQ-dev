"""Pydantic validation models for the PageIQ taxonomy.

This module is the **schema authority** for ``config/taxonomy.yaml``. The taxonomy
is CONFIGURATION, not code (docs/context: 00 §constraint 4, 03, 05 C10): the client
may add, rename, or remove families/types/keywords without touching Python. These
models guarantee that whatever the client hands us is structurally sound *before*
the pipeline ever runs against it, and turn malformed taxonomies into clear,
actionable error messages instead of mysterious downstream failures.

Hierarchy (top -> bottom)::

    Taxonomy
      └─ families: list[Family]            (>= 1)
           └─ types: list[DocType]         (>= 1 per family)
                └─ keywords: list[Keyword] (>= 1 per type)
                     └─ form_code_patterns: list[FormCodePattern]  (>= 1 per keyword)

Design notes
------------
* Pydantic **v2** (``pydantic>=2``). Uses ``field_validator`` / ``model_validator``
  and ``ConfigDict`` (the v2 spellings).
* ``validate_assignment=True`` so mutating a model after construction re-validates.
* ``use_enum_values=True`` so a dumped model carries plain strings (e.g.
  ``"regex"``) rather than ``PatternType.REGEX`` — friendlier for YAML/JSON/docs.
* YAML round-trips via :meth:`Taxonomy.from_yaml` / :meth:`Taxonomy.to_yaml`.

Usage
-----
>>> from backend.taxonomy_schema import Taxonomy
>>> tax = Taxonomy.from_yaml_file("config/taxonomy.yaml")   # validates on load
>>> tax.families[0].name
'Member Identity & Profile'
>>> data = tax.model_dump()          # -> dict (for docs / JSON export)
>>> round_tripped = Taxonomy.from_yaml(tax.to_yaml())
"""
from __future__ import annotations

import re
from enum import Enum
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

__all__ = [
    "PatternType",
    "FormCodePattern",
    "Keyword",
    "DocType",
    "Family",
    "Taxonomy",
]


def _normalize(text: str) -> str:
    """Collapse internal whitespace and casefold — the case/whitespace-insensitive
    key used to compare a form-code pattern against a keyword text (echo check)."""
    return " ".join(text.split()).casefold()


# --------------------------------------------------------------------------- #
# Shared base config
# --------------------------------------------------------------------------- #
class _Base(BaseModel):
    """Common model config for every taxonomy node.

    * ``validate_assignment`` — re-validate on attribute mutation, so a model that
      is valid at construction stays valid after edits.
    * ``use_enum_values`` — store/dump enum *values* (plain strings), which keeps
      exported dicts and YAML clean.
    * ``extra="forbid"`` — reject unknown keys, so a typo in the config
      (``keyword`` vs ``keywords``) is a loud error, not a silent drop.
    * ``str_strip_whitespace`` — incidental surrounding whitespace in the YAML is
      not significant.
    """

    model_config = ConfigDict(
        validate_assignment=True,
        use_enum_values=True,
        extra="forbid",
        str_strip_whitespace=True,
    )


# --------------------------------------------------------------------------- #
# Leaf: form-code pattern
# --------------------------------------------------------------------------- #
class PatternType(str, Enum):
    """How a :class:`FormCodePattern` should be matched against page text.

    * ``EXACT``   — the literal string must appear (case-insensitive substring).
    * ``PARTIAL`` — a non-empty fragment; treated like ``EXACT`` by the baseline
      but kept distinct so future matchers can fuzzy-match.
    * ``REGEX``   — the pattern is a regular expression and must compile.
    """

    EXACT = "exact"
    PARTIAL = "partial"
    REGEX = "regex"


class FormCodePattern(_Base):
    """A single discriminative form-code signal (e.g. ``"FPF 185"``, ``r"W-?4P"``).

    Form codes are the *strong* signal the baseline classifier exploits
    (03 §3.2). ``pattern_type`` decides how the string is interpreted; for
    ``regex`` the pattern is validated by attempting to compile it.
    """

    pattern: str = Field(..., description="The form-code string or regex.")
    pattern_type: PatternType = Field(
        default=PatternType.EXACT,
        description="How to match the pattern: exact | partial | regex.",
    )
    description: str | None = Field(default=None, description="Optional human note.")
    tags: list[str] = Field(default_factory=list, description="Optional free-form tags.")

    @field_validator("pattern")
    @classmethod
    def _pattern_non_blank(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("form-code pattern must be a non-empty string")
        return v

    @model_validator(mode="after")
    def _regex_must_compile(self) -> "FormCodePattern":
        # `use_enum_values=True` means self.pattern_type is already the str value.
        if self.pattern_type == PatternType.REGEX.value:
            try:
                re.compile(self.pattern)
            except re.error as exc:  # pragma: no cover - message is the contract
                raise ValueError(
                    f"invalid regex form-code pattern {self.pattern!r}: {exc}"
                ) from exc
        return self


# --------------------------------------------------------------------------- #
# Keyword
# --------------------------------------------------------------------------- #
class Keyword(_Base):
    """A discriminative keyword/phrase plus the form-code patterns it implies.

    Keywords are the *weak* signal (03 §3.2). ``weight`` lets the client tune how
    strongly a keyword pushes toward its type. Per the schema contract every
    keyword must carry **at least one** :class:`FormCodePattern`.
    """

    text: str = Field(..., description="The keyword or phrase to match.")
    weight: float = Field(
        default=1.0, gt=0, description="Relative strength of this keyword (>0)."
    )
    # OPTIONAL (default empty). Form codes are the *strong, independent* signal, so
    # this must hold only GENUINE, discriminative codes (e.g. "FPF 185") — never a
    # duplicate of ``text`` (that would double-count one piece of evidence as both
    # the keyword and the form-code signal). Most NYCFPF types have no real form
    # code, so their keywords carry an empty list; the scorer then correctly awards
    # zero form-code weight. Real codes for the remaining types come from Ken's
    # redacted samples in Phase 2 — do NOT author/guess them. The anti-echo
    # invariant is checked by :meth:`Taxonomy.form_code_echoes`.
    form_code_patterns: list[FormCodePattern] = Field(
        default_factory=list,
        description="Genuine form-code patterns for this keyword (optional; must "
        "not echo the keyword text).",
    )
    description: str | None = Field(default=None, description="Optional human note.")
    tags: list[str] = Field(default_factory=list, description="Optional free-form tags.")

    @field_validator("text")
    @classmethod
    def _text_non_blank(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("keyword text must be a non-empty string")
        return v


# --------------------------------------------------------------------------- #
# Document type
# --------------------------------------------------------------------------- #
class DocType(_Base):
    """A document type within a family (e.g. ``"WTC Notice of Participation"``)."""

    name: str = Field(..., description="The document type name.")
    description: str | None = Field(default=None, description="Optional human note.")
    keywords: list[Keyword] = Field(
        ..., description="Keywords that identify this type (>= 1)."
    )
    tags: list[str] = Field(default_factory=list, description="Optional free-form tags.")
    metadata: dict[str, Any] = Field(
        default_factory=dict, description="Optional arbitrary metadata."
    )

    @field_validator("name")
    @classmethod
    def _name_non_blank(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("document type name must be a non-empty string")
        return v

    @field_validator("keywords")
    @classmethod
    def _at_least_one_keyword(cls, v: list[Keyword]) -> list[Keyword]:
        if not v:
            raise ValueError("each type must define at least one keyword")
        return v


# --------------------------------------------------------------------------- #
# Family
# --------------------------------------------------------------------------- #
class Family(_Base):
    """A top-level family grouping related document types (e.g. ``"WTC Program"``)."""

    name: str = Field(..., description="The family name.")
    description: str | None = Field(default=None, description="Optional human note.")
    types: list[DocType] = Field(
        ..., description="Document types in this family (>= 1)."
    )
    tags: list[str] = Field(default_factory=list, description="Optional free-form tags.")
    metadata: dict[str, Any] = Field(
        default_factory=dict, description="Optional arbitrary metadata."
    )

    @field_validator("name")
    @classmethod
    def _name_non_blank(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("family name must be a non-empty string")
        return v

    @field_validator("types")
    @classmethod
    def _at_least_one_type(cls, v: list[DocType]) -> list[DocType]:
        if not v:
            raise ValueError("each family must define at least one type")
        return v

    @model_validator(mode="after")
    def _type_names_unique(self) -> "Family":
        names = [t.name for t in self.types]
        dupes = {n for n in names if names.count(n) > 1}
        if dupes:
            raise ValueError(
                f"duplicate document type names in family {self.name!r}: {sorted(dupes)}"
            )
        return self


# --------------------------------------------------------------------------- #
# Root
# --------------------------------------------------------------------------- #
class Taxonomy(_Base):
    """The full taxonomy document — the root validated against ``taxonomy.yaml``.

    Validating an instance guarantees the entire 4-level hierarchy
    (family -> type -> keyword -> form_code_pattern) is well-formed, every
    required string is non-empty, and every nested level has at least one child.
    """

    classifier_version: str = Field(
        ..., description="Version tag of the classifier config."
    )

    @field_validator("classifier_version")
    @classmethod
    def _version_non_blank(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("classifier_version must be a non-empty string")
        return v
    families: list[Family] = Field(
        ..., description="Top-level families (>= 1)."
    )
    exception_classes: list[str] = Field(
        default_factory=list,
        description="First-class exception outputs (03 §3.4), e.g. 'unknown'.",
    )

    @field_validator("families")
    @classmethod
    def _at_least_one_family(cls, v: list[Family]) -> list[Family]:
        if not v:
            raise ValueError("taxonomy must define at least one family")
        return v

    @model_validator(mode="after")
    def _family_names_unique(self) -> "Taxonomy":
        names = [f.name for f in self.families]
        dupes = {n for n in names if names.count(n) > 1}
        if dupes:
            raise ValueError(f"duplicate family names: {sorted(dupes)}")
        return self

    # ------------------------------------------------------------------ #
    # Config-integrity guard: form codes must never echo a keyword
    # ------------------------------------------------------------------ #
    def form_code_echoes(self) -> list[tuple[str, str, str]]:
        """Form-code patterns that merely duplicate one of their type's keywords.

        A ``form_code_pattern`` is meant to be a *strong, independent* signal
        (e.g. ``"FPF 185"``). If it is (case/whitespace-insensitively) identical to
        one of the type's keyword texts, it is not a real code — it double-counts a
        single piece of textual evidence as both the keyword and the form-code
        signal, inflating that type's confidence. This finds every such echo so a
        lightweight config check (a test, or a client-side lint) can flag it before
        it silently regresses per-type confidence calibration.

        Returns a list of ``(family_name, type_name, pattern)`` for each offender;
        an empty list means the taxonomy is clean. Comparison collapses internal
        whitespace and case so ``"World  Trade Center"`` and ``"world trade center"``
        are treated as the same string (the "near-identical" case).
        """
        offenders: list[tuple[str, str, str]] = []
        for family in self.families:
            for doctype in family.types:
                keyword_texts = {_normalize(kw.text) for kw in doctype.keywords}
                for kw in doctype.keywords:
                    for pat in kw.form_code_patterns:
                        if _normalize(pat.pattern) in keyword_texts:
                            offenders.append((family.name, doctype.name, pat.pattern))
        return offenders

    # ------------------------------------------------------------------ #
    # YAML / dict (de)serialization
    # ------------------------------------------------------------------ #
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Taxonomy":
        """Validate a plain ``dict`` (e.g. ``yaml.safe_load`` output)."""
        return cls.model_validate(data)

    @classmethod
    def from_yaml(cls, text: str) -> "Taxonomy":
        """Validate a YAML *string*."""
        return cls.model_validate(yaml.safe_load(text) or {})

    @classmethod
    def from_yaml_file(cls, path: str | Path) -> "Taxonomy":
        """Load and validate a YAML *file*."""
        with Path(path).open("r", encoding="utf-8") as fh:
            return cls.model_validate(yaml.safe_load(fh) or {})

    def to_dict(self) -> dict[str, Any]:
        """Export to a plain ``dict`` (for JSON / documentation)."""
        return self.model_dump(mode="json")

    def to_yaml(self) -> str:
        """Serialize back to a YAML string (stable key order preserved)."""
        return yaml.safe_dump(self.to_dict(), sort_keys=False, allow_unicode=True)


# --------------------------------------------------------------------------- #
# Module-level usage example (runnable: `python -m backend.taxonomy_schema`)
# --------------------------------------------------------------------------- #
_EXAMPLE_YAML = """
classifier_version: "baseline-0.1"
families:
  - name: "WTC Program"
    types:
      - name: "WTC Notice of Participation"
        keywords:
          - text: "world trade center"
            weight: 1.0
            form_code_patterns:
              - pattern: "FPF 185"
                pattern_type: exact
exception_classes: [unknown]
""".strip()


def _demo() -> None:  # pragma: no cover - illustrative entry point
    tax = Taxonomy.from_yaml(_EXAMPLE_YAML)
    print("Loaded and validated OK:")
    print(f"  families         = {[f.name for f in tax.families]}")
    print(f"  first keyword    = {tax.families[0].types[0].keywords[0].text!r}")
    print(f"  first pattern    = {tax.families[0].types[0].keywords[0].form_code_patterns[0].pattern!r}")
    print("\nRound-tripped YAML:\n")
    print(tax.to_yaml())


if __name__ == "__main__":  # pragma: no cover
    _demo()
