"""Pydantic schema authority for ``config/settings.yaml`` (G-4).

A single validation model for all runtime settings. It has two jobs:

* **Validate** ``settings.yaml`` at startup and collect **every** invalid field
  into one error rather than failing on the first (G-4 Task 3 / TC-G4-03).
  Pydantic aggregates all field errors in a single ``ValidationError``; the
  loader turns that into one :class:`~backend.errors.SettingsConfigError`.
* **Document** — this module is the source the config-reference generator
  (``scripts/gen_config_reference.py``) reads: every field carries a
  ``Field(description=...)``, so the reference in ``docs/CONFIG_REFERENCE.md`` is
  generated from these docstrings, never hand-maintained (G-4 Task 2).

The validated schema is then *projected* onto the lightweight dataclasses in
:mod:`backend.config` that the pipeline stages actually consume — exactly the
pattern the taxonomy already uses (Pydantic validates; dataclasses are what the
code runs against). Regex pattern lists stay as raw strings here and are compiled
during projection, so a bad regex still surfaces as the historical ``ValueError``
and ``re.Pattern`` objects never need to live in a Pydantic model.

The taxonomy is validated separately by :mod:`backend.taxonomy_schema` (it is a
large, deeply-nested document with its own file and env var); this module covers
everything in ``settings.yaml``.
"""
from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator


# --------------------------------------------------------------------------- #
# Reusable validated types
# --------------------------------------------------------------------------- #
def _reject_bool(v):
    """Reject booleans for numeric fields.

    ``bool`` is an ``int`` subclass, so ``True``/``False`` would otherwise slip
    through numeric coercion as ``1.0``/``0.0`` — a silent mis-config. This keeps
    the historical explicit rejection (test_config.test_boolean_threshold_rejected).
    """
    if isinstance(v, bool):
        raise ValueError("must be a number in [0.0, 1.0], not a boolean")
    return v


#: A confidence/threshold value in the inclusive unit interval [0.0, 1.0].
UnitInterval = Annotated[float, BeforeValidator(_reject_bool), Field(ge=0.0, le=1.0)]

#: A non-negative weight (>= 0).
NonNegFloat = Annotated[float, BeforeValidator(_reject_bool), Field(ge=0.0)]


def _require_mapping(v):
    """Coerce ``None`` -> ``{}`` and reject non-mapping shapes with a clear message."""
    if v is None:
        return {}
    if not isinstance(v, dict):
        raise ValueError(
            "must be a mapping of document_type -> threshold in [0.0, 1.0]"
        )
    return v


#: ``{document_type: threshold}`` overrides; each value in [0.0, 1.0] (D-4).
PerTypeThresholds = Annotated[dict[str, UnitInterval], BeforeValidator(_require_mapping)]


class _Section(BaseModel):
    """Base for every settings section: reject unknown keys so a typo is a loud
    error (e.g. ``confidence_treshold``), not a silently-ignored setting."""

    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------- #
# classify (C3)
# --------------------------------------------------------------------------- #
class ClassifyWeightsSchema(_Section):
    """Baseline classifier signal weights (B-1, 03 §3.2).

    The weighted sum ``keyword*w_k + form_code*w_f + layout*w_l`` is the page's
    confidence. Weights should sum to 1.0 so the score is already normalized; the
    classifier clamps to [0, 1] defensively if they do not.
    """

    keyword: NonNegFloat = Field(
        default=0.6, description="Weight of the keyword-hit-fraction signal."
    )
    form_code: NonNegFloat = Field(
        default=0.3, description="Weight of the (binary) form-code-present signal."
    )
    layout: NonNegFloat = Field(
        default=0.1, description="Weight of the header/layout corroboration signal."
    )


class ClassifySchema(_Section):
    """C3 classifier settings (``classify:``)."""

    min_confidence: UnitInterval = Field(
        default=0.15,
        description="Minimum confidence floor (03 §3.4): below it a page is "
        "labelled 'unknown'. A LOW bar, distinct from routing.confidence_threshold.",
    )
    weights: ClassifyWeightsSchema = Field(
        default_factory=ClassifyWeightsSchema,
        description="Baseline classifier signal weights (keyword/form_code/layout).",
    )
    max_alternatives: int = Field(
        default=3,
        ge=0,
        description="How many runner-up types to surface for review (04 §4.1: "
        "at least the top 2).",
    )
    fuzzy_keywords: bool = Field(
        default=False,
        description="Match keywords by fuzzy similarity instead of exact substring "
        "(helps noisy OCR of handwritten/scanned pages, e.g. 'Disdoly Retirement' "
        "≈ 'Disability Retirement'). OFF by default so exact-match behaviour is "
        "unchanged; turn on for handwriting-heavy batches.",
    )
    impl: str | None = Field(
        default=None,
        pattern="^(baseline|ml|vision)$",
        description="R-1: which C3 engine runs — 'baseline' (rules), 'ml' (ML/LLM), "
        "or 'vision' (page-image). This is the CONFIG source in the selection "
        "precedence: an explicit argument and the CLASSIFIER_IMPL environment "
        "variable both outrank it. null (default) = unset, so 'baseline' applies.",
    )
    fuzzy_threshold: UnitInterval = Field(
        default=0.72,
        description="Minimum per-keyword fuzzy similarity (0..1, difflib ratio) to "
        "count as a hit when fuzzy_keywords is on. High enough that only "
        "confidently-recovered phrases match; mangled OCR stays 'unknown' -> review.",
    )


# --------------------------------------------------------------------------- #
# segment (C4)
# --------------------------------------------------------------------------- #
class SegmentContinuitySchema(_Section):
    """Grouping-confidence contributions for a same-type continuation (C-2).

    Each is compared against ``split_confidence_threshold``: at the default 0.5
    only page-number continuity is strong enough to merge on its own; header /
    form-code are weaker corroboration an admin opts into by lowering the threshold.
    """

    page_number: UnitInterval = Field(
        default=1.0, description="Confidence when 'X of Y' follows 'X-1 of Y'."
    )
    repeated_header: UnitInterval = Field(
        default=0.4, description="Confidence when the header band repeats."
    )
    shared_form_code: UnitInterval = Field(
        default=0.3, description="Confidence when a form-code candidate is shared."
    )


class SegmentSchema(_Section):
    """C4 segmentation settings (``segment:``; spec 'segmentation' section)."""

    blank_text_threshold: int = Field(
        default=20,
        ge=0,
        description="Pages with fewer non-whitespace chars are blank/separator "
        "pages and always break an instance (C-1).",
    )
    split_confidence_threshold: UnitInterval = Field(
        default=0.5,
        description="Continuity confidence below which a same-type page starts a "
        "NEW instance and is flagged boundary_ambiguous (C-2 conservative bias).",
    )
    separator_markers: list[str] = Field(
        default_factory=lambda: [
            "separator",
            "divider",
            "do not scan",
            "intentionally left blank",
        ],
        description="Phrases (case-insensitive) that mark an explicit divider sheet.",
    )
    separator_max_words: int = Field(
        default=6,
        ge=1,
        description="Max word count for a short page to count as a separator sheet "
        "(longer pages that merely mention a marker are not separators).",
    )
    continuity_weights: SegmentContinuitySchema = Field(
        default_factory=SegmentContinuitySchema,
        description="Grouping-confidence contributions compared to "
        "split_confidence_threshold.",
    )


# --------------------------------------------------------------------------- #
# routing (C6 / D-3 / D-4)
# --------------------------------------------------------------------------- #
class RoutingSchema(_Section):
    """C6 routing rules (``routing:``)."""

    confidence_threshold: UnitInterval = Field(
        default=0.40,
        description="Pages at or above this auto-approve; below go to review (D-3). "
        "Provisional pilot default calibrated to the baseline classifier's real "
        "score range; the real per-type thresholds are set with the "
        "client in Phase 1. See config/settings.yaml for the full rationale.",
    )
    per_type_thresholds: PerTypeThresholds = Field(
        default_factory=dict,
        description="Per-document-type auto-approve overrides, each in [0.0, 1.0] "
        "(D-4); checked before the global threshold.",
    )
    always_review_families: list[str] = Field(
        default_factory=list,
        description="Families always sent to review regardless of confidence.",
    )
    always_review_types: list[str] = Field(
        default_factory=list,
        description="Document types always sent to review regardless of confidence "
        "(D-3 ALWAYS_REVIEW_TYPES).",
    )
    always_review_exceptions: list[str] = Field(
        default_factory=list,
        description="Exception classes always sent to review (e.g. unknown, mixed).",
    )
    ambiguous_type_pairs: list[list[str]] = Field(
        default_factory=lambda: [["Physician Statement", "Medical Evidence"]],
        description="Pairs of near-duplicate types the baseline cannot reliably "
        "separate. A page predicted as either member routes to review "
        "(reason ambiguous_type) when the A-vs-B call can't be trusted — the "
        "existing safety net, pending the client's merge/split decision. Each "
        "entry must name exactly two document types.",
    )
    ambiguous_margin: UnitInterval = Field(
        default=0.10,
        description="Confidence gap (in [0,1]) within which the other member of an "
        "ambiguous pair counts as a near-tie competitor to the top prediction.",
    )

    @model_validator(mode="after")
    def _ambiguous_pairs_have_two_members(self) -> "RoutingSchema":
        for pair in self.ambiguous_type_pairs:
            if len(pair) != 2 or any(not str(m).strip() for m in pair):
                raise ValueError(
                    f"each ambiguous_type_pairs entry must name exactly two "
                    f"non-empty document types, got {pair!r}"
                )
        return self


# --------------------------------------------------------------------------- #
# pii (D-2)
# --------------------------------------------------------------------------- #
class PIISchema(_Section):
    """Member-PII extraction policy (``pii:``). OFF by default (04 §PII, 07)."""

    enabled: bool = Field(
        default=False,
        description="Master switch (ENABLE_PII_EXTRACTION). While false the "
        "extractor is a no-op and PII is stripped from exports.",
    )
    extract_member_identifier: bool = Field(
        default=False,
        description="Extract member_identifier (only when enabled is also true).",
    )
    extract_member_name: bool = Field(
        default=False,
        description="Extract member_name (only when enabled is also true).",
    )
    access_role: str = Field(
        default="pii_reader",
        description="Role the export layer requires before PII is included.",
    )
    patterns: dict[str, list[str]] = Field(
        default_factory=dict,
        description="Regex groups 'identifier' and 'name' (capturing group 1 is "
        "the value kept). Defaults applied per-group when omitted.",
    )


# --------------------------------------------------------------------------- #
# extraction (L-3) — optional per-type key-field extraction
# --------------------------------------------------------------------------- #
class ExtractionTypeSchema(_Section):
    """Key-field extraction policy for ONE document type (``extraction[type]``; L-3).

    A type absent from ``extraction`` — or present with ``enabled: false`` — gets no
    key-field extraction (fail-closed). Each field name in ``fields`` must map to a
    built-in extractor; an unknown name fails startup validation (not a silent
    no-op). ``extra="forbid"`` (via ``_Section``) makes a typo like ``field:`` loud.
    """

    enabled: bool = Field(
        default=False,
        description="Run key-field extraction for this document type. Default false "
        "= no extraction (fail-closed).",
    )
    fields: list[str] = Field(
        default_factory=list,
        description="Approved field names to extract for this type. Known fields: "
        "document_date, form_code (reused from C2 layout signals, never PII); "
        "member_name, member_identifier (PII-adjacent — extracted only when the D-2 "
        "pii policy enables them). An unknown name is a startup error.",
    )


# --------------------------------------------------------------------------- #
# output (F-1)
# --------------------------------------------------------------------------- #
class OutputSchema(_Section):
    """Output formats (``output:``)."""

    formats: list[str] = Field(
        default_factory=lambda: ["csv", "jsonl"],
        description="Record export formats to write (04 §4.3): any of csv, jsonl.",
    )


# --------------------------------------------------------------------------- #
# paths
# --------------------------------------------------------------------------- #
class PathsSchema(_Section):
    """Input/output locations (``paths:``)."""

    input_dir: str = Field(default="test.docs", description="Default input folder of PDF blobs.")
    output_dir: str = Field(default="output", description="Default output folder.")
    audit_log: str = Field(
        default="output/pageiq.audit.log", description="JSONL PII-export audit log (D-2)."
    )
    audit_db: str = Field(
        default="output/audit.db",
        description="SQLite append-only, hash-chained audit log (E-3).",
    )
    corrections_db: str = Field(
        default="output/corrections.db",
        description="SQLite store of reviewer corrections (E-2).",
    )
    review_queue: str = Field(
        default="output/review_queue.jsonl", description="Review-queue export path (C7)."
    )


# --------------------------------------------------------------------------- #
# extract / ocr (C2 / A-2)
# --------------------------------------------------------------------------- #
class ExtractSchema(_Section):
    """C2 extract + OCR settings (``extract:``; spec 'ocr' section)."""

    ocr_min_quality: UnitInterval = Field(
        default=0.55,
        description="OCR pages scoring below this are flagged 'unreadable' -> review.",
    )
    native_min_chars: int = Field(
        default=10,
        ge=1,
        description="Embedded-text chars at/above which a page is read natively "
        "(fewer -> OCR fallback).",
    )
    tesseract_cmd: str | None = Field(
        default=None,
        description="Explicit path to the Tesseract binary when not on PATH "
        "(also honored via TESSERACT_CMD).",
    )
    ocr_render_scale: float = Field(
        default=2.0,
        gt=0.0,
        description="Page render scale for OCR rasterization (2.0 ≈ 144 dpi); "
        "higher improves OCR accuracy on small text but is slower.",
    )
    ocr_min_quality_handwritten: UnitInterval = Field(
        default=0.25,
        description="F-5: lower OCR-quality floor for DETECTED handwritten/mixed "
        "pages. Handwriting OCRs at inherently lower confidence than printed text, "
        "so it is judged against this floor (not ocr_min_quality) to avoid flagging "
        "legible handwriting as unreadable. Printed pages are unaffected.",
    )
    handwriting_fraction: UnitInterval = Field(
        default=0.5,
        description="F-5: a page whose share of low-confidence OCR words is at or "
        "above this is classed HANDWRITTEN. Measured printed≈0.0, handwritten≈0.75+.",
    )
    mixed_fraction: UnitInterval = Field(
        default=0.25,
        description="F-5: low-confidence-word share at/above which a page is MIXED "
        "(printed+handwritten) but below handwriting_fraction. Below this -> PRINTED.",
    )
    ocr_boost_handwriting: bool = Field(
        default=True,
        description="F-6: for DETECTED handwritten/mixed pages, retry OCR across "
        "several render scales + Tesseract PSM modes with light preprocessing and "
        "keep the best-classifying candidate. Off -> single-pass OCR. Printed pages "
        "are never boosted (their first pass already reads well).",
    )
    ocr_boost_scales: list[float] = Field(
        default=[2.0, 2.5],
        description="F-6: candidate render scales tried when boosting handwritten OCR "
        "(different scales suit different handwriting sizes).",
    )
    ocr_boost_psm_modes: list[int] = Field(
        default=[3, 11, 12],
        description="F-6: Tesseract page-segmentation modes tried when boosting "
        "(3=auto, 11/12=sparse text — sparse suits irregular handwritten forms).",
    )
    ocr_boost_preprocess: bool = Field(
        default=True,
        description="F-6: also try a grayscale + autocontrast preprocessed variant "
        "of each rendered page when boosting handwritten OCR.",
    )
    ink_red_threshold: int = Field(
        default=0,
        ge=0,
        le=255,
        description="F-7: red-channel cut for the blue/black-ink binarization variant. "
        "0 = adaptive (Otsu per image, recommended); 1..255 forces a fixed threshold "
        "for a deployment with unusual scans.",
    )
    contrast_red_factor: float = Field(
        default=3.0,
        ge=1.0,
        le=10.0,
        description="F-9: contrast multiplier for the red-channel faint-ink rescue "
        "variant. FAINT blue-ink scans are lost by grayscale/autocontrast and the Otsu "
        "threshold; boosting red-channel contrast by this factor recovers the strokes "
        "for both Tesseract and TrOCR. 3.0 measured on a real faint scan; higher = more "
        "aggressive.",
    )
    ocr_min_resolution: int = Field(
        default=0,
        ge=0,
        le=8000,
        description="F-8: upscale a boosted page so its SHORTER side is at least this "
        "many pixels before OCR (0 = off). Floors resolution on physically small "
        "scans that rasterise too small to read. Never downscales.",
    )
    ocr_correct_orientation: bool = Field(
        default=False,
        description="F-8: correct 90/180/270° page rotation before OCR using "
        "Tesseract OSD (best-effort; needs the 'osd' traineddata). Off by default.",
    )
    ocr_deskew: bool = Field(
        default=False,
        description="F-8: correct small scan skew before OCR via a Pillow projection-"
        "profile search (±8°). Off by default.",
    )
    handwriting_ocr_engine: str = Field(
        default="tesseract",
        pattern="^(tesseract|none|trocr)$",
        description="F-7: OCR engine for DETECTED handwritten/mixed pages. "
        "'tesseract'/'none' = no specialised recogniser (multi-PSM boost only); "
        "'trocr' = use a LOCAL TrOCR handwritten model when its weights + torch are "
        "present, else fall back to Tesseract. Override: HANDWRITING_OCR_ENGINE.",
    )
    trocr_weights_path: str | None = Field(
        default=None,
        description="F-7: local directory holding the TrOCR model snapshot "
        "(processor + weights). Loaded offline (local_files_only); never downloaded "
        "(G-2). None -> TrOCR unavailable, handwriting uses Tesseract.",
    )
    trocr_device: str = Field(
        default="auto",
        pattern="^(auto|cuda|cpu)$",
        description="F-7: TrOCR inference device — auto (CUDA if available else CPU), "
        "cuda, or cpu.",
    )
    trocr_detect_psm: int = Field(
        default=11,
        ge=0,
        le=13,
        description="F-7: Tesseract page-seg mode used to DETECT text lines for TrOCR "
        "(TrOCR reads one line at a time and has no detector). 11 = sparse text.",
    )
    trocr_max_lines: int = Field(
        default=40,
        ge=1,
        le=500,
        description="F-7: max text lines TrOCR reads per page (caps runtime on a "
        "noisy detection).",
    )
    trocr_max_new_tokens: int = Field(
        default=64,
        ge=8,
        le=512,
        description="F-7: max tokens TrOCR generates PER LINE. Overrides the "
        "transformers default (21), which silently truncates long handwritten title "
        "lines and drops the keywords the classifier needs (-> 'unknown'). A line is "
        "one row of text, so 64 is generous headroom without exploding runtime.",
    )
    patterns: dict[str, list[str]] = Field(
        default_factory=dict,
        description="Layout-signal regex groups: form_code, revision, signature, "
        "notary, page_x_of_y (case-insensitive). Defaults applied per-group when omitted.",
    )


# --------------------------------------------------------------------------- #
# auth (Epic M — Identity & Access)
# --------------------------------------------------------------------------- #
class AuthSchema(_Section):
    """Identity & Access settings (``auth:``; Epic M).

    The app's front door. ``user_db`` and ``idle_timeout_minutes`` are consumed by
    the T1 session layer (session-based login/logout + configurable idle timeout,
    AC7). ``access_audit_db``, ``lockout_threshold``, and ``lockout_minutes`` are
    declared here with sane defaults (per the story's §0.6 config block) so the
    whole section lands in one place and the config reference documents it; the
    lockout accounting and the global access-audit log that read them arrive with a
    later task (T7) — they are configuration, not yet behavior.
    """

    user_db: str = Field(
        default="var/users.db",
        description="SQLite store of accounts + server-side sessions (app-global; "
        "the DOCSORT_USER_DB env var overrides it).",
    )
    access_audit_db: str = Field(
        default="var/access_audit.db",
        description="Global access/account audit log (same hash-chained substrate as "
        "the per-run audit; consumed by a later task).",
    )
    idle_timeout_minutes: int = Field(
        default=30,
        ge=1,
        description="Minutes of inactivity after which a session expires (AC7).",
    )
    lockout_threshold: int = Field(
        default=5,
        ge=1,
        description="Consecutive failed sign-ins before an account is locked "
        "(consumed by a later task; AC6).",
    )
    lockout_minutes: int = Field(
        default=15,
        ge=1,
        description="Minutes an account stays locked after too many failures "
        "(consumed by a later task; AC6).",
    )


# --------------------------------------------------------------------------- #
# scoring (G-3 / plan #40)
# --------------------------------------------------------------------------- #
class ScoringSchema(_Section):
    """G-3 scoring-harness settings (``scoring:``).

    The accuracy targets the score report flags against ("Flag types below
    target for client review"). Per 06 §6.3 the real values are set with the
    client in Phase 1 — the default is a placeholder to make the report useful
    on the synthetic set.
    """

    accuracy_target: UnitInterval = Field(
        default=0.8,
        description="Per-type accuracy at/above this passes; below it the type is "
        "flagged for client review in the score report (06 §6.3 — TBC in Phase 1).",
    )
    per_type_targets: dict[str, UnitInterval] = Field(
        default_factory=dict,
        description="Optional per-document-type target overrides "
        "({type name -> target in [0,1]}); unlisted types use accuracy_target.",
    )


# --------------------------------------------------------------------------- #
# delivery (Epic N — End-State Delivery / N-COMBINED)
# --------------------------------------------------------------------------- #
class HandoffSchema(_Section):
    """Direct hand-off settings (``delivery.handoff:``; Epic N / N-COMBINED-2 §0.6).

    How the finished delivery package is delivered to the client's ingestion
    process. Config, not code. The demo enables the **watched-folder** connector
    only (copy the package to an allowlisted on-prem path); the network connectors
    ship declared-but-disabled so the demo can never deliver off-prem (N-COMBINED-2
    §0.3 / AC7).
    """

    connector: str = Field(
        default="watched_folder",
        pattern="^(watched_folder|api_push|repository_connector)$",
        description="Hand-off connector: 'watched_folder' copies the package tree/zip "
        "to an on-prem path; 'api_push'/'repository_connector' are pluggable but ship "
        "disabled for the demo (on-prem constraint, N-COMBINED-2 §0.3).",
    )
    destination: str = Field(
        default="./tmp/handoff",
        min_length=1,
        description="watched_folder target — a local or mounted on-prem path the "
        "package is copied into (created if absent). Must be inside "
        "allowed_destinations (AC7).",
    )
    enabled: bool = Field(
        default=True,
        description="Master switch for hand-off. The watched-folder connector ships "
        "enabled; a network connector must be explicitly enabled AND allowlisted "
        "(N-COMBINED-2 §0.3).",
    )
    allowed_destinations: list[str] = Field(
        default_factory=lambda: ["./tmp/handoff"],
        description="Allowlist of destinations a hand-off may write to. A destination "
        "outside this list is refused loudly (AC7) — the demo cannot deliver off-prem.",
    )
    on_success_move: bool = Field(
        default=False,
        description="After a successful copy, true = move (retire) the package from the "
        "output dir; false = leave the built package in place (copy).",
    )
    overwrite: bool = Field(
        default=False,
        description="Refuse to clobber an existing hand-off directory at the "
        "destination unless true.",
    )


class DeliverySchema(_Section):
    """End-State Delivery settings (``delivery:``; Epic N / N-COMBINED §0.6).

    Naming/foldering and drop/hold behaviour are config, not code. Every §0.6 key
    the implemented delivery tasks consume is declared here.
    """

    drop_separators: bool = Field(
        default=True,
        description="Exclude blank/separator pages (those whose exception_reason is "
        "blank/separator) from the delivery package; every drop is still recorded so "
        "the manifest accounts for it (N-COMBINED AC2). Set false to keep such pages "
        "in the split output.",
    )
    needs_review_policy: str = Field(
        default="hold",
        pattern="^(hold|include_flagged)$",
        description="How to treat a document instance that still contains a "
        "needs_review page before packaging (N-COMBINED AC3): 'hold' keeps it OUT of "
        "the final package until resolved; 'include_flagged' ships it but marks it "
        "flagged — never silently as resolved/final.",
    )
    naming_template: str = Field(
        default="{family}/{type}/{document_date}_{form_code}_{instance_id}.pdf",
        min_length=1,
        description="Output path convention for each document, rendered from record "
        "fields (N-COMBINED AC4). Placeholders: {family}, {type}, {document_date}, "
        "{form_code}, {instance_id} (the record-field names document_family/"
        "document_type/document_instance_id also work). '/' defines folders; field "
        "values are sanitized and null fields use null_field_placeholder.",
    )
    null_field_placeholder: str = Field(
        default="NA",
        min_length=1,
        description="Rendered in place of a null/empty template field (e.g. a missing "
        "document_date or form_code) so a path never contains the literal 'None' or an "
        "empty segment that would collapse it (N-COMBINED §0.7 / AC4).",
    )
    sanitize_replacement: str = Field(
        default="_",
        description="Character(s) that replace illegal filename characters "
        "(<>:\"/\\|?* and control chars) in a rendered template field (N-COMBINED AC4).",
    )
    package_format: str = Field(
        default="folder",
        pattern="^(folder|zip)$",
        description="Delivery package layout (N-COMBINED T5): 'folder' writes a folder "
        "tree of the output PDFs; 'zip' writes a single package.zip of the same tree. "
        "Either way manifest.csv + manifest.jsonl (with a SHA-256 per PDF) sit beside "
        "it.",
    )
    handoff: HandoffSchema = Field(
        default_factory=HandoffSchema,
        description="Direct hand-off to the client's ingestion process (N-COMBINED-2 "
        "N-6).",
    )


# --------------------------------------------------------------------------- #
# vision (C3 vision classifier — CLASSIFIER_IMPL=vision)
# --------------------------------------------------------------------------- #
class VisionSchema(_Section):
    """C3 vision-classifier settings (``vision:``; used when CLASSIFIER_IMPL=vision).

    All fields are optional with safe defaults so the vision classifier runs on the
    deterministic offline mock backend out of the box (no torch, no weights, no
    network) and can be pointed at a pre-provisioned local model when one is
    available. Runtime model downloads are forbidden (G-2 offline guarantee).
    """

    backend: str = Field(
        default="auto",
        pattern="^(auto|transformer|mock)$",
        description="Embedding backend: 'auto' (transformer if torch + local weights "
        "present, else mock), 'transformer' (force real; degrades to mock on "
        "failure), or 'mock' (deterministic offline stand-in).",
    )
    model_name: str = Field(
        default="microsoft/dit-base",
        description="Vision-transformer architecture id (e.g. microsoft/dit-base, "
        "google/vit-base-patch16-224). Used only to load a LOCAL snapshot — never "
        "to download at runtime.",
    )
    weights_path: str | None = Field(
        default=None,
        description="Local directory holding the pre-provisioned model snapshot "
        "(config + weights + preprocessor). None -> transformer backend unavailable, "
        "falls back to mock.",
    )
    device: str = Field(
        default="auto",
        pattern="^(auto|cuda|cpu)$",
        description="Inference device: 'auto' (CUDA if available else CPU), 'cuda', "
        "or 'cpu'.",
    )
    embedding_dim: int = Field(
        default=384,
        ge=8,
        le=4096,
        description="Vector length for the mock backend and centroid space (the "
        "transformer backend reports its own native dimension).",
    )
    batch_size: int = Field(
        default=8, ge=1, le=256, description="Max page images embedded per forward pass."
    )
    render_scale: float = Field(
        default=2.0,
        gt=0.0,
        description="pypdfium2 render scale for the page image (2.0 ≈ 144 dpi).",
    )
    boundary_threshold: UnitInterval = Field(
        default=0.6,
        description="Cosine similarity below which consecutive pages are a document "
        "boundary (embedding-similarity boundary detector).",
    )
    min_confidence: UnitInterval = Field(
        default=0.15,
        description="Nearest-centroid confidence floor; below it a page is 'unknown' "
        "(mirrors classify.min_confidence's role for the vision path).",
    )


# --------------------------------------------------------------------------- #
# ml (R-1: C3 ML/LLM classifier — CLASSIFIER_IMPL=ml)
# --------------------------------------------------------------------------- #
class MLSchema(_Section):
    """C3 ML/LLM-classifier settings (``ml:``; used when CLASSIFIER_IMPL=ml).

    Every field has a safe default so the engine runs on the deterministic offline
    ``mock`` backend out of the box (no torch, no weights, no network) — the same
    posture as ``vision:``. The two production backends are opt-in:

    * ``local``    — a pre-provisioned model snapshot at ``weights_path``.
    * ``endpoint`` — a customer-approved private inference endpoint.

    Runtime model downloads are forbidden (G-2), and the endpoint backend refuses
    any URL outside ``allowed_endpoints`` so document content cannot leave the
    approved environment (R-1 AC-R1-4). The API key is read from the environment
    variable named by ``api_key_env`` and is never read from, or written to, this
    file (S-4).
    """

    backend: str = Field(
        default="mock",
        pattern="^(mock|local|endpoint)$",
        description="Inference backend: 'mock' (deterministic offline stand-in — the "
        "default, keeps CI and the --network=none check torch-free), 'local' (local "
        "model snapshot at weights_path), or 'endpoint' (customer-approved private "
        "inference endpoint).",
    )
    model_name: str = Field(
        default="local-doc-classifier",
        description="Model identifier recorded in classifier_version provenance and "
        "used to resolve a LOCAL snapshot. Never triggers a download.",
    )
    weights_path: str | None = Field(
        default=None,
        description="Local directory holding the pre-provisioned model snapshot "
        "(config + weights + tokenizer) for backend='local'. None -> the local "
        "backend is unavailable and the engine falls back to the baseline.",
    )
    device: str = Field(
        default="auto",
        pattern="^(auto|cuda|cpu)$",
        description="Inference device for backend='local': 'auto' (CUDA if available "
        "else CPU), 'cuda', or 'cpu'.",
    )
    endpoint_url: str | None = Field(
        default=None,
        description="Full URL of the private inference endpoint for "
        "backend='endpoint'. MUST also appear in allowed_endpoints or the engine "
        "refuses to start — this is the guarantee that no document content leaves "
        "the customer-approved environment (R-1).",
    )
    allowed_endpoints: list[str] = Field(
        default_factory=list,
        description="Allowlist of permitted inference origins ('scheme://host:port' "
        "or a full URL). Empty means NO endpoint is permitted — the endpoint backend "
        "fails closed. A non-private (public) host must be listed here explicitly and "
        "is logged as a warning on every startup.",
    )
    api_key_env: str | None = Field(
        default=None,
        description="Name of the ENVIRONMENT VARIABLE holding the endpoint's bearer "
        "token. The token itself is never stored in config, logs, metrics, or the "
        "audit trail (S-4). None -> the endpoint is called without authentication.",
    )
    timeout_seconds: float = Field(
        default=30.0,
        gt=0.0,
        le=600.0,
        description="Per-page inference timeout. A timeout is a fallback event (the "
        "baseline classifies that page), never a hang and never a failed run.",
    )
    max_alternatives: int = Field(
        default=3,
        ge=0,
        le=20,
        description="Maximum runner-up predictions returned per page (mirrors "
        "classify.max_alternatives for the ML path).",
    )
    min_confidence: UnitInterval = Field(
        default=0.15,
        description="Confidence floor; below it a page is 'unknown' (mirrors "
        "classify.min_confidence's role for the ML path).",
    )
    allow_unbenchmarked: bool = Field(
        default=False,
        description="Escape hatch for the R-1 enablement gate. False (default) means "
        "the engine REFUSES to start unless a stored benchmark artifact shows it "
        "beating the rules baseline on a held-out labelled set. True starts it "
        "anyway, logging a loud warning and writing an audit entry.",
    )
    benchmark_artifact_path: str = Field(
        default="benchmarks/benchmark_report.json",
        description="Path to the stored side-by-side benchmark artifact produced by "
        "'docsort bench'. Read by the enablement gate; must match the active "
        "(model, taxonomy) fingerprint.",
    )


# --------------------------------------------------------------------------- #
# duplicates (O-6) — cross-wave duplicate detection
# --------------------------------------------------------------------------- #
class DuplicatesSchema(_Section):
    """O-6 cross-wave duplicate detection (``duplicates:``).

    Detection is on by default because the story's guarantee — "the destination
    repository never receives the same document twice" — is not something an
    operator should have to remember to switch on. It is nevertheless **fully
    off-switchable**: with ``enabled: false`` no fingerprint is computed, recorded,
    or looked up, and the pipeline's output is byte-identical to its pre-O-6 output
    (AC-O6-10).

    A flagged page is always routed to a human and never silently dropped, so the
    cost of a false positive is reviewer time rather than a lost document — which is
    why ``on_duplicate`` defaults to ``review``.
    """

    enabled: bool = Field(
        default=True,
        description="Compute a content fingerprint per page and flag pages whose "
        "content was already seen (exception_reason=duplicate, routed to review). "
        "False disables the feature entirely — no fingerprints computed, recorded, or "
        "looked up, and output is byte-identical to pre-O-6 behaviour.",
    )
    near_enabled: bool = Field(
        default=True,
        description="Also flag NEAR-duplicates (a re-scan of the same physical page "
        "is a different byte stream but the same document, so exact hashing alone "
        "misses it). False = exact content-hash matching only.",
    )
    near_threshold: UnitInterval = Field(
        default=0.88,
        description="Minimum fingerprint agreement (0..1) for a near-duplicate match. "
        "Identical text = 1.0; a re-scan with light OCR divergence typically lands "
        "0.90-0.97; two different pages of the same form type land well below 0.85. "
        "Raising toward 1.0 misses re-scans; below ~0.85 starts flagging "
        "same-template different-content pages. See backend/duplicates.py.",
    )
    scope: str = Field(
        default="global",
        pattern="^(wave|global)$",
        description="Matching scope: 'global' (default) compares against every page "
        "ever fingerprinted, across all waves — the cross-wave guarantee; 'wave' "
        "restricts matching to the current wave, for a deployment that treats each "
        "wave as an independent delivery.",
    )
    on_duplicate: str = Field(
        default="review",
        pattern="^(review|exclude)$",
        description="What to do with a detected duplicate: 'review' (default) flags it "
        "and routes it to a human, who can clear a false positive; 'exclude' also "
        "flags it but keeps it out of the delivery package without review. Either "
        "way the page is recorded, linked to its prior instance, and accounted for in "
        "reconciliation — it is never silently discarded.",
    )


# --------------------------------------------------------------------------- #
# retention (S-5) — storage governance
# --------------------------------------------------------------------------- #
class RetentionClassSchema(_Section):
    """Retention policy for ONE artifact class (S-5).

    ``enabled`` defaults to ``False`` so the policy FAILS CLOSED: a class omitted
    from config — or the whole ``retention:`` section left out — means 'never
    auto-delete this class', rather than silently deleting because config was
    incomplete. ``retention_days`` must be a whole number >= 1; zero or negative is
    a startup validation error, never a runtime surprise that could wipe everything
    immediately.
    """

    enabled: bool = Field(
        default=False,
        description="Enforce retention for this class. Default False = keep "
        "indefinitely (fail-closed).",
    )
    retention_days: int = Field(
        default=365,
        ge=1,
        description="Delete artifacts of this class older than this many days.",
    )


class RetentionSchema(_Section):
    """S-5 — per-artifact-class retention windows (storage governance).

    Each class is configured independently. Manifests and the audit trail are
    deliberately NOT represented here and can never be deleted by the retention
    job — that exclusion is a hard-coded guard in :mod:`backend.retention`, not a
    config value, so a config error (or a malicious config) can never reach them.
    Unknown class keys are rejected at startup (``extra='forbid'`` via ``_Section``).
    """

    run_artifacts: RetentionClassSchema = Field(
        default_factory=RetentionClassSchema,
        description="Per-run pipeline outputs (page records, exports, review "
        "queue). Manifests + audit trail are excluded in code.",
    )
    thumbnails: RetentionClassSchema = Field(
        default_factory=RetentionClassSchema,
        description="Per-page preview images generated for the review UI.",
    )
    packages: RetentionClassSchema = Field(
        default_factory=RetentionClassSchema,
        description="Bundled hand-off deliverables (package.zip / per-document "
        "PDFs). The package manifest + reconciliation are excluded in code.",
    )


# --------------------------------------------------------------------------- #
# observability (S-1 — health, metrics, structured logging)
# --------------------------------------------------------------------------- #
class ObservabilitySchema(_Section):
    """S-1 — operational observability (``observability:``).

    Health checks and the metrics endpoint need no configuration (a probe is a
    probe); what a deployment does need to control is **log output** — its
    format, its verbosity, and how aggressively values are scrubbed before they
    are written.

    Note what is NOT configurable: PII redaction cannot be switched off. The
    ``redact_patterns`` key only *adds* site-specific patterns to the built-in
    set (:mod:`backend.observability.redact`). A config file must never be able
    to disable the guarantee that no document content reaches a log.
    """

    log_format: str = Field(
        default="json",
        pattern="^(json|text)$",
        description="Log line format: 'json' (one JSON object per line, for log "
        "aggregators — the deployment default) or 'text' (human-readable console, "
        "for local development). PII scrubbing applies to both.",
    )
    log_level: str = Field(
        default="INFO",
        pattern="^(?i:DEBUG|INFO|WARNING|ERROR|CRITICAL)$",
        description="Root log level. Overridden by the PAGEIQ_LOG_LEVEL env var "
        "so an operator can raise verbosity without editing config.",
    )
    metrics_enabled: bool = Field(
        default=True,
        description="Serve GET /metrics. Disable only where a Prometheus endpoint "
        "is prohibited; health checks are unaffected.",
    )
    max_field_chars: int = Field(
        default=200,
        ge=20,
        le=2000,
        description="Hard cap on any single logged string. The backstop against "
        "unstructured document text reaching a log: operational values (ids, "
        "statuses, error classes) fit well under it, a page of text does not. "
        "Longer values are truncated with an explicit marker.",
    )
    redact_patterns: list[str] = Field(
        default_factory=list,
        description="ADDITIONAL regexes redacted from every log line, on top of "
        "the built-in SSN / member-id / name / email / phone patterns. For "
        "site-specific identifiers (a claim-number format, say). Cannot disable "
        "the built-ins — redaction is not an opt-out.",
    )


# --------------------------------------------------------------------------- #
# root
# --------------------------------------------------------------------------- #
class SettingsSchema(_Section):
    """The full ``settings.yaml`` document — the validated root (G-4)."""

    classify: ClassifySchema = Field(
        default_factory=ClassifySchema, description="C3 classifier settings."
    )
    vision: VisionSchema = Field(
        default_factory=VisionSchema,
        description="C3 vision-classifier settings (CLASSIFIER_IMPL=vision).",
    )
    ml: MLSchema = Field(
        default_factory=MLSchema,
        description="C3 ML/LLM-classifier settings (CLASSIFIER_IMPL=ml).",
    )
    segment: SegmentSchema = Field(
        default_factory=SegmentSchema, description="C4 segmentation settings."
    )
    routing: RoutingSchema = Field(
        default_factory=RoutingSchema, description="C6 routing rules."
    )
    pii: PIISchema = Field(default_factory=PIISchema, description="PII extraction policy.")
    extraction: dict[str, ExtractionTypeSchema] = Field(
        default_factory=dict,
        description="L-3 optional key-field extraction, keyed by document_type "
        "(case-insensitive). For a configured, enabled type the listed fields are "
        "extracted after classification and surfaced — each with its own confidence "
        "— into the migration feed's extracted_fields block. Empty = off everywhere. "
        "PII-adjacent fields obey the pii policy above (reused, not a second gate).",
    )
    output: OutputSchema = Field(
        default_factory=OutputSchema, description="Output formats."
    )
    paths: PathsSchema = Field(default_factory=PathsSchema, description="Input/output paths.")
    extract: ExtractSchema = Field(
        default_factory=ExtractSchema, description="C2 extract + OCR settings."
    )
    scoring: ScoringSchema = Field(
        default_factory=ScoringSchema, description="G-3 scoring-harness targets."
    )
    auth: AuthSchema = Field(
        default_factory=AuthSchema, description="Identity & Access settings (Epic M)."
    )
    delivery: DeliverySchema = Field(
        default_factory=DeliverySchema,
        description="End-State Delivery settings (Epic N / N-COMBINED).",
    )
    duplicates: DuplicatesSchema = Field(
        default_factory=DuplicatesSchema,
        description="O-6 cross-wave duplicate + near-duplicate detection.",
    )
    retention: RetentionSchema = Field(
        default_factory=RetentionSchema,
        description="S-5 artifact retention windows (storage governance).",
    )
    observability: ObservabilitySchema = Field(
        default_factory=ObservabilitySchema,
        description="S-1 health/metrics/structured-logging settings.",
    )

    @model_validator(mode="before")
    @classmethod
    def _none_sections_to_defaults(cls, data):
        """A section written as ``routing:`` (null value) means 'use defaults' —
        normalize ``None`` section values to ``{}`` (the historical lenient
        behavior of ``data.get(section, {}) or {}``)."""
        if isinstance(data, dict):
            return {k: ({} if v is None else v) for k, v in data.items()}
        return data
