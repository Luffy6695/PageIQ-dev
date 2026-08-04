"""Configuration loading.

Taxonomy, confidence threshold, always-review rules, and PII policy are all
**configuration, not code** (docs/context spec: 00 §constraint 4, 03, 05 C10).
The client controls document definitions; nothing here is hardcoded.

The taxonomy file is structurally validated by the Pydantic models in
``backend.taxonomy_schema`` (4-level hierarchy: family -> type -> keyword ->
form_code_pattern). :func:`load_taxonomy` runs that validation and then projects
the validated tree onto the lightweight dataclasses the pipeline stages consume,
flattening each type's keyword/pattern objects back into the plain
``keywords`` / ``form_codes`` string lists the baseline classifier expects.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import yaml
from pydantic import ValidationError

from backend.errors import SettingsConfigError, TaxonomyConfigError
from backend.settings_schema import (
    ExtractSchema,
    PIISchema,
    RoutingSchema,
    SettingsSchema,
)
from backend.taxonomy_schema import Taxonomy as TaxonomySchema

if TYPE_CHECKING:  # annotation only — avoids an import cycle at runtime
    from backend.classify.embeddings import VisionConfig
    from backend.classify.ml_backends import MLConfig


def _default_vision_config() -> "VisionConfig":
    """Build a default :class:`VisionConfig` via a local import (cycle-safe).

    ``backend.classify.embeddings`` has no backend-package dependency, but
    importing the *submodule* would execute ``backend.classify.__init__`` (which
    imports the factory -> baseline -> this module). Importing lazily here defers
    that until after both modules are defined.
    """
    from backend.classify.embeddings import VisionConfig as _VisionConfig

    return _VisionConfig()


def _default_ml_config() -> "MLConfig":
    """Build a default :class:`MLConfig` via a local import (cycle-safe).

    Same rationale as :func:`_default_vision_config` — ``ml_backends`` is itself
    dependency-free, but reaching it through the ``backend.classify`` package would
    cycle back here.
    """
    from backend.classify.ml_backends import MLConfig as _MLConfig

    return _MLConfig()


class _StrictSafeLoader(yaml.SafeLoader):
    """A ``SafeLoader`` that rejects duplicate mapping keys.

    Plain ``yaml.safe_load`` silently keeps the *last* value for a duplicated
    key, so a config typo (two ``name:`` under one node, a family listed twice)
    silently drops a definition. For a fail-fast config loader that is exactly
    the kind of error we must surface, so we raise instead of last-wins.
    """


def _no_duplicate_keys(loader: _StrictSafeLoader, node) -> dict:
    mapping: dict = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=True)
        if key in mapping:
            raise yaml.YAMLError(f"duplicate key {key!r} in mapping")
        mapping[key] = loader.construct_object(value_node, deep=True)
    return mapping


_StrictSafeLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _no_duplicate_keys
)


# --------------------------------------------------------------------------- #
# Taxonomy (config/taxonomy.yaml) — docs/context/03_TAXONOMY.md
# --------------------------------------------------------------------------- #
@dataclass
class DocType:
    name: str
    form_codes: list[str] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)


@dataclass
class Family:
    name: str
    types: list[DocType] = field(default_factory=list)


@dataclass
class Taxonomy:
    classifier_version: str
    families: list[Family] = field(default_factory=list)
    exception_classes: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# Settings (config/settings.yaml) — docs/context/04, 06, 07
# --------------------------------------------------------------------------- #
@dataclass
class RoutingConfig:
    confidence_threshold: float
    always_review_families: list[str] = field(default_factory=list)
    always_review_exceptions: list[str] = field(default_factory=list)
    # D-3 ALWAYS_REVIEW_TYPES: specific document_type values that always route to
    # review regardless of confidence (matched on PageRecord.document_type). This
    # complements always_review_families (matched on document_family) — the client
    # can pin either a whole family or an individual sensitive type.
    always_review_types: list[str] = field(default_factory=list)
    # D-4 per-type threshold overrides: {document_type -> threshold in [0,1]}.
    # Route checks this before the global confidence_threshold, so the client can
    # tune the auto-vs-review balance per type (e.g. a stricter 0.95 for a death
    # benefit form). Optional — an unlisted type falls back to the global default.
    per_type_thresholds: dict[str, float] = field(default_factory=dict)
    # V11-M-2 (Bug 2): pairs of near-duplicate types the baseline classifier
    # cannot reliably separate (e.g. Physician Statement / Medical Evidence). A
    # page predicted as either member is routed to review as ambiguous_type,
    # rather than auto-filed under an unverifiable A-vs-B call. Interim, config-only
    # safety net pending the client's merge/split decision (07 §7.6) — no taxonomy
    # change is made in code.
    ambiguous_type_pairs: list[tuple[str, str]] = field(default_factory=list)
    # How close (in confidence) the other pair member must be to count as a
    # near-tie competitor to the top prediction (D-3/V11-M-2).
    ambiguous_margin: float = 0.10

    def threshold_for(self, document_type: str) -> float:
        """Auto-approve threshold for a document type (D-4).

        Per-type override if configured (case-insensitive match), else the global
        ``confidence_threshold``. This is the single lookup the Router uses.
        """
        overrides = {k.casefold(): v for k, v in self.per_type_thresholds.items()}
        return overrides.get(document_type.casefold(), self.confidence_threshold)

    def ambiguous_pair_for(self, document_type: str) -> tuple[str, str] | None:
        """The configured ambiguous pair a type belongs to, else None (case-insensitive).

        Returns the pair as declared in config (canonical order) so a routing
        reason names both competing types consistently regardless of which one the
        classifier picked as the top prediction.
        """
        dt = document_type.casefold()
        for a, b in self.ambiguous_type_pairs:
            if dt in (a.casefold(), b.casefold()):
                return (a, b)
        return None


@dataclass
class PIIConfig:
    """Member-PII extraction policy (D-2). OFF by default (07 §defaults, 04 §PII).

    ``enabled`` is the master switch (D-2 ``ENABLE_PII_EXTRACTION``): when False the
    PII extractor is a no-op and PII fields are stripped from exports. Enabling PII
    is a deliberate config change. The per-field flags let the client turn on only
    what policy allows (e.g. name but not identifier); a field is extracted only
    when BOTH ``enabled`` and its per-field flag are True.

    ``access_role`` (D-2 ``PII_ACCESS_ROLE``) is the role the export layer requires
    before PII fields are included in output; a mismatch redacts them (and no PII
    export audit event is written). ``identifier_patterns`` / ``name_patterns`` are
    the compiled regexes the extractor runs — config, not code.
    """

    # OFF by default until the client confirms policy in writing (07 §defaults).
    enabled: bool = False
    extract_member_identifier: bool = False
    extract_member_name: bool = False
    access_role: str = "pii_reader"
    identifier_patterns: list[re.Pattern] = field(default_factory=list)
    name_patterns: list[re.Pattern] = field(default_factory=list)

    def identifier_enabled(self) -> bool:
        """PII extraction of member_identifier is active (master + field flag)."""
        return self.enabled and self.extract_member_identifier

    def name_enabled(self) -> bool:
        """PII extraction of member_name is active (master + field flag)."""
        return self.enabled and self.extract_member_name

    def any_enabled(self) -> bool:
        """Any PII field is active — the extractor should run."""
        return self.identifier_enabled() or self.name_enabled()


@dataclass
class ExtractionTypeConfig:
    """L-3 key-field extraction policy for one document type.

    ``fields`` are the approved field names to attempt for the type. Fail-closed:
    ``enabled=False`` (the default) means no extraction for the type regardless of
    ``fields``.
    """

    enabled: bool = False
    fields: tuple[str, ...] = ()


@dataclass
class ExtractionConfig:
    """L-3 optional per-type key-field extraction policy (config, not code).

    ``per_type`` is keyed by the CASEFOLDED document type name, so a lookup matches
    ``PageRecord.document_type`` case-insensitively (mirroring
    ``RoutingConfig.threshold_for`` / ``ScoringConfig.target_for``). Empty = the
    feature is off for every type.
    """

    per_type: dict[str, ExtractionTypeConfig] = field(default_factory=dict)

    def fields_for(self, document_type: str) -> tuple[str, ...]:
        """Approved field names to extract for ``document_type`` (empty if none).

        Returns ``()`` when the type is unlisted or its config is disabled — the
        single lookup :class:`~backend.keyfield.KeyFieldExtractor` uses.
        """
        cfg = self.per_type.get(document_type.casefold())
        if cfg is None or not cfg.enabled:
            return ()
        return cfg.fields

    def any_enabled(self) -> bool:
        """True if any type has extraction enabled with a non-empty field list."""
        return any(c.enabled and c.fields for c in self.per_type.values())


@dataclass
class OutputConfig:
    formats: list[str] = field(default_factory=lambda: ["csv", "jsonl"])


@dataclass
class PathsConfig:
    input_dir: str = "test.docs"
    output_dir: str = "output"
    audit_log: str = "output/pageiq.audit.log"
    # E-3: SQLite-backed, append-only, hash-chained audit log (audit.db).
    audit_db: str = "output/audit.db"
    # E-2: SQLite store of reviewer corrections (last-write-wins), exported as a
    # labelled dataset for classifier feedback.
    corrections_db: str = "output/corrections.db"
    review_queue: str = "output/review_queue.jsonl"


@dataclass
class ExtractConfig:
    """C2 Extract settings (config/settings.yaml `extract:`).

    Patterns are compiled once (case-insensitive) and consumed by the extractor
    to build layout features; ``ocr_min_quality`` is the config-driven threshold
    below which an OCR'd page is flagged low-quality (-> exception "unreadable").
    ``tesseract_cmd`` optionally pins the Tesseract binary when it is not on PATH.
    """

    ocr_min_quality: float = 0.55
    native_min_chars: int = 10  # >= this many non-whitespace chars -> native text layer
    tesseract_cmd: str | None = None
    # G-4: OCR rasterization scale (2.0 ≈ 144 dpi). Higher = better OCR, slower.
    ocr_render_scale: float = 2.0
    # F-5 handwriting support. ocr_min_quality_handwritten is the (lower) quality
    # floor applied to detected handwritten/mixed pages so legible handwriting is
    # not flagged unreadable by the printed-text ocr_min_quality. handwriting_fraction
    # / mixed_fraction are the OCR low-confidence-word fractions above which a page is
    # classed handwritten / mixed (see backend.extract.detect_modality).
    ocr_min_quality_handwritten: float = 0.25
    handwriting_fraction: float = 0.5
    mixed_fraction: float = 0.25
    # F-6 handwriting OCR boosting. When a page is detected handwritten/mixed, retry
    # OCR across several render scales and Tesseract page-segmentation modes with
    # light image preprocessing, and keep whichever candidate a selector prefers
    # (the orchestrator selects by best classification signal). Off -> single-pass
    # OCR (printed path, unchanged). These are the candidate render scales, PSM
    # modes, and whether to add a preprocessed (grayscale+autocontrast) variant.
    ocr_boost_handwriting: bool = True
    ocr_boost_scales: tuple[float, ...] = (2.0, 2.5)
    ocr_boost_psm_modes: tuple[int, ...] = (3, 11, 12)
    ocr_boost_preprocess: bool = True
    # F-7 ink binarization: red-channel threshold for the blue/black-pen rescue
    # variant. 0 (default) = choose the threshold ADAPTIVELY per image via Otsu's
    # method, so exposure differences don't over/under-binarize (audit F-4). Set a
    # value in 1..255 to FORCE a fixed cut for a deployment with unusual scans.
    ink_red_threshold: int = 0
    # F-9 faint-ink rescue: contrast multiplier for the red-channel contrast-boost
    # variant. FAINT blue-ink phone scans (all channels near paper luminance) are lost
    # by grayscale/autocontrast AND the Otsu threshold, leaving Tesseract and TrOCR with
    # an empty read -> 'unknown'. Boosting red-channel contrast by this factor recovers
    # the strokes. <= 0 uses the measured default (3.0). Higher = more aggressive.
    contrast_red_factor: float = 3.0
    # F-8 image preprocessing for OCR (Pillow-only, offline, fallback-safe). Applied
    # to boosted (handwritten/mixed/barely-read) pages before OCR; each variant still
    # competes via the classifier-backed selector, so a correction that doesn't help
    # is never chosen. ocr_min_resolution upscales so the shorter side is at least
    # this many px (0 = off). ocr_correct_orientation uses Tesseract OSD to fix
    # 90/180/270° rotations. ocr_deskew corrects small scan skew via projection.
    ocr_min_resolution: int = 0
    ocr_correct_orientation: bool = False
    ocr_deskew: bool = False
    # F-7 handwriting OCR engine. "tesseract"/"none" -> no specialised recogniser
    # (handwriting handled by the multi-PSM boost). "trocr" -> use a LOCAL TrOCR
    # handwritten model for handwritten/mixed pages when its weights + torch are
    # present (else it degrades to Tesseract). trocr_weights_path is a local snapshot
    # dir (offline/G-2; never downloaded). Overridable via HANDWRITING_OCR_ENGINE.
    handwriting_ocr_engine: str = "tesseract"
    trocr_weights_path: str | None = None
    trocr_device: str = "auto"
    # TrOCR reads one line at a time and has no detector, so it detects text lines
    # with Tesseract (this PSM; 11 = sparse text, best for handwritten forms) and
    # TrOCRs each line crop. trocr_max_lines caps per-page passes.
    trocr_detect_psm: int = 11
    trocr_max_lines: int = 40
    # Max tokens TrOCR generates PER LINE. The transformers default (max_length=21) is a
    # HARD cap that silently truncates a long handwritten title line (e.g. "Application
    # for Disability Retirement" / "Physician's statement medical evidence"), dropping
    # the very keywords the classifier needs -> page falls to 'unknown'. A line is one
    # row of text, so this is generous headroom, not a whole page.
    trocr_max_new_tokens: int = 64
    form_code: list[re.Pattern] = field(default_factory=list)
    revision: list[re.Pattern] = field(default_factory=list)
    signature: list[re.Pattern] = field(default_factory=list)
    notary: list[re.Pattern] = field(default_factory=list)
    page_x_of_y: list[re.Pattern] = field(default_factory=list)
    # D-1: candidate document-date patterns. Each match is parsed into a real
    # ``datetime.date`` for PageRecord.document_date (unparseable matches skipped).
    document_date: list[re.Pattern] = field(default_factory=list)


@dataclass
class ClassifyConfig:
    """C3 Classify settings (config/settings.yaml `classify:`).

    ``min_confidence`` is the classifier's **minimum confidence floor** (05 C3,
    03 §3.4): a page whose best normalized score is below it has no real signal
    and is labelled ``unknown``. This is deliberately a *low* bar — distinct from
    ``routing.confidence_threshold`` (C6), which is the higher auto-approve gate.
    A page can classify to a real type (clearing this floor) yet still be routed
    to review by C6 for being below the auto-approve threshold.
    """

    min_confidence: float = 0.15
    # G-4: baseline classifier signal weights (B-1). Sum to 1.0 so the weighted
    # score is already normalized (the classifier clamps to [0,1] if they don't).
    keyword_weight: float = 0.6
    form_code_weight: float = 0.3
    layout_weight: float = 0.1
    # How many runner-up types to surface for review (04 §4.1: at least top 2).
    max_alternatives: int = 3
    # Fuzzy keyword matching for noisy OCR (handwritten/scanned pages). OFF by
    # default (exact substring match unchanged); when on, a keyword counts as a
    # hit if its best sliding-window difflib ratio in the page text reaches
    # fuzzy_threshold. See backend.classify.baseline.
    fuzzy_keywords: bool = False
    fuzzy_threshold: float = 0.72
    # R-1: which C3 engine to run (baseline | ml | vision). This is the CONFIG
    # source in the selection precedence; the CLASSIFIER_IMPL env var and an
    # explicit impl= argument both outrank it (see backend.classify.factory).
    # None = not configured, so the factory's default applies.
    impl: str | None = None


@dataclass
class ContinuityWeights:
    """C-2 grouping-confidence contributions (config, not code — G-4).

    Each is compared against ``SegmentConfig.split_confidence_threshold`` to decide
    whether a same-type page continues the open instance or starts a new one.
    """

    page_number: float = 1.0
    repeated_header: float = 0.4
    shared_form_code: float = 0.3


@dataclass
class SegmentConfig:
    """C4 Segment settings (config/settings.yaml `segment:`).

    ``blank_text_threshold`` — a page whose text has fewer than this many
    non-whitespace characters is treated as a blank/separator page and always
    breaks a document instance (C-1 technical design: "blank/separator pages are
    distinguishable by low text content ... threshold configurable").

    ``split_confidence_threshold`` — C-2's conservative-bias knob (default 0.5):
    when the segmenter's confidence that a same-type page *continues* the open
    instance is below this, it starts a NEW instance and flags the boundary
    ``boundary_ambiguous`` (split + review, never a silent merge). Raise it to
    split more aggressively; lower it to allow weaker continuity signals (e.g. a
    repeated header) to hold pages together.

    ``separator_markers`` — short phrases that identify an explicit divider/
    separator sheet (in addition to blank-by-low-text detection). Config, not
    code, so the client can name their own divider sheets.
    """

    blank_text_threshold: int = 20
    split_confidence_threshold: float = 0.5
    separator_markers: list[str] = field(
        default_factory=lambda: ["separator", "divider", "do not scan", "intentionally left blank"]
    )
    # G-4: max words for a short page to count as an explicit separator sheet.
    separator_max_words: int = 6
    # G-4: grouping-confidence contributions (compared to split_confidence_threshold).
    continuity_weights: ContinuityWeights = field(default_factory=ContinuityWeights)


@dataclass
class ScoringConfig:
    """G-3 scoring targets (config/settings.yaml `scoring:`).

    ``accuracy_target`` — a document type whose per-type accuracy falls below its
    target is flagged for client review in the score report (plan #40; 06 §6.3:
    targets are set per type with the client in Phase 1). ``per_type_targets``
    overrides the global target for specific types.
    """

    accuracy_target: float = 0.8
    per_type_targets: dict[str, float] = field(default_factory=dict)

    def target_for(self, document_type: str) -> float:
        """The target a type is judged against (per-type override, else global)."""
        overrides = {k.casefold(): v for k, v in self.per_type_targets.items()}
        return overrides.get(document_type.casefold(), self.accuracy_target)


@dataclass
class AuthConfig:
    """Identity & Access settings (config/settings.yaml `auth:`; Epic M).

    ``user_db`` and ``idle_timeout_minutes`` drive the T1 session layer (the
    app-global accounts/sessions SQLite store and the configurable idle timeout,
    AC7). ``access_audit_db`` / ``lockout_threshold`` / ``lockout_minutes`` are
    declared with defaults now (story §0.6) but only consumed by a later task —
    they are configuration, not yet behavior.
    """

    user_db: str = "var/users.db"
    access_audit_db: str = "var/access_audit.db"
    idle_timeout_minutes: int = 30
    lockout_threshold: int = 5
    lockout_minutes: int = 15


@dataclass
class HandoffConfig:
    """Direct hand-off settings (config/settings.yaml `delivery.handoff:`; N-6).

    Where and how the finished delivery package is delivered to the client's
    ingestion process. ``connector`` selects the delivery mechanism; only
    ``watched_folder`` is implemented for the demo (copy the package to
    ``destination``), while ``api_push``/``repository_connector`` are pluggable but
    ship disabled (on-prem constraint, N-COMBINED-2 §0.3). ``allowed_destinations``
    is the allowlist a hand-off may write to — a destination outside it is refused
    loudly (AC7). Config, not code.
    """

    connector: str = "watched_folder"
    destination: str = "./tmp/handoff"
    enabled: bool = True
    allowed_destinations: list[str] = field(default_factory=lambda: ["./tmp/handoff"])
    on_success_move: bool = False
    overwrite: bool = False


@dataclass
class DeliveryConfig:
    """Epic N End-State Delivery settings (config/settings.yaml `delivery:`).

    ``drop_separators`` excludes blank/separator pages (those whose
    ``exception_reason`` is ``blank``/``separator``) from the delivery package;
    every drop is still recorded so the manifest can account for it (N-COMBINED
    AC2). ``needs_review_policy`` decides what happens to an instance that still
    holds a ``needs_review`` page before packaging (AC3): ``"hold"`` keeps it out
    of the final package until resolved; ``"include_flagged"`` ships it but marks
    it flagged. ``naming_template`` / ``null_field_placeholder`` /
    ``sanitize_replacement`` drive the convention-based output path each document is
    filed under (AC4; see :mod:`backend.delivery.naming`). ``package_format``
    (``"folder"`` | ``"zip"``) selects the package layout the builder writes (T5; see
    :mod:`backend.delivery.package`). Config, not code.
    """

    drop_separators: bool = True
    needs_review_policy: str = "hold"
    naming_template: str = "{family}/{type}/{document_date}_{form_code}_{instance_id}.pdf"
    null_field_placeholder: str = "NA"
    sanitize_replacement: str = "_"
    package_format: str = "folder"
    handoff: HandoffConfig = field(default_factory=HandoffConfig)


@dataclass
class DuplicatesConfig:
    """O-6 cross-wave duplicate-detection settings (``duplicates:``).

    ``enabled`` gates the whole feature: with it false nothing is fingerprinted,
    recorded, or looked up and the pipeline's output matches its pre-O-6 output
    exactly (AC-O6-10). ``near_enabled`` / ``near_threshold`` control near-duplicate
    (re-scan) matching; ``scope`` chooses cross-wave (``"global"``) vs within-wave
    (``"wave"``) matching; ``on_duplicate`` chooses whether a detected duplicate goes
    to a human (``"review"``) or is excluded from delivery without one
    (``"exclude"``). See :mod:`backend.duplicates` for the algorithm and how
    ``near_threshold`` trades recall against false positives.
    """

    enabled: bool = True
    near_enabled: bool = True
    near_threshold: float = 0.88
    scope: str = "global"
    on_duplicate: str = "review"


@dataclass
class RetentionClassConfig:
    """Retention policy for one artifact class (S-5).

    Fail-closed: ``enabled=False`` (the default) means the class is kept
    indefinitely, so an omitted/incomplete policy never deletes anything.
    """
    enabled: bool = False
    retention_days: int = 365


@dataclass
class RetentionConfig:
    """S-5 per-artifact-class retention windows (storage governance).

    Manifests and the audit trail are never represented here; their exclusion from
    deletion is a hard-coded guard in :mod:`backend.retention`, not config.
    """
    run_artifacts: RetentionClassConfig = field(default_factory=RetentionClassConfig)
    thumbnails: RetentionClassConfig = field(default_factory=RetentionClassConfig)
    packages: RetentionClassConfig = field(default_factory=RetentionClassConfig)


@dataclass
class ObservabilityConfig:
    """S-1 operational observability settings (health, metrics, structured logs).

    ``redact_patterns`` holds ADDITIONAL compiled regexes layered on top of the
    built-in PII patterns in :mod:`backend.observability.redact`. There is
    deliberately no switch that disables redaction — the no-PII-in-logs guarantee
    is not a configurable behaviour.
    """
    log_format: str = "json"
    log_level: str = "INFO"
    metrics_enabled: bool = True
    max_field_chars: int = 200
    redact_patterns: tuple[re.Pattern, ...] = ()


@dataclass
class Settings:
    routing: RoutingConfig
    pii: PIIConfig
    output: OutputConfig
    paths: PathsConfig
    extract: ExtractConfig = field(default_factory=ExtractConfig)
    extraction: ExtractionConfig = field(default_factory=ExtractionConfig)
    classify: ClassifyConfig = field(default_factory=ClassifyConfig)
    segment: SegmentConfig = field(default_factory=SegmentConfig)
    scoring: ScoringConfig = field(default_factory=ScoringConfig)
    auth: AuthConfig = field(default_factory=AuthConfig)
    delivery: DeliveryConfig = field(default_factory=DeliveryConfig)
    duplicates: DuplicatesConfig = field(default_factory=DuplicatesConfig)
    retention: RetentionConfig = field(default_factory=RetentionConfig)
    observability: ObservabilityConfig = field(default_factory=ObservabilityConfig)
    # C3 vision classifier (CLASSIFIER_IMPL=vision). Defined in
    # backend.classify.embeddings (a plain frozen dataclass with no backend
    # dependency, so importing it never cycles back into config); built lazily via
    # a local import in the default factory and in _project_settings to keep this
    # module import-cycle-free.
    vision: "VisionConfig" = field(default_factory=lambda: _default_vision_config())
    # R-1: C3 ML/LLM classifier (CLASSIFIER_IMPL=ml). Defined in
    # backend.classify.ml_backends for the same cycle-avoidance reason as vision.
    ml: "MLConfig" = field(default_factory=lambda: _default_ml_config())


# --------------------------------------------------------------------------- #
# Loaders
# --------------------------------------------------------------------------- #
CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"

# Env var that overrides the taxonomy file location (B-2 spec: path configurable
# via TAXONOMY_CONFIG_PATH). Falls back to config/taxonomy.yaml.
TAXONOMY_CONFIG_ENV = "TAXONOMY_CONFIG_PATH"

# Env var that overrides the settings file location (G-4). Falls back to
# config/settings.yaml. Mirrors TAXONOMY_CONFIG_ENV so a deployment can point at
# its own config without a code change.
SETTINGS_CONFIG_ENV = "SETTINGS_CONFIG_PATH"

# Default extract patterns, applied per-group when settings.yaml omits them.
# (Scalar defaults like ocr_min_quality / native_min_chars now live in the
# Pydantic ExtractSchema — the single source of truth for settings defaults.)
_DEFAULT_EXTRACT_PATTERNS: dict[str, list[str]] = {
    "form_code": [r"FPF\s?\d{2,4}", r"W-?4P", r"1099-?R"],
    "revision": [r"rev\.?\s?\d{1,2}/\d{2,4}", r"revision\s?\d+"],
    "signature": ["signature", "sign here", "/s/"],
    "notary": ["notary public", r"sworn (?:to|before)", "subscribed"],
    "page_x_of_y": [r"page\s+(\d+)\s+of\s+(\d+)"],
    # D-1: document-date candidates. Kept deliberately specific (4-digit years,
    # bounded month/day) so a form/revision code like "Rev 5/21" is NOT mistaken
    # for a date — a full year is required. Parsing (backend.extract) is what
    # ultimately accepts/rejects a match, so an over-eager pattern is still safe.
    "document_date": [
        # ISO: 2024-03-09
        r"\b(\d{4})-(\d{2})-(\d{2})\b",
        # US numeric: 03/09/2024 or 3-9-2024 (4-digit year required)
        r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{4})\b",
        # Long form: March 9, 2024 / Mar 9 2024
        r"\b([A-Za-z]{3,9})\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})\b",
    ],
}

# D-2 PII defaults (used only when pii.enabled=true). Each capturing group (1)
# is the value extracted; the label text (e.g. "SSN:") is matched but not kept.
_DEFAULT_PII_PATTERNS: dict[str, list[str]] = {
    # member_identifier: SSN (xxx-xx-xxxx), or a labelled pension/member/tax id.
    # The label is matched case-insensitively via inline (?i:...).
    "identifier": [
        r"\b(\d{3}-\d{2}-\d{4})\b",
        r"(?i:member|pension|tax)\s*(?i:id|no\.?|number|#)\s*[:#]?\s*([A-Z0-9-]{4,})",
    ],
    # member_name: a case-insensitive "Name:" label followed by a capitalized full
    # name (capitalization of the name itself IS meaningful, so it stays cased).
    "name": [
        r"(?i:member\s+name|name)\s*[:#]?\s*([A-Z][a-z]+(?:\s+[A-Z][a-z.'-]+){1,3})",
    ],
}


def _read_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def _compile_patterns(patterns: list[str], group: str) -> list[re.Pattern]:
    """Compile a config pattern list once (case-insensitive); fail loudly on a bad regex."""
    compiled: list[re.Pattern] = []
    for pat in patterns:
        try:
            compiled.append(re.compile(pat, re.IGNORECASE))
        except re.error as exc:
            raise ValueError(
                f"invalid regex in extract.patterns.{group}: {pat!r}: {exc}"
            ) from exc
    return compiled


def _project_extract(extract: "ExtractSchema") -> ExtractConfig:
    """Build the ExtractConfig from the validated schema, compiling patterns.

    A pattern group the client omitted falls back to the shipped defaults; a bad
    regex raises ``ValueError`` (structural values are already range-validated by
    the Pydantic schema).
    """
    patterns = extract.patterns or {}

    def group(name: str) -> list[re.Pattern]:
        raw = patterns.get(name, _DEFAULT_EXTRACT_PATTERNS[name])
        return _compile_patterns(raw, name)

    return ExtractConfig(
        ocr_min_quality=extract.ocr_min_quality,
        native_min_chars=extract.native_min_chars,
        tesseract_cmd=extract.tesseract_cmd,
        ocr_render_scale=extract.ocr_render_scale,
        ocr_min_quality_handwritten=extract.ocr_min_quality_handwritten,
        handwriting_fraction=extract.handwriting_fraction,
        mixed_fraction=extract.mixed_fraction,
        ocr_boost_handwriting=extract.ocr_boost_handwriting,
        ocr_boost_scales=tuple(extract.ocr_boost_scales),
        ocr_boost_psm_modes=tuple(extract.ocr_boost_psm_modes),
        ocr_boost_preprocess=extract.ocr_boost_preprocess,
        ink_red_threshold=extract.ink_red_threshold,
        contrast_red_factor=extract.contrast_red_factor,
        ocr_min_resolution=extract.ocr_min_resolution,
        ocr_correct_orientation=extract.ocr_correct_orientation,
        ocr_deskew=extract.ocr_deskew,
        handwriting_ocr_engine=extract.handwriting_ocr_engine,
        trocr_weights_path=extract.trocr_weights_path,
        trocr_device=extract.trocr_device,
        trocr_detect_psm=extract.trocr_detect_psm,
        trocr_max_lines=extract.trocr_max_lines,
        trocr_max_new_tokens=extract.trocr_max_new_tokens,
        form_code=group("form_code"),
        revision=group("revision"),
        signature=group("signature"),
        notary=group("notary"),
        page_x_of_y=group("page_x_of_y"),
        document_date=group("document_date"),
    )


def _compile_pii_patterns(patterns: list[str], group: str) -> list[re.Pattern]:
    """Compile PII patterns WITHOUT global IGNORECASE (name capitalization is
    meaningful); use inline ``(?i:...)`` in a pattern for a case-insensitive label.
    Fails loudly on a bad regex, matching the extract loader's contract."""
    compiled: list[re.Pattern] = []
    for pat in patterns:
        try:
            compiled.append(re.compile(pat))
        except re.error as exc:
            raise ValueError(
                f"invalid regex in pii.patterns.{group}: {pat!r}: {exc}"
            ) from exc
    return compiled


def _project_extraction(extraction: dict) -> ExtractionConfig:
    """Build the ExtractionConfig from the validated ``extraction`` schema (L-3).

    Validates that every configured field name maps to a known extractor and fails
    fast (:class:`~backend.errors.SettingsConfigError`) on any unknown name, so a
    typo'd/unsupported field is caught at startup rather than silently ignored
    (TC-L3-02). The known-field set is owned by :mod:`backend.keyfield`; it is
    imported lazily here because that module imports :mod:`backend.config`.
    """
    from backend.keyfield import known_field_names  # local: avoids an import cycle

    known = known_field_names()
    per_type: dict[str, ExtractionTypeConfig] = {}
    unknown: list[str] = []
    for type_name, type_cfg in extraction.items():
        for fname in type_cfg.fields:
            if fname not in known:
                unknown.append(f"{type_name}.{fname}")
        per_type[type_name.casefold()] = ExtractionTypeConfig(
            enabled=type_cfg.enabled,
            fields=tuple(type_cfg.fields),
        )
    if unknown:
        raise SettingsConfigError(
            "unknown extraction field name(s) with no matching extractor: "
            + ", ".join(sorted(unknown))
            + f" (known fields: {', '.join(sorted(known))})",
            errors=[f"extraction.{u}" for u in sorted(unknown)],
        )
    return ExtractionConfig(per_type=per_type)


def _load_pii(data: dict) -> PIIConfig:
    """Validate + project the ``pii:`` section from a raw settings dict.

    A stable helper over the Pydantic schema for callers/tests that want just the
    PII policy from a settings mapping (defaults applied when ``pii:`` is absent).
    """
    return _project_pii(PIISchema.model_validate(data.get("pii", {}) or {}))


def _project_pii(pii: "PIISchema") -> PIIConfig:
    """Build the PIIConfig from the validated schema, compiling patterns."""
    patterns = pii.patterns or {}

    def group(name: str) -> list[re.Pattern]:
        raw = patterns.get(name, _DEFAULT_PII_PATTERNS[name])
        return _compile_pii_patterns(raw, name)

    return PIIConfig(
        enabled=pii.enabled,
        extract_member_identifier=pii.extract_member_identifier,
        extract_member_name=pii.extract_member_name,
        access_role=pii.access_role,
        identifier_patterns=group("identifier"),
        name_patterns=group("name"),
    )


class TaxonomyLoader:
    """Load, validate, and flatten the taxonomy config — failing fast on any error.

    This is the B-2 loader (docs/context 03, 05 C10): it reads ``taxonomy.yaml``,
    parses it safely, validates it against the Pydantic schema
    (:class:`backend.taxonomy_schema.Taxonomy`), and translates **every** failure
    mode into a single :class:`~backend.errors.TaxonomyConfigError` with a clear
    message — so callers (CLI, API startup) can fail fast on one exception type
    instead of catching raw ``pydantic``/``yaml`` internals.

    A partially valid config is never returned: validation is all-or-nothing, so
    no downstream stage can run against a broken taxonomy.

    Path resolution (in order):
        1. explicit ``path`` argument, if given;
        2. the ``TAXONOMY_CONFIG_PATH`` env var, if set;
        3. the default ``config/taxonomy.yaml``.
    """

    def __init__(self, path: Path | str | None = None) -> None:
        self.path = self._resolve_path(path)

    @staticmethod
    def _resolve_path(path: Path | str | None) -> Path:
        if path is not None:
            return Path(path)
        env = os.environ.get(TAXONOMY_CONFIG_ENV)
        if env:
            return Path(env)
        return CONFIG_DIR / "taxonomy.yaml"

    def load(self) -> Taxonomy:
        """Return the validated, flattened taxonomy or raise ``TaxonomyConfigError``.

        The validated 4-level tree is projected onto the flat :class:`DocType`
        the pipeline consumes:

        * ``keywords``   — every keyword's ``text``.
        * ``form_codes`` — the form-code patterns that are *not* merely an echo of
          a keyword's own text (the genuine codes like ``"FPF 185"``, ``"W-4P"``),
          preserving the strong/weak signal split the baseline classifier relies on.
        """
        schema = self._load_schema()
        families = [
            Family(
                name=fam.name,
                types=[
                    DocType(
                        name=t.name,
                        keywords=[kw.text for kw in t.keywords],
                        form_codes=_extract_form_codes(t),
                    )
                    for t in fam.types
                ],
            )
            for fam in schema.families
        ]
        return Taxonomy(
            classifier_version=schema.classifier_version,
            families=families,
            exception_classes=list(schema.exception_classes),
        )

    def _load_schema(self) -> TaxonomySchema:
        """Read + parse + validate, mapping each failure to ``TaxonomyConfigError``."""
        try:
            raw_text = self.path.read_text(encoding="utf-8")
        except FileNotFoundError as exc:
            raise TaxonomyConfigError(
                self.path, "file not found", original=exc
            ) from exc
        except OSError as exc:  # unreadable / permission / directory, etc.
            raise TaxonomyConfigError(
                self.path, f"could not read file: {exc}", original=exc
            ) from exc

        try:
            data = yaml.load(raw_text, Loader=_StrictSafeLoader)
        except yaml.YAMLError as exc:
            raise TaxonomyConfigError(
                self.path, f"malformed YAML: {exc}", original=exc
            ) from exc

        if data is None:
            raise TaxonomyConfigError(self.path, "file is empty")
        if not isinstance(data, dict):
            raise TaxonomyConfigError(
                self.path,
                f"top-level YAML must be a mapping, got {type(data).__name__}",
            )

        try:
            return TaxonomySchema.model_validate(data)
        except ValidationError as exc:
            raise TaxonomyConfigError(
                self.path, f"schema validation failed:\n{exc}", original=exc
            ) from exc


def load_taxonomy(path: Path | None = None) -> Taxonomy:
    """Load, **validate**, and flatten the taxonomy config (fail-fast).

    Thin wrapper over :class:`TaxonomyLoader` kept for backward compatibility with
    existing callers (``orchestrator.Pipeline``). Raises
    :class:`~backend.errors.TaxonomyConfigError` on any problem.
    """
    return TaxonomyLoader(path).load()


def _extract_form_codes(doctype) -> list[str]:
    """Genuine form codes for a type: patterns that aren't a keyword-text echo.

    ``form_code_patterns`` is meant to hold only real, discriminative codes (e.g.
    ``"FPF 185"``); the taxonomy schema's :meth:`Taxonomy.form_code_echoes` guard
    keeps it that way. This exclusion is kept as defense-in-depth so that even if a
    keyword-echoing pattern slipped into the config, the strong (form-code) signal
    would still NOT re-fire on the same evidence the weak (keyword) signal already
    matched — the double-count this guards against. An empty ``form_code_patterns``
    therefore contributes no code, and the scorer correctly awards zero form-code
    weight for the (majority) types that have no genuine code.
    """
    keyword_texts = {kw.text.casefold() for kw in doctype.keywords}
    codes: list[str] = []
    for kw in doctype.keywords:
        for pat in kw.form_code_patterns:
            if pat.pattern.casefold() not in keyword_texts and pat.pattern not in codes:
                codes.append(pat.pattern)
    return codes


def _format_validation_errors(exc: ValidationError) -> list[str]:
    """Flatten a Pydantic ``ValidationError`` into one message per invalid field.

    G-4 Task 3 / TC-G4-03: report EVERY invalid field, not just the first. Pydantic
    already aggregates all field errors in a single ``ValidationError``; we render
    each as ``<dotted.location>: <message>`` so the offending key (and dict key,
    for per-type thresholds) appears in the text.
    """
    messages: list[str] = []
    for err in exc.errors():
        loc = ".".join(str(part) for part in err["loc"]) or "<root>"
        messages.append(f"{loc}: {err['msg']}")
    return messages


def _validate_settings(data: dict, path: Path | None) -> SettingsSchema:
    """Validate the raw settings dict against the Pydantic schema (all errors)."""
    try:
        return SettingsSchema.model_validate(data)
    except ValidationError as exc:
        messages = _format_validation_errors(exc)
        raise SettingsConfigError(
            f"{len(messages)} invalid setting(s): " + "; ".join(messages),
            path,
            errors=messages,
        ) from exc


def _project_routing(routing: RoutingSchema) -> RoutingConfig:
    return RoutingConfig(
        confidence_threshold=routing.confidence_threshold,
        always_review_families=list(routing.always_review_families),
        always_review_exceptions=list(routing.always_review_exceptions),
        always_review_types=list(routing.always_review_types),
        per_type_thresholds=dict(routing.per_type_thresholds),
        ambiguous_type_pairs=[(a, b) for a, b in routing.ambiguous_type_pairs],
        ambiguous_margin=routing.ambiguous_margin,
    )


def _project_settings(schema: SettingsSchema) -> Settings:
    """Project the validated Pydantic schema onto the dataclasses the pipeline uses.

    Pattern compilation (extract/pii regexes) happens here, so a bad regex still
    surfaces as the historical ``ValueError`` and ``re.Pattern`` objects never live
    in the schema. Range/type/shape validation already ran in :func:`_validate_settings`.
    """
    return Settings(
        routing=_project_routing(schema.routing),
        pii=_project_pii(schema.pii),
        output=OutputConfig(formats=list(schema.output.formats)),
        paths=PathsConfig(
            input_dir=schema.paths.input_dir,
            output_dir=schema.paths.output_dir,
            audit_log=schema.paths.audit_log,
            audit_db=schema.paths.audit_db,
            corrections_db=schema.paths.corrections_db,
            review_queue=schema.paths.review_queue,
        ),
        extract=_project_extract(schema.extract),
        extraction=_project_extraction(schema.extraction),
        classify=ClassifyConfig(
            min_confidence=schema.classify.min_confidence,
            keyword_weight=schema.classify.weights.keyword,
            form_code_weight=schema.classify.weights.form_code,
            layout_weight=schema.classify.weights.layout,
            max_alternatives=schema.classify.max_alternatives,
            fuzzy_keywords=schema.classify.fuzzy_keywords,
            fuzzy_threshold=schema.classify.fuzzy_threshold,
            impl=schema.classify.impl,
        ),
        segment=SegmentConfig(
            blank_text_threshold=schema.segment.blank_text_threshold,
            split_confidence_threshold=schema.segment.split_confidence_threshold,
            separator_markers=list(schema.segment.separator_markers),
            separator_max_words=schema.segment.separator_max_words,
            continuity_weights=ContinuityWeights(
                page_number=schema.segment.continuity_weights.page_number,
                repeated_header=schema.segment.continuity_weights.repeated_header,
                shared_form_code=schema.segment.continuity_weights.shared_form_code,
            ),
        ),
        scoring=ScoringConfig(
            accuracy_target=schema.scoring.accuracy_target,
            per_type_targets=dict(schema.scoring.per_type_targets),
        ),
        auth=AuthConfig(
            user_db=schema.auth.user_db,
            access_audit_db=schema.auth.access_audit_db,
            idle_timeout_minutes=schema.auth.idle_timeout_minutes,
            lockout_threshold=schema.auth.lockout_threshold,
            lockout_minutes=schema.auth.lockout_minutes,
        ),
        delivery=DeliveryConfig(
            drop_separators=schema.delivery.drop_separators,
            needs_review_policy=schema.delivery.needs_review_policy,
            naming_template=schema.delivery.naming_template,
            null_field_placeholder=schema.delivery.null_field_placeholder,
            sanitize_replacement=schema.delivery.sanitize_replacement,
            package_format=schema.delivery.package_format,
            handoff=HandoffConfig(
                connector=schema.delivery.handoff.connector,
                destination=schema.delivery.handoff.destination,
                enabled=schema.delivery.handoff.enabled,
                allowed_destinations=list(schema.delivery.handoff.allowed_destinations),
                on_success_move=schema.delivery.handoff.on_success_move,
                overwrite=schema.delivery.handoff.overwrite,
            ),
        ),
        duplicates=DuplicatesConfig(
            enabled=schema.duplicates.enabled,
            near_enabled=schema.duplicates.near_enabled,
            near_threshold=schema.duplicates.near_threshold,
            scope=schema.duplicates.scope,
            on_duplicate=schema.duplicates.on_duplicate,
        ),
        retention=RetentionConfig(
            run_artifacts=RetentionClassConfig(
                enabled=schema.retention.run_artifacts.enabled,
                retention_days=schema.retention.run_artifacts.retention_days,
            ),
            thumbnails=RetentionClassConfig(
                enabled=schema.retention.thumbnails.enabled,
                retention_days=schema.retention.thumbnails.retention_days,
            ),
            packages=RetentionClassConfig(
                enabled=schema.retention.packages.enabled,
                retention_days=schema.retention.packages.retention_days,
            ),
        ),
        observability=ObservabilityConfig(
            log_format=schema.observability.log_format,
            log_level=schema.observability.log_level.upper(),
            metrics_enabled=schema.observability.metrics_enabled,
            max_field_chars=schema.observability.max_field_chars,
            # Compiled here (the projection is where regexes become patterns —
            # same rule as extract/pii), so a bad site pattern fails at config
            # load with the historical ValueError rather than silently declining
            # to redact once the service is live.
            redact_patterns=tuple(
                re.compile(p) for p in schema.observability.redact_patterns
            ),
        ),
        vision=_project_vision(schema),
        ml=_project_ml(schema),
    )


def _project_ml(schema: SettingsSchema) -> "MLConfig":
    """Project the validated ``ml:`` section onto :class:`MLConfig` (R-1).

    ``allowed_endpoints`` becomes a tuple so the projected config stays hashable
    and immutable — an allowlist that a caller could mutate at runtime would not be
    much of a guarantee.
    """
    from backend.classify.ml_backends import MLConfig as _MLConfig

    m = schema.ml
    return _MLConfig(
        backend=m.backend,
        model_name=m.model_name,
        weights_path=m.weights_path,
        device=m.device,
        endpoint_url=m.endpoint_url,
        allowed_endpoints=tuple(m.allowed_endpoints),
        api_key_env=m.api_key_env,
        timeout_seconds=m.timeout_seconds,
        max_alternatives=m.max_alternatives,
        min_confidence=m.min_confidence,
        allow_unbenchmarked=m.allow_unbenchmarked,
        benchmark_artifact_path=m.benchmark_artifact_path,
    )


def _project_vision(schema: SettingsSchema) -> "VisionConfig":
    """Project the validated ``vision:`` section onto :class:`VisionConfig`.

    Local import keeps :mod:`backend.config` free of an import cycle with
    :mod:`backend.classify.embeddings` (see :func:`_default_vision_config`).
    """
    from backend.classify.embeddings import VisionConfig as _VisionConfig

    v = schema.vision
    return _VisionConfig(
        backend=v.backend,
        model_name=v.model_name,
        weights_path=v.weights_path,
        device=v.device,
        embedding_dim=v.embedding_dim,
        batch_size=v.batch_size,
        render_scale=v.render_scale,
        boundary_threshold=v.boundary_threshold,
        min_confidence=v.min_confidence,
    )


def load_settings(path: Path | None = None) -> Settings:
    """Load, **validate**, and project ``settings.yaml`` (G-4 startup validation).

    Validates the whole document with Pydantic, collecting EVERY invalid field into
    one :class:`~backend.errors.SettingsConfigError` (not fail-fast on the first —
    TC-G4-03), then projects the validated schema onto the pipeline's dataclasses.
    """
    if path is None:
        env = os.environ.get(SETTINGS_CONFIG_ENV)
        path = Path(env) if env else CONFIG_DIR / "settings.yaml"
    settings_path = Path(path)
    data = _read_yaml(settings_path)
    schema = _validate_settings(data, settings_path)
    return _project_settings(schema)
