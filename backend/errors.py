"""Cross-cutting configuration errors.

The taxonomy, routing threshold, and PII policy are **configuration, not code**
(docs/context: 00 §constraint 4, 03, 05 C10). A malformed config is an
*operational* failure the client can fix by editing a YAML file — not a bug in
the pipeline — so it deserves a distinct, clearly-messaged exception rather than
a raw ``pydantic.ValidationError`` or ``yaml.YAMLError`` leaking out of the
loader.

Convention (matching :class:`backend.ingest.CorruptPDFError`): a domain
exception with a human-readable message that preserves the original failure on
``__cause__`` (via ``raise ... from exc``) and on an explicit ``.original``
attribute for programmatic access.
"""
from __future__ import annotations

from pathlib import Path

__all__ = [
    "ConfigError",
    "TaxonomyConfigError",
    "SettingsConfigError",
    "ClassifierConfigError",
    "HandwritingEngineUnavailableError",
    "RecordValidationError",
    "CorrectionsError",
    "ScoringError",
    "ReconciliationError",
    "HandoffError",
]


class ConfigError(Exception):
    """Base class for any configuration-loading failure.

    Raised at application startup so the process fails fast on a bad config
    rather than booting "healthy" and mis-behaving later. Catch this to handle
    *all* config problems uniformly; catch a subclass for a specific file.
    """


class TaxonomyConfigError(ConfigError):
    """The taxonomy config could not be loaded or is structurally invalid.

    Covers every failure mode of :class:`backend.config.TaxonomyLoader`:
    missing file, corrupt/duplicate-key YAML, and schema violations (missing
    required fields, wrong types, unknown keys, empty families/types/keywords,
    duplicate family or type names).

    ``path`` is the file we tried to load; ``original`` is the underlying
    exception (also chained on ``__cause__``).
    """

    def __init__(self, path: Path | str, message: str, original: BaseException | None = None) -> None:
        self.path = Path(path)
        self.original = original
        super().__init__(f"Invalid taxonomy config {self.path}: {message}")


class SettingsConfigError(ConfigError):
    """The runtime settings (config/settings.yaml) contain an invalid value (D-4).

    Raised by :func:`backend.config.load_settings` when a routing threshold is
    out of range or the wrong type — e.g. ``routing.confidence_threshold`` or any
    ``routing.per_type_thresholds`` value outside ``[0.0, 1.0]`` or non-numeric.
    Fail-fast at startup (mirroring :class:`TaxonomyConfigError`) so a mistuned
    threshold cannot silently mis-route pages.

    ``path`` is the settings file we tried to load (``None`` when loaded from the
    default location); the message names the offending key and value.

    ``errors`` is the list of per-field messages. G-4 (Task 3) requires startup
    validation to report **every** invalid field, not just the first: the loader
    validates the whole settings document with Pydantic (which aggregates all
    field errors) and passes them here, so a config with two bad values surfaces
    both at once (TC-G4-03).
    """

    def __init__(
        self,
        message: str,
        path: Path | str | None = None,
        errors: list[str] | None = None,
    ) -> None:
        self.path = Path(path) if path is not None else None
        self.errors = errors or []
        where = f" {self.path}" if self.path is not None else ""
        super().__init__(f"Invalid settings config{where}: {message}")


class ClassifierConfigError(ConfigError):
    """An unsupported classifier implementation was requested (B-3).

    Raised by :func:`backend.classify.factory.build_classifier` when
    ``CLASSIFIER_IMPL`` (or the config entry) names an implementation that is not
    registered. ``requested`` is the offending value; the message lists the valid
    choices so the operator can fix the config.
    """

    def __init__(self, requested: str, supported: list[str]) -> None:
        self.requested = requested
        self.supported = supported
        super().__init__(
            f"unsupported CLASSIFIER_IMPL {requested!r}; "
            f"supported: {', '.join(sorted(supported))}"
        )


class HandwritingEngineUnavailableError(ConfigError):
    """The 'trocr' handwriting engine was configured but cannot run, in STRICT mode.

    Raised by :func:`backend.ocr.factory.build_handwriting_engine` only when
    ``STRICT_HTR`` is set (F-10): TrOCR was selected but its local weights or
    torch/transformers are absent, so the pipeline would otherwise degrade to
    Tesseract and read handwritten pages differently with no visible signal. In a
    production run that silent divergence is unacceptable, so strict mode fails fast
    at startup. Without ``STRICT_HTR`` the factory logs a warning and falls back
    (the default degrade-and-keep-moving behaviour, G-2/F-7).
    """


class RecordValidationError(Exception):
    """A PageRecord failed the 04-schema completeness check before export (D-1).

    Not a *config* error (the config is fine) — it is a data/output contract
    failure, so it sits outside :class:`ConfigError`. ``record`` is the offending
    :class:`~backend.models.PageRecord` when known (``None`` for a batch summary);
    the message names the missing/invalid fields. The underlying
    ``pydantic.ValidationError`` is preserved on ``__cause__`` / ``.original``.
    """

    def __init__(self, record, message: str, original: BaseException | None = None) -> None:
        self.record = record
        self.original = original
        super().__init__(message)

    @classmethod
    def from_pydantic(cls, record, exc: "BaseException") -> "RecordValidationError":
        """Build from a ``pydantic.ValidationError``, naming the page and fields."""
        page = (
            f"{getattr(record, 'source_file_name', '?')} "
            f"p{getattr(record, 'source_page_number', '?')}"
        )
        return cls(record, f"invalid PageRecord ({page}): {exc}", original=exc)


class CorrectionsError(Exception):
    """A reviewer corrections file (E-1) could not be applied.

    Raised by :func:`backend.review.import_corrections` when the corrections CSV
    is malformed (missing required columns) or contains invalid rows (unknown
    page_id, invalid action, or a corrected_type not in the taxonomy). Like
    :class:`RecordValidationError`, it aggregates *all* offending rows into one
    message so the reviewer sees every problem at once rather than fixing them
    one at a time. ``errors`` is the list of per-row messages (empty for a
    structural/header failure, which is described in the message itself).
    """

    def __init__(self, message: str, errors: list[str] | None = None) -> None:
        self.errors = errors or []
        super().__init__(message)


class ScoringError(Exception):
    """A scoring run (G-3) could not be completed.

    Raised by :mod:`backend.scoring` when the predictions JSONL or ground-truth
    CSV is missing, malformed (bad header / unparseable line), or the two do not
    join (no overlapping ``page_id`` between predictions and labels). Kept outside
    :class:`ConfigError` — it is an input-data problem, not a config one — and
    mirrors :class:`CorrectionsError`'s "report the problem clearly" convention.
    """


class ReconciliationError(Exception):
    """The delivery package failed reconciliation (N-COMBINED T6 / AC6).

    Raised by :func:`backend.delivery.reconcile.reconcile` when the source pages
    that entered delivery do not exactly equal the pages accounted for in the
    package — ``source pages in = output pages + dropped separators +
    held-for-review`` — with **zero unexplained remainder**. Any mismatch (a lost
    page, a page filed twice, or a page that never came from the input) fails the
    package build **loudly** rather than shipping a silent shortfall to the
    repository. Reconciliation is a certification: it proves nothing was lost or
    invented.

    ``report`` is the :class:`~backend.delivery.reconcile.ReconciliationReport`
    describing the mismatch (counts + the specific offending page ids), so callers
    and logs can show exactly what did not add up. A data/output-contract failure
    (like :class:`RecordValidationError`), so it sits outside :class:`ConfigError`.
    """

    def __init__(self, message: str, report=None) -> None:
        self.report = report
        super().__init__(message)


class HandoffError(Exception):
    """The delivery package could not be handed off to the client's ingestion (N-6).

    Raised by :mod:`backend.delivery.handoff` when a hand-off is refused for a
    *policy* reason rather than a package-integrity one: the connector is disabled,
    the connector is not implemented (``api_push``/``repository_connector`` in the
    demo), or the destination is outside ``delivery.handoff.allowed_destinations``
    (the on-prem allowlist, N-COMBINED-2 §0.3 / AC7). A reconciliation mismatch is
    still surfaced as :class:`ReconciliationError`; this covers the delivery step
    itself. Kept outside :class:`ConfigError` — the config is valid; the requested
    hand-off is not permitted.
    """

