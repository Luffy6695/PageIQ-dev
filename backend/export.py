"""C8 — Export / integration (Story F-1).

Emit page records in the client's required format so their migration tooling
consumes them without rework. CSV + JSONL at minimum (04 §4.3); XML / DB / API
are optional and deferred (07). See 05_COMPONENTS.md (C8).

Acceptance (F-1):
  - Page records export as CSV and JSONL, using the exact spec-04 field names
    and ordering (:attr:`PageRecord.model_fields` mirrors 04 §4.1).
  - The output validates against the spec-04 schema after writing (reusing the
    D-1 Pydantic exit-point check — no separate JSON-schema dependency).
  - Writes are atomic (temp file + rename): a failure mid-write never leaves a
    partial or corrupted output file in place.
  - Both auto-filed and reviewed records are exported (no filtering here; the
    review queue is a separate C7 output).
  - Re-runnable and idempotent on the same input.

Design
------
Exporters implement the :class:`Exporter` protocol — ``export(records, path)``.
:class:`CSVExporter` uses ``csv.DictWriter`` with fieldnames taken from
``PageRecord.model_fields`` (spec-04 order); :class:`JSONLExporter` writes one
``json.dumps(record.model_dump(mode="json"))`` object per line. Each exporter
validates the file it just wrote via :func:`validate_exported_file` and fails
fast with a clear :class:`~backend.errors.RecordValidationError`.

The legacy module-level :func:`write_csv` / :func:`write_jsonl` helpers are kept
as thin delegators to the exporters for backward compatibility with existing
callers (orchestrator wiring, docs).
"""
from __future__ import annotations

import csv
import json
import logging
import os
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol, runtime_checkable

from pydantic import ValidationError

from backend.audit import AuditLog
from backend.config import PIIConfig
from backend.errors import RecordValidationError
from backend.models import (
    AuditAction,
    AuditEvent,
    InstanceRollup,
    PageRecord,
    ReviewStatus,
)
from backend.pii import PII_KEY_FIELDS
from backend.validate import validate_record

logger = logging.getLogger(__name__)

# Spec-04 field names, in declaration (= 04 §4.1) order. Pydantic preserves field
# declaration order, so this IS the canonical column/field ordering for export.
SPEC_04_FIELDNAMES: list[str] = list(PageRecord.model_fields)

# D-2: policy-controlled PII fields (04 §PII note). Redacted from exports unless
# PII is enabled AND the requesting role matches the configured access role.
PII_FIELDS: tuple[str, ...] = ("member_identifier", "member_name")

# Env var that overrides the output directory (F-1: "output path configured via
# OUTPUT_DIR env var"). Falls back to the caller-provided default when unset.
OUTPUT_DIR_ENV = "OUTPUT_DIR"


# --------------------------------------------------------------------------- #
# D-2 — PII export policy (role gate + audit)
# --------------------------------------------------------------------------- #
@dataclass
class PIIExportPolicy:
    """Governs whether an export may include member-PII fields (D-2 Task 3).

    PII is included ONLY when ``config.enabled`` is True AND ``requesting_role``
    matches ``config.access_role``. Otherwise PII fields are redacted (set to
    ``None``) in the serialized output. When PII IS disclosed, each record that
    actually carried a PII value produces a :attr:`AuditAction.PII_EXPORT` event
    in ``audit_log`` — so every PII disclosure is auditable.

    The default policy (no config / no role) redacts everything — the safe state.
    """

    config: PIIConfig | None = None
    requesting_role: str | None = None
    audit_log: AuditLog | None = None
    actor: str = "system"

    def pii_allowed(self) -> bool:
        """True if PII fields may appear in the export under this policy."""
        return bool(
            self.config
            and self.config.enabled
            and self.requesting_role is not None
            and self.requesting_role == self.config.access_role
        )


def _now() -> datetime:
    """Timezone-aware UTC timestamp for audit events (kept isolated for testing)."""
    return datetime.now(timezone.utc)


# --------------------------------------------------------------------------- #
# Output-path resolution
# --------------------------------------------------------------------------- #
def resolve_output_dir(default: Path | str = "output") -> Path:
    """Output directory, honoring the ``OUTPUT_DIR`` env var (F-1), else ``default``.

    ``default`` is typically ``settings.paths.output_dir`` so the env var is an
    operator override over the configured path rather than a replacement for it.
    """
    env = os.environ.get(OUTPUT_DIR_ENV)
    return Path(env) if env else Path(default)


# --------------------------------------------------------------------------- #
# Atomic write
# --------------------------------------------------------------------------- #
def _atomic_write(path: Path, write_fn: Callable[[object], None]) -> None:
    """Write ``path`` atomically: fill a temp file in the same dir, then rename.

    ``write_fn`` receives the open text file handle. The temp file lives in the
    destination directory so the final ``os.replace`` is a same-filesystem atomic
    rename (works on Windows and POSIX). If ``write_fn`` raises, the temp file is
    removed and no partial output is left at ``path`` — the pre-existing ``path``
    (if any) is untouched.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # newline="" so csv writes \r\n exactly once (no doubled line endings).
    tmp = path.with_name(f".{path.name}.tmp")
    try:
        with tmp.open("w", encoding="utf-8", newline="") as fh:
            write_fn(fh)
        os.replace(tmp, path)  # atomic on the same filesystem
    except BaseException:
        # Clean up the partial temp file; never leave corrupted output behind.
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass
        raise


# --------------------------------------------------------------------------- #
# Exporter protocol
# --------------------------------------------------------------------------- #
@runtime_checkable
class Exporter(Protocol):
    """A format writer: serialize page records to a single output file.

    Implementations write atomically and validate the written output against the
    spec-04 schema before returning (see :class:`CSVExporter` / :class:`JSONLExporter`).
    """

    #: File-name suffix this exporter produces (e.g. ".csv", ".jsonl").
    suffix: str

    def export(self, records: list[PageRecord], output_path: Path) -> Path:
        """Write ``records`` to ``output_path`` and return the written path."""
        ...


def _rows(
    records: Iterable[PageRecord], pii_policy: PIIExportPolicy | None = None
) -> Iterable[dict]:
    """JSON-mode dump of each record (enums -> str, dates -> ISO strings).

    Applies the D-2 PII policy: when PII is not allowed (disabled or the requesting
    role does not match), ``member_identifier`` / ``member_name`` are redacted to
    ``None`` before serialization. When PII IS allowed, a record that actually
    carried a PII value produces a PII_EXPORT audit event.
    """
    policy = pii_policy or PIIExportPolicy()
    allowed = policy.pii_allowed()
    for record in records:
        row = record.model_dump(mode="json")
        if allowed:
            if policy.audit_log is not None and any(
                row.get(f) is not None for f in PII_FIELDS
            ):
                policy.audit_log.append(
                    AuditEvent(
                        timestamp=_now(),
                        source_file_id=record.source_file_id,
                        source_page_number=record.source_page_number,
                        action=AuditAction.PII_EXPORT,
                        from_value=None,
                        to_value=",".join(
                            f for f in PII_FIELDS if row.get(f) is not None
                        ),
                        actor=policy.actor,
                        confidence=None,
                    )
                )
        else:
            for f in PII_FIELDS:
                row[f] = None
            # L-3: the extracted_fields block can also carry PII-adjacent values
            # (member_name / member_identifier) when configured as key fields. The
            # D-2 role gate governs them too — strip them here so a redacted export
            # never leaks PII through the new block that the top-level columns hide.
            extracted = row.get("extracted_fields")
            if extracted:
                for f in PII_KEY_FIELDS:
                    extracted.pop(f, None)
        yield row


class JSONLExporter:
    """Write full structured records, one JSON object per line (04 §4.3).

    Each line is ``json.dumps(record.model_dump(mode="json"))`` — the complete
    record including nested ``alternatives``. ``ensure_ascii=False`` preserves
    unicode (names, accented types) as real characters in UTF-8. PII fields are
    governed by ``pii_policy`` (D-2); default policy redacts them.
    """

    suffix = ".jsonl"

    def export(
        self,
        records: list[PageRecord],
        output_path: Path,
        pii_policy: PIIExportPolicy | None = None,
    ) -> Path:
        output_path = Path(output_path)

        def _write(fh) -> None:
            for row in _rows(records, pii_policy):
                fh.write(json.dumps(row, ensure_ascii=False))
                fh.write("\n")

        _atomic_write(output_path, _write)
        validate_exported_file(output_path, fmt="jsonl")
        logger.info("Exported %d record(s) -> %s", len(records), output_path)
        return output_path


class CSVExporter:
    """Write one row per page; columns = spec-04 field names in 04 §4.1 order.

    Uses ``csv.DictWriter`` with ``fieldnames = SPEC_04_FIELDNAMES``. The nested
    ``alternatives`` list is JSON-encoded into its single cell (CSV is flat; the
    structured form lives in the JSONL export). All other scalar fields render via
    their JSON-mode value (enums as their string value, dates as ISO, ``None`` as
    an empty cell). PII fields are governed by ``pii_policy`` (D-2); default policy
    redacts them.
    """

    suffix = ".csv"

    def export(
        self,
        records: list[PageRecord],
        output_path: Path,
        pii_policy: PIIExportPolicy | None = None,
    ) -> Path:
        output_path = Path(output_path)

        def _write(fh) -> None:
            writer = csv.DictWriter(
                fh, fieldnames=SPEC_04_FIELDNAMES, extrasaction="raise"
            )
            writer.writeheader()
            for row in _rows(records, pii_policy):
                writer.writerow(self._flatten(row))

        _atomic_write(output_path, _write)
        validate_exported_file(output_path, fmt="csv")
        logger.info("Exported %d record(s) -> %s", len(records), output_path)
        return output_path

    @staticmethod
    def _flatten(row: dict) -> dict:
        """Flatten a JSON-mode record dict into CSV-writable cells.

        Only ``alternatives`` needs flattening (a list -> a JSON string); ``None``
        becomes an empty cell (``csv`` writes ``""``). Values are copied so the
        source dict is untouched.
        """
        flat = dict(row)
        flat["alternatives"] = json.dumps(row.get("alternatives", []), ensure_ascii=False)
        # extracted_fields (L-3) is a nested mapping — JSON-encode it into its cell,
        # like alternatives (CSV is flat; the structured form lives in the JSONL).
        flat["extracted_fields"] = json.dumps(
            row.get("extracted_fields", {}), ensure_ascii=False
        )
        return flat


# --------------------------------------------------------------------------- #
# Post-export schema validation (reuses the D-1 Pydantic exit-point check)
# --------------------------------------------------------------------------- #
def _read_csv_records(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is not None and list(reader.fieldnames) != SPEC_04_FIELDNAMES:
            raise RecordValidationError(
                None,
                f"exported CSV headers do not match spec-04 field order in {path}:\n"
                f"  expected: {SPEC_04_FIELDNAMES}\n"
                f"  found:    {list(reader.fieldnames)}",
            )
        rows = []
        for raw in reader:
            row = {k: (v if v != "" else None) for k, v in raw.items()}
            # alternatives was JSON-encoded into one cell; decode for validation.
            alt = row.get("alternatives")
            row["alternatives"] = json.loads(alt) if alt else []
            # extracted_fields (L-3) was likewise JSON-encoded into one cell.
            ef = row.get("extracted_fields")
            row["extracted_fields"] = json.loads(ef) if ef else {}
            rows.append(row)
        return rows


def _read_jsonl_records(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise RecordValidationError(
                    None, f"invalid JSON on line {lineno} of {path}: {exc}", original=exc
                ) from exc
    return rows


def validate_exported_file(path: Path, *, fmt: str, sample: int | None = None) -> int:
    """Re-read an exported file and validate its records against spec 04 (F-1 Task 3).

    Validates what was actually *written* (a stronger check than validating the
    in-memory records): parses the file back and runs each record through the D-1
    ``validate_record`` (``PageRecord.model_validate``). Fails fast with a clear
    :class:`~backend.errors.RecordValidationError` naming the offending row.

    ``fmt`` is ``"csv"`` or ``"jsonl"``. ``sample`` optionally limits validation to
    the first N records (the story allows "a sample or all"); ``None`` validates
    all. Returns the number of records validated.
    """
    path = Path(path)
    if fmt == "csv":
        raw_records = _read_csv_records(path)
    elif fmt == "jsonl":
        raw_records = _read_jsonl_records(path)
    else:
        raise ValueError(f"unknown export format {fmt!r} (expected 'csv' or 'jsonl')")

    subset = raw_records if sample is None else raw_records[:sample]
    failures: list[str] = []
    for idx, raw in enumerate(subset):
        try:
            # Build a PageRecord from the parsed row, then run the D-1 exit check.
            validate_record(PageRecord.model_validate(raw))
        except (ValidationError, RecordValidationError) as exc:
            failures.append(f"[row {idx}] {exc}")
    if failures:
        raise RecordValidationError(
            None,
            f"{len(failures)} exported record(s) failed spec-04 validation in {path}:\n"
            + "\n".join(failures),
        )
    return len(subset)


# --------------------------------------------------------------------------- #
# Backward-compatible module-level helpers (delegate to the exporters)
# --------------------------------------------------------------------------- #
def write_csv(records: list[PageRecord], path: Path) -> None:
    """One row per page; columns = spec-04 field names. Delegates to CSVExporter."""
    CSVExporter().export(records, Path(path))


def write_jsonl(records: list[PageRecord], path: Path) -> None:
    """Full structured records, one per line. Delegates to JSONLExporter."""
    JSONLExporter().export(records, Path(path))


# --------------------------------------------------------------------------- #
# F-2 — Per-document-instance rollup (04 §4.4)
# --------------------------------------------------------------------------- #
# Documented rollup schema (field order for both CSV columns and JSONL keys).
# page_range is rendered as "N-M" over source_page_numbers (single page -> "N").
# overall_review_status uses the repo's ReviewStatus values (auto_approved /
# needs_review / reviewed / rejected) — F-2's "auto_filed" maps to auto_approved,
# consistent with the D-3 routing vocabulary already in the codebase.
ROLLUP_FIELDNAMES: tuple[str, ...] = (
    "document_instance_id",
    "document_type",
    "document_family",
    "page_range",
    "page_count",
    "min_confidence",
    "overall_review_status",
)

# Fixed rollup output filenames (F-3 idempotency: fixed names -> comparable runs).
ROLLUP_CSV = "rollup.csv"
ROLLUP_JSONL = "rollup.jsonl"


def rollup_instances(records: list[PageRecord]) -> list[InstanceRollup]:
    """Group page records by ``document_instance_id`` into per-instance summaries.

    F-2 Task 1 (04 §4.4). Runs after all pages are processed (batch, not streaming):
    for each instance it computes the page span over ``source_page_number``
    (``page_start``/``page_end``), ``page_count``, the ``lowest_page_confidence``,
    and the overall ``review_status`` (``needs_review`` if ANY page in the instance
    needs review, else ``auto_approved`` — F-2's "auto_filed"). ``document_type`` /
    ``document_family`` are taken from the instance's first page (its pages share a
    type by construction — C4).

    Instances are returned in first-seen order (stable across reruns). Raises
    :class:`~backend.errors.RecordValidationError` if a record is missing its
    ``document_instance_id`` (an incomplete record that should never reach export).
    """
    groups: dict[str, list[PageRecord]] = {}
    for record in records:
        instance_id = record.document_instance_id
        if not instance_id:
            raise RecordValidationError(
                record,
                f"cannot roll up: page {record.source_file_name} "
                f"p{record.source_page_number} has no document_instance_id",
            )
        groups.setdefault(instance_id, []).append(record)

    rollups: list[InstanceRollup] = []
    for instance_id, pages in groups.items():
        page_numbers = [p.source_page_number for p in pages]
        first = pages[0]
        needs_review = any(
            p.review_status is ReviewStatus.NEEDS_REVIEW for p in pages
        )
        rollups.append(
            InstanceRollup(
                document_instance_id=instance_id,
                document_type=first.document_type,
                document_family=first.document_family,
                page_start=min(page_numbers),
                page_end=max(page_numbers),
                page_count=len(pages),
                lowest_page_confidence=min(p.classification_confidence for p in pages),
                review_status=(
                    ReviewStatus.NEEDS_REVIEW if needs_review else ReviewStatus.AUTO_APPROVED
                ),
            )
        )
    return rollups


def _rollup_row(rollup: InstanceRollup) -> dict:
    """Render one InstanceRollup as the F-2 export schema (page_range as 'N-M')."""
    page_range = (
        str(rollup.page_start)
        if rollup.page_start == rollup.page_end
        else f"{rollup.page_start}-{rollup.page_end}"
    )
    return {
        "document_instance_id": rollup.document_instance_id,
        "document_type": rollup.document_type,
        "document_family": rollup.document_family,
        "page_range": page_range,
        "page_count": rollup.page_count,
        "min_confidence": rollup.lowest_page_confidence,
        "overall_review_status": rollup.review_status.value,
    }


def write_rollup_csv(rollups: list[InstanceRollup], path: Path) -> Path:
    """Write the instance rollup as CSV (one row per instance). Atomic (F-1 infra)."""
    path = Path(path)

    def _write(fh) -> None:
        writer = csv.DictWriter(fh, fieldnames=ROLLUP_FIELDNAMES, extrasaction="raise")
        writer.writeheader()
        for rollup in rollups:
            writer.writerow(_rollup_row(rollup))

    _atomic_write(path, _write)
    logger.info("Exported %d rollup row(s) -> %s", len(rollups), path)
    return path


def write_rollup_jsonl(rollups: list[InstanceRollup], path: Path) -> Path:
    """Write the instance rollup as JSONL (one JSON object per instance). Atomic."""
    path = Path(path)

    def _write(fh) -> None:
        for rollup in rollups:
            fh.write(json.dumps(_rollup_row(rollup), ensure_ascii=False))
            fh.write("\n")

    _atomic_write(path, _write)
    logger.info("Exported %d rollup row(s) -> %s", len(rollups), path)
    return path


def export_rollup(
    records: list[PageRecord],
    output_dir: Path | str,
    *,
    formats: Iterable[str] = ("csv", "jsonl"),
) -> dict[str, Path]:
    """Aggregate + write the per-instance rollup alongside the per-page export (F-2).

    Single entry point the pipeline can call after page export: it rolls the
    records up and writes ``rollup.csv`` / ``rollup.jsonl`` (per ``formats``, same
    choice as F-1) under ``output_dir``. Returns ``{format -> written path}``.
    Rollup rows carry no PII, so no export role gate applies (unlike page records).
    """
    rollups = rollup_instances(records)
    out_dir = Path(output_dir)
    wanted = {f.strip().lower() for f in formats}
    written: dict[str, Path] = {}
    if "csv" in wanted:
        written["rollup_csv"] = write_rollup_csv(rollups, out_dir / ROLLUP_CSV)
    if "jsonl" in wanted:
        written["rollup_jsonl"] = write_rollup_jsonl(rollups, out_dir / ROLLUP_JSONL)
    return written
