"""S-5 — Artifact retention policies (storage governance).

A configurable, auditable cleanup job that deletes run artifacts, thumbnails, and
packages once they age past their per-class retention window, so on-prem storage
is governed rather than growing without bound (05 C10; spec 00 §5/§6 auditability).

Three invariants define this module:

* **Fail closed.** Only files that match a *known, deletable* artifact class are
  ever candidates; anything unrecognized is left untouched. And a class is deleted
  only when its policy is explicitly ``enabled`` (the config default is ``False``),
  so a missing/omitted/incomplete policy never deletes.

* **Manifests and the audit trail are never deletable — enforced in code.** The
  exclusion (:data:`PROTECTED_BASENAMES`) is a hard-coded guard, NOT sourced from
  the retention config, so no config value — not even a malicious one — can reach
  them (S-5 §4). The guard is checked before any classification or config lookup,
  and again immediately before a physical delete (defense in depth).

* **Every deletion is auditable.** Each real deletion appends one event to the
  existing hash-chained audit log (C9/E-3) via the same :class:`AuditWriter` — no
  second, separate log. ``--dry-run`` deletes nothing and logs nothing.
"""
from __future__ import annotations

import fnmatch
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from backend.audit import AuditWriter
from backend.config import RetentionClassConfig, RetentionConfig, Settings
from backend.models import AuditAction, AuditEvent

logger = logging.getLogger(__name__)

#: Actor recorded on every retention deletion — the job itself, never a human.
RETENTION_ACTOR = "retention-job"

#: Artifact class names. These MUST match the field names on
#: :class:`~backend.config.RetentionConfig`.
RUN_ARTIFACTS = "run_artifacts"
THUMBNAILS = "thumbnails"
PACKAGES = "packages"
ARTIFACT_CLASSES: tuple[str, ...] = (RUN_ARTIFACTS, THUMBNAILS, PACKAGES)

#: The API writes uploads (and their per-page thumbnails) here. Mirrored as a
#: module constant so retention can find them without importing the API layer
#: (which would drag in its heavier dependencies).
DEFAULT_UPLOADS_DIR = Path("tmp/uploads")

# --------------------------------------------------------------------------- #
# Hard-coded exclusion guard (S-5 §4)
# --------------------------------------------------------------------------- #
#: Manifests and the audit trail. NEVER sourced from the retention config — a
#: config error (or a malicious config) must never be able to delete these, so
#: the guard lives in code. Matched on basename, case-insensitively.
PROTECTED_BASENAMES: frozenset[str] = frozenset(
    {
        # Audit trail (C9/E-3): the authoritative hash-chained log + its exports.
        "audit.db",
        "audit.csv",
        "access_audit.db",  # Epic-M global access-audit log
        "pageiq.audit.log",  # PII-export audit log (JSONL)
        # Manifests + package reconciliation proof: the record of what a run
        # produced, what it maps to, and how it verified.
        "manifest.csv",
        "manifest.jsonl",
        "reconciliation.json",
    }
)

_PROTECTED_CASEFOLDED: frozenset[str] = frozenset(b.casefold() for b in PROTECTED_BASENAMES)

# --------------------------------------------------------------------------- #
# Artifact classification
# --------------------------------------------------------------------------- #
# A file is a deletion candidate only if it matches one of these. Matching is by
# known artifact basename / glob (NOT by parsing a date out of the filename); the
# artifact's AGE comes from its filesystem timestamp. Unknown files never match
# and are therefore never touched.
_RUN_ARTIFACT_BASENAMES: frozenset[str] = frozenset(
    {
        "page_records.csv",
        "page_records.jsonl",
        "page_records.original.jsonl",
        "review_queue.jsonl",
        "ingest_errors.json",
        "page_text.jsonl",
        "rollup.csv",
        "rollup.jsonl",
        "corrections.db",
        "corrections.csv",
    }
)
_THUMBNAIL_GLOBS: tuple[str, ...] = ("thumb-*.png", "page-*.png")
_PACKAGE_BASENAMES: frozenset[str] = frozenset({"package.zip"})
_PACKAGE_DIR_NAME = "package"


def is_protected(path: Path) -> bool:
    """True if ``path`` is a manifest or part of the audit trail — never deletable.

    The hard-coded guard mandated by S-5 §4: independent of any config value.
    Case-insensitive on the basename so a filesystem quirk can't slip a protected
    file past the guard.
    """
    return path.name.casefold() in _PROTECTED_CASEFOLDED


def classify_artifact(path: Path) -> str | None:
    """Return the deletable artifact class for ``path``, or ``None`` if unrecognized.

    Recognized classes only — anything else returns ``None`` and is never deleted
    (fail-closed). A protected file (manifest / audit trail) always returns
    ``None`` so it can never be classified as deletable.
    """
    if is_protected(path):
        return None
    name = path.name
    if name in _RUN_ARTIFACT_BASENAMES:
        return RUN_ARTIFACTS
    if any(fnmatch.fnmatch(name, glob) for glob in _THUMBNAIL_GLOBS):
        return THUMBNAILS
    if name in _PACKAGE_BASENAMES or path.parent.name == _PACKAGE_DIR_NAME:
        return PACKAGES
    return None


def default_roots(settings: Settings) -> list[Path]:
    """Directories the retention job scans by default.

    Run artifacts and packages live under the configured output dir; thumbnails
    live under the uploads dir the API writes to. Both are scanned recursively and
    every file is classified by artifact class, so overlap between roots is
    harmless (each file is considered once per walk).
    """
    roots: list[Path] = []
    for candidate in (Path(settings.paths.output_dir), DEFAULT_UPLOADS_DIR):
        if candidate not in roots:
            roots.append(candidate)
    return roots


# --------------------------------------------------------------------------- #
# Results
# --------------------------------------------------------------------------- #
@dataclass
class DeletionRecord:
    """One artifact the job deleted (or, in dry-run, would delete)."""

    path: Path
    artifact_class: str
    retention_days: int
    age_days: int


@dataclass
class RetentionReport:
    """Outcome of a retention run."""

    dry_run: bool
    deleted: list[DeletionRecord] = field(default_factory=list)
    #: Classes skipped because their policy is disabled/omitted (fail-closed).
    skipped_classes: list[str] = field(default_factory=list)

    @property
    def count(self) -> int:
        return len(self.deleted)

    def summary(self) -> str:
        verb = "Would delete" if self.dry_run else "Deleted"
        suffix = " [dry-run]" if self.dry_run else ""
        return f"{verb} {self.count} artifact(s){suffix}"


# --------------------------------------------------------------------------- #
# The job
# --------------------------------------------------------------------------- #
class RetentionJob:
    """Enforces per-class retention windows over a set of root directories.

    Construct with the resolved :class:`~backend.config.RetentionConfig`, the roots
    to scan, and an :class:`~backend.audit.AuditWriter` deletions are logged to.
    ``now`` is injectable so tests are deterministic. Call :meth:`run` (optionally
    ``dry_run=True``).

    Idempotent and safe to run repeatedly: it only logs *real* deletions, and a
    deleted file is gone on the next walk, so a second run with nothing new to
    delete is a clean no-op with no duplicate audit entries.
    """

    def __init__(
        self,
        retention: RetentionConfig,
        roots: list[Path] | list[str],
        *,
        audit_writer: AuditWriter,
        now: datetime | None = None,
    ) -> None:
        self._retention = retention
        self._roots = [Path(r) for r in roots]
        self._audit = audit_writer
        self._now = now or datetime.now(timezone.utc)

    def _policy_for(self, artifact_class: str) -> RetentionClassConfig:
        return getattr(self._retention, artifact_class)

    def _age_days(self, path: Path) -> int:
        mtime = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
        return (self._now - mtime).days

    def run(self, *, dry_run: bool = False) -> RetentionReport:
        report = RetentionReport(dry_run=dry_run)
        enabled = {name for name in ARTIFACT_CLASSES if self._policy_for(name).enabled}
        report.skipped_classes = sorted(set(ARTIFACT_CLASSES) - enabled)

        seen: set[Path] = set()
        for root in self._roots:
            if not root.exists():
                continue
            for path in sorted(root.rglob("*")):
                if not path.is_file():
                    continue
                resolved = path.resolve()
                if resolved in seen:  # overlapping roots: consider each file once
                    continue
                seen.add(resolved)

                # HARD GUARD FIRST — before any classification or config lookup.
                if is_protected(path):
                    continue
                artifact_class = classify_artifact(path)
                if artifact_class is None or artifact_class not in enabled:
                    continue
                policy = self._policy_for(artifact_class)
                age = self._age_days(path)
                if age < policy.retention_days:
                    continue

                report.deleted.append(
                    DeletionRecord(
                        path=path,
                        artifact_class=artifact_class,
                        retention_days=policy.retention_days,
                        age_days=age,
                    )
                )
                if dry_run:
                    logger.info(
                        "retention: WOULD delete %s (%s, %dd old, window %dd)",
                        path, artifact_class, age, policy.retention_days,
                    )
                    continue
                self._delete_and_log(path, artifact_class, policy.retention_days)

        logger.info(
            "retention: %s %d artifact(s)%s",
            "would delete" if dry_run else "deleted",
            report.count,
            " [dry-run]" if dry_run else "",
        )
        return report

    def _delete_and_log(self, path: Path, artifact_class: str, retention_days: int) -> None:
        # Defense in depth: never physically delete a protected file, even if a
        # future change somehow let one reach here.
        if is_protected(path):
            logger.warning("retention: refused to delete protected artifact %s", path)
            return
        path.unlink()
        self._audit.append(
            AuditEvent(
                timestamp=self._now,
                source_file_id=None,  # batch-scoped -> page_id stored as NULL
                source_page_number=None,
                action=AuditAction.RETENTION_DELETED,
                from_value=artifact_class,  # the artifact class
                to_value=str(path),  # the deleted artifact's path
                actor=RETENTION_ACTOR,
                confidence=None,
                outcome=f"retention_days={retention_days}",
            )
        )
        logger.info("retention: deleted %s (%s)", path, artifact_class)
