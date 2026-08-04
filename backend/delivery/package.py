"""N-COMBINED T5 — package builder.

Assemble the finished, repository-ready deliverable from a run's records: split
each document instance into a byte-preserved PDF (T1), dropping separators (T2) and
holding unresolved instances (T3), file each output under its convention path (T4),
and write a **manifest** — ``manifest.csv`` *and* ``manifest.jsonl`` — linking every
output file to its page records, metadata, and source blob/pages, with a **SHA-256
per output PDF**. The package is either a folder tree or a single zip
(``delivery.package_format``).

This is the "one handoff artifact" rule of the delivery contract (N-COMBINED §1):
one PDF per document, named by convention, filed correctly, listed in the manifest.
It is a transient on-prem hand-off, not a store DocSort operates (see the package
docstring in :mod:`backend.delivery`).

Idempotency (N-COMBINED §0.5 / AC5)
-----------------------------------
Same input -> same package. The split stage writes instances in a stable order and
normalizes PDF metadata (so per-PDF bytes and their SHA-256 are reproducible), the
naming stage resolves collisions deterministically, and the manifest carries the
run's **frozen** ``run_timestamp`` (never ``datetime.now()``). The zip layout stamps
a fixed entry timestamp so the archive bytes are reproducible too.

Nothing is lost unaccounted for (N-COMBINED §1)
-----------------------------------------------
The manifest records four kinds of entry, so every source page is accounted for and
reconciliation (T6) can certify the package: ``document`` (a shipped output PDF),
``dropped_page`` (a blank/separator page excluded per T2), ``held_document`` (an
instance held for review per T3), and ``duplicate_page`` (a page withheld because the
destination already has it, O-6 AC-O6-6). Held documents are kept OUT of the package
tree but listed in the manifest.

A withheld duplicate gets its own ``kind`` rather than reusing ``dropped_page``
because the two say different things to an auditor: a dropped page is a separator
sheet that was never a document, whereas a withheld duplicate is a *real* document
deliberately not shipped because it was already delivered. Its row names the prior
instance in ``reason``, so the manifest states not merely that a page was withheld
but which already-delivered page it duplicates — the exclusion is self-justifying.

Reconciliation (N-COMBINED §1 / AC6, T6)
----------------------------------------
Before anything is written, the builder reconciles the split via
:func:`backend.delivery.reconcile.reconcile`: ``source pages in == output +
dropped + held`` with zero unexplained remainder. A mismatch raises
:class:`~backend.errors.ReconciliationError` and aborts the build, so a silent
shortfall never reaches disk. On success the certification is written alongside the
manifests as ``reconciliation.json`` — the package's proof (§4).
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path, PurePosixPath

from backend.audit import _page_id
from backend.config import DeliveryConfig
from backend.delivery.naming import resolve_output_path
from backend.delivery.reconcile import ReconciliationReport, reconcile
from backend.delivery.split import SplitDocument, SplitResult, split_blob
from backend.export import _atomic_write
from backend.models import PageHandle, PageRecord
from backend.segment import DocumentInstance

logger = logging.getLogger(__name__)

# Fixed manifest filenames (idempotency: fixed names -> comparable re-runs).
MANIFEST_CSV = "manifest.csv"
MANIFEST_JSONL = "manifest.jsonl"
RECONCILIATION_JSON = "reconciliation.json"
PACKAGE_ZIP = "package.zip"

# Manifest columns (CSV order == JSONL key order). One row per output document,
# dropped page, held document, or withheld duplicate — so the manifest accounts for
# every source page.
MANIFEST_FIELDNAMES: tuple[str, ...] = (
    "kind",              # "document" | "dropped_page" | "held_document" | "duplicate_page"
    "output_path",       # relative path in the package (documents only)
    "sha256",            # SHA-256 of the output PDF (documents only)
    "instance_id",
    "document_type",
    "document_family",
    "page_count",
    "needs_review",      # true for a flagged/held document
    "reason",            # drop reason (blank/separator) or "needs_review"
    "source_pages",      # [{source_file_id, source_file_name, source_page_number}, ...]
    "page_ids",          # ["<file_id>#p<n>", ...] linking to page records
    "run_timestamp",     # frozen run timestamp (ISO-8601), never now()
)

# Fixed zip entry timestamp so the archive bytes are reproducible (§0.5). The zip
# format stores a per-entry mtime; pinning it removes the only run-to-run variation.
_ZIP_EPOCH = (1980, 1, 1, 0, 0, 0)


# --------------------------------------------------------------------------- #
# Result
# --------------------------------------------------------------------------- #
@dataclass
class PackageResult:
    """Everything the package build produced (paths, checksums, and the split)."""

    output_dir: Path
    package_format: str
    manifest_csv: Path
    manifest_jsonl: Path
    split: SplitResult
    zip_path: Path | None = None
    # relative output path -> SHA-256 of the written PDF (documents only).
    checksums: dict[str, str] = field(default_factory=dict)
    # The full manifest as structured rows (same content as manifest.jsonl).
    manifest: list[dict] = field(default_factory=list)
    # The reconciliation certification (T6): pages_in == out + dropped + held.
    reconciliation: ReconciliationReport | None = None
    reconciliation_json: Path | None = None

    @property
    def document_count(self) -> int:
        return self.split.document_count

    @property
    def pages_packaged(self) -> int:
        return self.split.pages_written

    def summary(self) -> str:
        """One-line human summary for CLI/API output."""
        where = self.zip_path if self.zip_path is not None else self.output_dir
        duplicate = (
            f", {self.split.pages_duplicate} duplicate withheld"
            if self.split.duplicate_pages else ""
        )
        return (
            f"{self.document_count} document(s), {self.pages_packaged} page(s) "
            f"packaged to {where}; {self.split.held_count} held, "
            f"{self.split.pages_dropped} separator/blank dropped{duplicate}, "
            f"{len(self.split.skipped_pages)} skipped."
        )


# --------------------------------------------------------------------------- #
# Core builder
# --------------------------------------------------------------------------- #
def build_package(
    records: Sequence[PageRecord],
    instances: Sequence[DocumentInstance],
    locators: Sequence[PageHandle],
    output_dir: Path | str,
    *,
    config: DeliveryConfig | None = None,
    run_timestamp: datetime | None = None,
    quarantined_page_ids: Sequence[str] = (),
) -> PackageResult:
    """Build the delivery package + manifest for a run under ``output_dir``.

    Splits ``instances`` into byte-preserved PDFs (dropping separators / holding
    needs_review per ``config``), files each shipped document under its
    convention path (``config.naming_template``), writes the package as a folder
    tree or a single ``package.zip`` (``config.package_format``), and writes
    ``manifest.csv`` + ``manifest.jsonl`` (a SHA-256 per output PDF, plus rows for
    every dropped page and held document).

    ``run_timestamp`` is frozen into the manifest (§0.5); when ``None`` it is taken
    from the records' ``classified_at`` (all pages of a run share it) so the CLI can
    rebuild an identical package without re-classifying. Returns a
    :class:`PackageResult`.

    ``quarantined_page_ids`` are pages of this run that failed processing and are
    held in quarantine (O-5). They produced no record, so they are not shipped,
    dropped, or held — they are their own accounted-for category in the
    reconciliation equation. Passing them is what lets a batch containing a failed
    page reconcile to zero remainder instead of failing the build over a page the
    operator already knows about and can retry.
    """
    config = config or DeliveryConfig()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    split = split_blob(instances, locators, records, config=config)

    # T6 / AC6: reconcile BEFORE writing anything — pages_in must equal
    # out + dropped + held + quarantined with zero unexplained remainder. A mismatch
    # raises ReconciliationError here, so a silent shortfall never reaches disk.
    reconciliation = reconcile(records, split, quarantined_ids=quarantined_page_ids)

    ts = run_timestamp or (records[0].classified_at if records else None)
    ts_iso = ts.isoformat() if ts is not None else ""
    records_by_key = {(r.source_file_id, r.source_page_number): r for r in records}

    # Name each shipped document (deterministic collision resolution, T4) and
    # collect its output bytes + checksum.
    taken: set[str] = set()
    outputs: list[tuple[str, SplitDocument, str]] = []  # (rel_path, doc, sha256)
    for doc in split.documents:
        record = _first_record(doc, records_by_key)
        rel_path = resolve_output_path(
            record,
            config.naming_template,
            taken=taken,
            null_placeholder=config.null_field_placeholder,
            sanitize_replacement=config.sanitize_replacement,
        )
        sha = hashlib.sha256(doc.pdf_bytes).hexdigest()
        outputs.append((rel_path, doc, sha))

    checksums = {rel_path: sha for rel_path, _doc, sha in outputs}

    # Write the package tree or zip.
    zip_path: Path | None = None
    if config.package_format == "zip":
        zip_path = output_dir / PACKAGE_ZIP
        _write_zip(zip_path, outputs)
    else:
        _write_tree(output_dir, outputs)

    # Build + write the manifest (documents, then held, then dropped).
    manifest = _build_manifest(split, outputs, records_by_key, ts_iso)
    manifest_csv = output_dir / MANIFEST_CSV
    manifest_jsonl = output_dir / MANIFEST_JSONL
    _write_manifest_csv(manifest_csv, manifest)
    _write_manifest_jsonl(manifest_jsonl, manifest)

    # The reconciliation certification travels with the package as its proof (§4).
    reconciliation_json = output_dir / RECONCILIATION_JSON
    _write_reconciliation(reconciliation_json, reconciliation, ts_iso)

    # O-6 AC-O6-5 — record that these pages actually SHIPPED, and where. Done last,
    # after every artifact is on disk, so a package that failed to write never leaves
    # fingerprints claiming delivery. This is what lets a duplicate detected in a
    # later wave tell the reviewer "the original was delivered, at <path>" rather than
    # only "an earlier instance exists" — the two warrant different decisions.
    _mark_packaged(outputs, zip_path or output_dir)

    result = PackageResult(
        output_dir=output_dir,
        package_format=config.package_format,
        manifest_csv=manifest_csv,
        manifest_jsonl=manifest_jsonl,
        split=split,
        zip_path=zip_path,
        checksums=checksums,
        manifest=manifest,
        reconciliation=reconciliation,
        reconciliation_json=reconciliation_json,
    )
    logger.info("delivery.package: %s", result.summary())
    return result


def _mark_packaged(
    outputs: list[tuple[str, SplitDocument, str]], package_root: Path
) -> None:
    """Flag every shipped page's fingerprint as delivered (O-6 AC-O6-5).

    Best-effort by design, and the reasoning matches the rest of O-6: the package is
    already written and reconciled at this point, so failing the build over a
    bookkeeping update would destroy a good delivery to protect a hint. A fingerprint
    that misses its ``packaged`` flag still matches — a later duplicate is still
    detected and still linked — it simply cannot add "and the original shipped here".
    Degraded detail, never a lost delivery or a missed duplicate.

    Skipped entirely when the fingerprint store has no table (duplicate detection was
    never enabled for this deployment), so a package build on a database that has not
    run migration 0009 behaves exactly as it did before O-6.
    """
    if not outputs:
        return
    try:
        from backend.batch.fingerprints import FingerprintStore

        store = FingerprintStore()
    except Exception as exc:  # noqa: BLE001 - a store outage must not fail a package
        logger.warning(
            "delivery.package: fingerprint store unavailable (%s); shipped pages "
            "not flagged as packaged (O-6 links stay valid, without a package path)",
            type(exc).__name__,
        )
        return
    try:
        for rel_path, doc, _sha in outputs:
            # Each document records its OWN path, so a later duplicate is pointed at
            # the file that holds it rather than at the package root.
            store.mark_packaged(
                _page_ids(doc),
                package_path=str(PurePosixPath(package_root.name) / rel_path),
            )
    except Exception as exc:  # noqa: BLE001 - see the docstring
        logger.warning(
            "delivery.package: could not flag shipped pages as packaged (%s); "
            "duplicate links remain valid without a package path",
            type(exc).__name__,
        )
    finally:
        store.close()


def _first_record(
    doc: SplitDocument, records_by_key: dict[tuple[str, int], PageRecord]
) -> PageRecord:
    """The PageRecord for a document's first page — the source of its naming fields.

    A document's pages share document_type/family (C4), and the naming template's
    document_date/form_code come from the (first) page's record. Records always
    cover the run's pages, so a missing record means the inputs are inconsistent —
    fail loudly rather than filing a document under a guessed name.
    """
    first = doc.pages[0]
    record = records_by_key.get((first.source_file_id, first.source_page_number))
    if record is None:
        raise ValueError(
            f"no page record for {first.source_file_name} p{first.source_page_number} "
            f"(instance {doc.instance_id}); records must cover every packaged page."
        )
    return record


# --------------------------------------------------------------------------- #
# Package writers
# --------------------------------------------------------------------------- #
def _write_tree(output_dir: Path, outputs: list[tuple[str, SplitDocument, str]]) -> None:
    """Write each document to ``output_dir/<rel_path>`` (folder-tree layout)."""
    for rel_path, doc, _sha in outputs:
        target = output_dir.joinpath(*PurePosixPath(rel_path).parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(doc.pdf_bytes)


def _write_zip(zip_path: Path, outputs: list[tuple[str, SplitDocument, str]]) -> None:
    """Write a single, reproducible zip of the documents (fixed entry mtime, §0.5).

    Written atomically (build in memory, then replace) so a failure never leaves a
    partial archive, and with a pinned entry timestamp + deflate so the bytes are
    identical on a re-run of the same input.
    """
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel_path, doc, _sha in outputs:
            info = zipfile.ZipInfo(filename=rel_path, date_time=_ZIP_EPOCH)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            zf.writestr(info, doc.pdf_bytes)
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    zip_path.write_bytes(buffer.getvalue())


# --------------------------------------------------------------------------- #
# Manifest
# --------------------------------------------------------------------------- #
def _build_manifest(
    split: SplitResult,
    outputs: list[tuple[str, SplitDocument, str]],
    records_by_key: dict[tuple[str, int], PageRecord],
    ts_iso: str,
) -> list[dict]:
    """Assemble manifest rows: shipped documents, then held documents, then drops."""
    rows: list[dict] = []

    for rel_path, doc, sha in outputs:
        rows.append(
            {
                "kind": "document",
                "output_path": rel_path,
                "sha256": sha,
                "instance_id": doc.instance_id,
                "document_type": doc.document_type,
                "document_family": doc.document_family,
                "page_count": doc.page_count,
                "needs_review": doc.needs_review,
                "reason": "needs_review" if doc.needs_review else "",
                "source_pages": _source_pages(doc),
                "page_ids": _page_ids(doc),
                "run_timestamp": ts_iso,
            }
        )

    for doc in split.held_documents:
        rows.append(
            {
                "kind": "held_document",
                "output_path": "",
                "sha256": "",
                "instance_id": doc.instance_id,
                "document_type": doc.document_type,
                "document_family": doc.document_family,
                "page_count": doc.page_count,
                "needs_review": True,
                "reason": "needs_review",
                "source_pages": _source_pages(doc),
                "page_ids": _page_ids(doc),
                "run_timestamp": ts_iso,
            }
        )

    for dropped in split.dropped_pages:
        record = records_by_key.get((dropped.source_file_id, dropped.source_page_number))
        source_file_name = record.source_file_name if record is not None else ""
        rows.append(
            {
                "kind": "dropped_page",
                "output_path": "",
                "sha256": "",
                "instance_id": dropped.instance_id,
                "document_type": "",
                "document_family": "",
                "page_count": 1,
                "needs_review": False,
                "reason": dropped.reason,
                "source_pages": [
                    {
                        "source_file_id": dropped.source_file_id,
                        "source_file_name": source_file_name,
                        "source_page_number": dropped.source_page_number,
                    }
                ],
                "page_ids": [_page_id(dropped.source_file_id, dropped.source_page_number)],
                "run_timestamp": ts_iso,
            }
        )

    # O-6 AC-O6-6 — pages withheld because the destination already has them. Last,
    # after the drops, so the manifest reads shipped -> held -> dropped -> withheld.
    for duplicate in split.duplicate_pages:
        record = records_by_key.get(
            (duplicate.source_file_id, duplicate.source_page_number)
        )
        source_file_name = record.source_file_name if record is not None else ""
        # The reason NAMES the prior instance, so the row justifies itself without a
        # second lookup. Ids only — never page content (S-1).
        reason = "duplicate"
        if duplicate.duplicate_of_page_id:
            reason = f"duplicate of {duplicate.duplicate_of_page_id}"
            if duplicate.duplicate_of_wave_id:
                reason += f" (wave {duplicate.duplicate_of_wave_id})"
        rows.append(
            {
                "kind": "duplicate_page",
                "output_path": "",
                "sha256": "",
                "instance_id": duplicate.instance_id,
                "document_type": record.document_type if record is not None else "",
                "document_family": record.document_family if record is not None else "",
                "page_count": 1,
                # A withheld duplicate is held for a human by AC-O6-2, so the manifest
                # agrees with routing rather than reporting it as a clean exclusion.
                "needs_review": True,
                "reason": reason,
                "source_pages": [
                    {
                        "source_file_id": duplicate.source_file_id,
                        "source_file_name": source_file_name,
                        "source_page_number": duplicate.source_page_number,
                    }
                ],
                "page_ids": [
                    _page_id(duplicate.source_file_id, duplicate.source_page_number)
                ],
                "run_timestamp": ts_iso,
            }
        )

    return rows


def _source_pages(doc: SplitDocument) -> list[dict]:
    return [
        {
            "source_file_id": p.source_file_id,
            "source_file_name": p.source_file_name,
            "source_page_number": p.source_page_number,
        }
        for p in doc.pages
    ]


def _page_ids(doc: SplitDocument) -> list[str]:
    return [_page_id(p.source_file_id, p.source_page_number) for p in doc.pages]


def _write_manifest_csv(path: Path, manifest: list[dict]) -> None:
    """Write the manifest as CSV; list cells are JSON-encoded, bools lowercased."""

    def _write(fh) -> None:
        writer = csv.DictWriter(fh, fieldnames=MANIFEST_FIELDNAMES, extrasaction="raise")
        writer.writeheader()
        for row in manifest:
            writer.writerow(_csv_row(row))

    _atomic_write(path, _write)
    logger.info("delivery.package: wrote %d manifest row(s) -> %s", len(manifest), path)


def _write_manifest_jsonl(path: Path, manifest: list[dict]) -> None:
    """Write the manifest as JSONL, one structured object per line."""

    def _write(fh) -> None:
        for row in manifest:
            fh.write(json.dumps(row, ensure_ascii=False))
            fh.write("\n")

    _atomic_write(path, _write)


def _write_reconciliation(
    path: Path, reconciliation: ReconciliationReport, ts_iso: str
) -> None:
    """Write the reconciliation certification as JSON (the package's proof, §4)."""
    payload = {**reconciliation.to_dict(), "run_timestamp": ts_iso}

    def _write(fh) -> None:
        fh.write(json.dumps(payload, ensure_ascii=False, indent=2))
        fh.write("\n")

    _atomic_write(path, _write)


def _csv_row(row: dict) -> dict:
    """Flatten a manifest row for CSV: list fields -> JSON strings, bool -> true/false."""
    flat = dict(row)
    flat["source_pages"] = json.dumps(row["source_pages"], ensure_ascii=False)
    flat["page_ids"] = json.dumps(row["page_ids"], ensure_ascii=False)
    flat["needs_review"] = "true" if row["needs_review"] else "false"
    return flat


# --------------------------------------------------------------------------- #
# Instance reconstruction (for the CLI over an existing run's output)
# --------------------------------------------------------------------------- #
def instances_from_records(records: Sequence[PageRecord]) -> list[DocumentInstance]:
    """Rebuild the C4 document instances from a run's page records.

    A run's ``page_records.jsonl`` preserves page order, and every page carries its
    ``document_instance_id`` (and shared type/family), so the instances — including
    their ``page_indices`` into the run's page order — are exactly recoverable
    without re-segmenting. Instances are returned in first-seen order (matching the
    split stage's expectations).
    """
    by_id: dict[str, DocumentInstance] = {}
    order: list[str] = []
    for index, record in enumerate(records):
        instance_id = record.document_instance_id
        instance = by_id.get(instance_id)
        if instance is None:
            instance = DocumentInstance(
                instance_id=instance_id,
                document_type=record.document_type,
                document_family=record.document_family,
                page_indices=[],
            )
            by_id[instance_id] = instance
            order.append(instance_id)
        instance.page_indices.append(index)
    return [by_id[instance_id] for instance_id in order]


def build_package_from_run(
    input_dir: Path | str,
    output_dir: Path | str,
    *,
    package_dir: Path | str | None = None,
    settings=None,
    run_timestamp: datetime | None = None,
) -> PackageResult:
    """Build a package from an existing run's output dir, re-ingesting the sources.

    Reads ``page_records.jsonl`` from ``output_dir`` (the run's classified records)
    and re-ingests ``input_dir`` to recover the source-file locators (page paths) —
    ingest only, **never re-classifying** (§0.4). The re-ingested page stream must
    line up with the run's records (same source folder, same order); a mismatch
    raises loudly rather than producing a wrong package. Writes the package under
    ``package_dir`` (default ``<output_dir>/package``). ``run_timestamp`` defaults to
    the records' frozen ``classified_at`` so re-runs are byte-identical.
    """
    # Local imports keep this module free of an orchestrator import cycle.
    from backend.config import load_settings
    from backend.ingest import ErrorManifest, iter_blob_dir
    from backend.orchestrator import PAGE_RECORDS_JSONL, load_records

    settings = settings or load_settings()
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Source input directory not found: {input_dir}")

    records = load_records(output_dir / PAGE_RECORDS_JSONL)
    # Re-ingest with an error manifest so corrupt files are skipped exactly as the
    # original run skipped them (keeping the page stream aligned with the records).
    locators = list(iter_blob_dir(input_dir, errors=ErrorManifest()))
    _assert_aligned(records, locators)

    instances = instances_from_records(records)
    pkg_dir = Path(package_dir) if package_dir is not None else output_dir / "package"
    return build_package(
        records,
        instances,
        locators,
        pkg_dir,
        config=settings.delivery,
        run_timestamp=run_timestamp,
    )


def _assert_aligned(
    records: Sequence[PageRecord], locators: Sequence[PageHandle]
) -> None:
    """Verify the re-ingested page stream matches the run's records, or raise.

    Packaging opens source PDFs by re-ingesting; if the source folder no longer
    matches the run that produced the records (different files, order, or count),
    the split would file the wrong pages. Fail loudly instead.
    """
    if len(records) != len(locators):
        raise ValueError(
            f"source pages ({len(locators)}) do not match the run's records "
            f"({len(records)}); re-ingested input does not match this run "
            f"(wrong --input folder, or the sources changed)."
        )
    for index, (record, locator) in enumerate(zip(records, locators)):
        if (record.source_file_id, record.source_page_number) != (
            locator.source_file_id,
            locator.source_page_number,
        ):
            raise ValueError(
                f"source page at position {index} "
                f"({locator.source_file_name} p{locator.source_page_number}) does not "
                f"match the run's record ({record.source_file_name} "
                f"p{record.source_page_number}); re-ingested input does not match "
                f"this run."
            )
