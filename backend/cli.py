"""Command-line entry point.

A single command runs a folder of PDFs end to end and writes all outputs
(05_COMPONENTS.md C10). Installed as the `docsort` console script (with `pageiq`
kept as a backward-compatible alias — see pyproject.toml).

Usage:
    docsort run    --input <dir> --output <dir>
    docsort split  --input <blob.pdf> --output <dir>
    docsort package --input <dir> --output <run-dir> [--package-dir <dir>]
    docsort extract --input <dir>
    docsort review --output <dir> --corrections <corrections.csv> --actor <username>
    docsort corrections --output <dir> [--to <csv>]
    docsort score  --predictions <jsonl> --ground-truth <csv> --output <dir>
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

from backend.audit import AuditWriter
from backend.config import load_settings
from backend.errors import ConfigError, CorrectionsError
from backend.observability import configure_logging
from backend.orchestrator import Pipeline, apply_corrections, export_corrections
from backend.retention import RetentionJob, default_roots


def _setup_logging(args: argparse.Namespace) -> None:
    """Install S-1 structured logging for a CLI command (progress to stdout, G-1).

    Format comes from ``observability.log_format`` in settings.yaml, but an
    interactive CLI run defaults to **text**: a human is reading the console, and
    a wall of JSON is worse than useless there. A deployment that pipes CLI output
    into the same aggregator as the service sets ``log_format: json`` and gets
    identical lines from both. ``--log-level`` still wins over configured level.

    Config is read defensively — a broken settings.yaml must still produce
    readable output, since that is exactly when an operator needs to see the
    error. Redaction is applied either way; it is never contingent on config.
    """
    log_format, patterns, max_chars = "text", (), 200
    try:
        obs = load_settings().observability
        # Only an explicit "json" switches the console away from human-readable.
        log_format = "json" if obs.log_format == "json" else "text"
        patterns, max_chars = obs.redact_patterns, obs.max_field_chars
    except Exception:  # noqa: BLE001 - never leave a CLI run silent on a bad config
        pass
    configure_logging(
        level=args.log_level.upper(),
        log_format=log_format,
        stream=sys.stdout,
        extra_patterns=patterns,
        max_chars=max_chars,
    )


def _iso_timestamp(value: str) -> datetime:
    """argparse type for --run-timestamp: parse an ISO-8601 string (F-3)."""
    try:
        return datetime.fromisoformat(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"invalid --run-timestamp {value!r}: expected ISO-8601, "
            "e.g. 2026-07-03T12:00:00+00:00"
        ) from exc


def _cmd_run(args: argparse.Namespace) -> int:
    """G-1: run C1..C8 over a folder and write all outputs. Exit 0 on success, 1 on error."""
    # Progress to stdout (plan G-1): stage logs stream as the batch advances.
    _setup_logging(args)
    try:
        result = Pipeline().run(
            Path(args.input), args.output, run_timestamp=args.run_timestamp
        )
    except (ConfigError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(result.summary())
    for name, path in result.outputs.items():
        print(f"  {name:>14}: {path}")
    if result.errors:
        print("  unreadable files (see ingest_errors.json):")
        for err in result.errors:
            print(f"    ! {err.path}: {err.error_type}")
    return 0


def _cmd_split(args: argparse.Namespace) -> int:
    """F-4: split one PDF blob into one output PDF per detected document.

    Runs C1..C4 (ingest -> extract -> classify -> segment) over the blob using the
    configured classifier (CLASSIFIER_IMPL), then writes each document instance to
    --output with its original pages unmodified. Exit 0 on success, 1 on error.
    """
    _setup_logging(args)
    from backend.ingest import CorruptPDFError
    from backend.split import split_blob

    try:
        result = split_blob(Path(args.input), Path(args.output))
    except (ConfigError, CorruptPDFError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(result.summary())
    for doc in result.documents:
        pages = ",".join(str(n) for n in doc.source_page_numbers)
        print(f"  {doc.path.name:>32}: {doc.document_type} (source pages {pages})")
    if result.skipped_pages:
        print("  skipped pages (unreadable in source):")
        for page_number, reason in sorted(result.skipped_pages.items()):
            print(f"    ! page {page_number}: {reason}")
    return 0


def _cmd_package(args: argparse.Namespace) -> int:
    """N-COMBINED T5: build the delivery package from an existing run's output dir.

    Reads the run's ``page_records.jsonl`` from ``--output`` and re-ingests the
    source PDFs at ``--input`` (ingest only — never re-classifying, §0.4) to recover
    the page locators, then splits each document into a byte-preserved PDF, files it
    by convention, and writes the folder tree/zip + manifest.csv/manifest.jsonl with
    a SHA-256 per output PDF. Idempotent (re-runnable). Exit 0 on success, 1 on error.
    """
    _setup_logging(args)
    from backend.delivery.package import build_package_from_run
    from backend.ingest import CorruptPDFError

    try:
        result = build_package_from_run(
            Path(args.input),
            Path(args.output),
            package_dir=Path(args.package_dir) if args.package_dir else None,
            run_timestamp=args.run_timestamp,
        )
    except (ConfigError, CorruptPDFError, FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(result.summary())
    print(f"  {'manifest.csv':>14}: {result.manifest_csv}")
    print(f"  {'manifest.jsonl':>14}: {result.manifest_jsonl}")
    if result.zip_path is not None:
        print(f"  {'package.zip':>14}: {result.zip_path}")
    return 0


def _cmd_extract(args: argparse.Namespace) -> int:
    """Epic A only: read a folder of PDFs (ingest + extract) and print a summary."""
    from backend.extract import extract_documents

    run = extract_documents(Path(args.input))
    native = sum(1 for p in run.pages if p.extracted.extraction_method == "native")
    ocr = sum(1 for p in run.pages if p.extracted.extraction_method == "ocr")
    flagged = sum(1 for p in run.pages if p.needs_ocr_review)
    print(
        f"Read {len(run.pages)} page(s): {native} native, {ocr} OCR, "
        f"{flagged} flagged for review; {len(run.errors)} unreadable file(s)."
    )
    for err in run.errors:
        print(f"  ! {err.path}: {err.error_type}: {err.message}")
    return 0


def _resolve_actor(args: argparse.Namespace) -> str:
    """Resolve + validate the CLI reviewer identity against a real local account (M/T6).

    The corrections.csv ``reviewer_id`` column is never trusted; the actor comes
    from ``--actor`` or the ``DOCSORT_ACTOR`` env var and must match an active
    account in the user store (``DOCSORT_USER_DB`` env → ``auth.user_db``).

    Delegates to :func:`backend.auth.actor.resolve_human_actor` — the one
    implementation of the M/T6 rule, shared with ``docsort-batch resume`` (O-2) —
    and re-raises as :class:`~backend.errors.CorrectionsError` so this command's
    error contract is unchanged.
    """
    from backend.auth.actor import ActorError, resolve_human_actor

    try:
        return resolve_human_actor(args.actor)
    except ActorError as exc:
        raise CorrectionsError(str(exc)) from exc


def _cmd_review(args: argparse.Namespace) -> int:
    """E-1: apply a reviewer corrections.csv to a previous run's outputs.

    Re-writes the page records, review queue, and rollup so they reflect the
    post-review state, and appends reviewed/corrected events to the run's
    hash-chained audit log. The reviewer identity is the validated ``--actor`` /
    ``DOCSORT_ACTOR`` local account (M/T6), not the CSV's reviewer_id column. Exit
    0 on success, 1 on any invalid row (atomic — nothing is applied when the file
    has errors) or an invalid actor.
    """
    try:
        actor = _resolve_actor(args)
        result = apply_corrections(Path(args.output), Path(args.corrections), actor=actor)
    except (ConfigError, CorrectionsError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(result.summary())
    print(f"  audit chain verified: {result.audit_chain_verified}")
    for name, path in result.outputs.items():
        print(f"  {name:>14}: {path}")
    return 0


def _cmd_corrections(args: argparse.Namespace) -> int:
    """E-2: export a run's corrections store to a labelled CSV dataset.

    Reads corrections.db from the run's output dir (populated by `pageiq review`)
    and writes corrections.csv (page_id, text_snippet, true_type) for classifier
    feedback. Exit 0 on success, 1 on error.
    """
    try:
        path, rows = export_corrections(Path(args.output), args.to)
    except (ConfigError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(f"Exported {rows} correction(s) -> {path}")
    return 0


def _cmd_score(args: argparse.Namespace) -> int:
    """G-3: score pipeline predictions against ground truth; write text + JSON reports.

    Standalone — joins a predictions JSONL (pipeline output) with a ground-truth
    CSV on page_id; does NOT run the pipeline. Exit 0 on success, 1 on bad input.
    """
    from backend.errors import ScoringError
    from backend.scoring import run_scoring

    try:
        report, paths = run_scoring(
            Path(args.predictions), Path(args.ground_truth), Path(args.output)
        )
    except (ScoringError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(report.to_text())
    for name, path in paths.items():
        print(f"  {name:>18}: {path}")
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    """R-1: run two engines over one labelled corpus and store the comparison.

    Produces the artifact the ML enablement gate reads. Exit 0 on success (whatever
    the verdict — a candidate losing to baseline is a valid, useful measurement,
    not a command failure), 1 on bad input, 2 on a configuration error.
    """
    from backend.bench import run_benchmark
    from backend.errors import ConfigError, ScoringError

    try:
        report, paths = run_benchmark(
            Path(args.input),
            Path(args.ground_truth),
            Path(args.output),
            baseline_impl=args.baseline,
            candidate_impl=args.candidate,
        )
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except (ScoringError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(report.to_text())
    for name, path in paths.items():
        print(f"  {name:>22}: {path}")
    if not report.candidate_beats_baseline:
        # Not an error exit — but say plainly that the gate will still refuse.
        print(
            f"\nnote: {args.candidate!r} did not beat {args.baseline!r}; the "
            "enablement gate will keep the engine disabled.",
            file=sys.stderr,
        )
    return 0


def _audit_target(args: argparse.Namespace):
    """Resolve ``--run-dir`` / ``--scope`` to an AuditWriter on the shared database."""
    from backend.audit import DEFAULT_SCOPE, AuditWriter, scope_for_output_dir

    if getattr(args, "run_dir", None) and getattr(args, "scope", None):
        raise ValueError("pass either --run-dir or --scope, not both")
    if getattr(args, "run_dir", None):
        scope = scope_for_output_dir(args.run_dir)
    else:
        scope = getattr(args, "scope", None) or DEFAULT_SCOPE
    return AuditWriter(scope=scope), scope


def _cmd_audit_import(args: argparse.Namespace) -> int:
    """S-3 AC5: import a pre-S-3 ``audit.db`` file into the shared database.

    A data migration an operator runs and can see the result of — deliberately NOT
    something the schema upgrade does silently, because this moves evidence. Row
    hashes are preserved exactly, the source chain is verified before anything is
    written, and the imported chain is verified again in its new home.

    Exit 0 on success, 1 on a usage/config error, 2 when a chain does not verify.
    """
    _setup_logging(args)
    from backend.audit import AuditImportError, ChainIntegrityError

    try:
        writer, scope = _audit_target(args)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    try:
        rows = writer.import_legacy_file(args.file)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except (ChainIntegrityError, AuditImportError) as exc:
        # Loudly, and with the offending entry named: an import that quietly
        # "mostly worked" would launder a broken trail into the new store.
        print(f"error: refusing to import — {exc}", file=sys.stderr)
        return 2
    finally:
        writer.close()

    print(f"imported {rows} audit entr{'y' if rows == 1 else 'ies'} into scope {scope}")
    print("chain verified after import: True")
    return 0


def _cmd_audit_export(args: argparse.Namespace) -> int:
    """Write a run's chain from the shared database to a portable ``audit.db``."""
    _setup_logging(args)
    from backend.audit import AUDIT_DB_FILENAME, ChainIntegrityError

    try:
        writer, scope = _audit_target(args)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    dest = Path(args.out) if args.out else Path(args.run_dir) / AUDIT_DB_FILENAME
    try:
        writer.export_to_file(dest)
        count = writer.count()
    except ChainIntegrityError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    finally:
        writer.close()
    print(f"exported {count} audit entr{'y' if count == 1 else 'ies'} -> {dest}")
    return 0


def _cmd_audit_verify(args: argparse.Namespace) -> int:
    """Recompute a hash chain end-to-end; exit 2 when it is broken.

    The check an S-2 restore drill runs after a restore: a database that came back
    but whose audit chain does not verify is a FAILED restore, and a non-zero exit
    is what makes that visible to a script rather than to a careful reader.
    """
    _setup_logging(args)
    from backend.audit import AuditWriter, ChainIntegrityError

    if args.file:
        writer = AuditWriter(args.file)
        label = str(args.file)
    else:
        try:
            writer, scope = _audit_target(args)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        label = f"scope {scope}"
    try:
        writer.verify_chain()
        count = writer.count()
    except ChainIntegrityError as exc:
        print(f"BROKEN: {label}: {exc}", file=sys.stderr)
        return 2
    finally:
        writer.close()
    print(f"OK: {label}: {count} entr{'y' if count == 1 else 'ies'}, chain intact")
    return 0


def _cmd_retention(args: argparse.Namespace) -> int:
    """S-5: delete run artifacts, thumbnails, and packages past their retention
    window, logging every deletion to the audit trail.

    Reads the ``retention:`` config (fail-closed: nothing is deleted unless a class
    is explicitly enabled). Manifests and the audit trail are never touched — a
    hard-coded guard, not a config value. ``--dry-run`` reports without deleting.
    Exit 0 on success, 1 on a config error.
    """
    _setup_logging(args)
    try:
        settings = load_settings()
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    roots = [Path(r) for r in args.root] if args.root else default_roots(settings)
    writer = AuditWriter(Path(settings.paths.audit_db))
    try:
        report = RetentionJob(
            settings.retention, roots, audit_writer=writer
        ).run(dry_run=args.dry_run)
    finally:
        writer.close()

    print(report.summary())
    prefix = "would delete" if report.dry_run else "deleted"
    for rec in report.deleted:
        print(f"  {prefix}: {rec.artifact_class:>13}  {rec.path}  ({rec.age_days}d old)")
    if report.skipped_classes:
        print(f"  retention disabled for: {', '.join(report.skipped_classes)}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="docsort", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run a folder of PDF blobs through the pipeline.")
    p_run.add_argument("--input", required=True, help="Directory of PDF blobs.")
    p_run.add_argument("--output", default=None, help="Output directory (default: config paths.output_dir, or OUTPUT_DIR env).")
    p_run.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Stage-progress verbosity written to stdout (default: INFO).",
    )
    p_run.add_argument(
        "--run-timestamp",
        type=_iso_timestamp,
        default=None,
        metavar="ISO8601",
        help="Freeze classified_at for the whole batch to this ISO-8601 timestamp "
        "(F-3: makes re-runs on identical input byte-identical). Defaults to now(UTC).",
    )
    p_run.set_defaults(func=_cmd_run)

    p_split = sub.add_parser(
        "split",
        help="Split one PDF blob into one output PDF per detected document (F-4).",
    )
    p_split.add_argument("--input", required=True, help="Source PDF blob to split.")
    p_split.add_argument(
        "--output", required=True, help="Directory to write the per-document PDFs into."
    )
    p_split.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Stage-progress verbosity written to stdout (default: INFO).",
    )
    p_split.set_defaults(func=_cmd_split)

    p_package = sub.add_parser(
        "package",
        help="Build the delivery package (PDFs + manifest) from an existing run (N-COMBINED T5).",
    )
    p_package.add_argument(
        "--input", required=True,
        help="Directory of the ORIGINAL source PDF blobs the run processed "
        "(re-ingested to locate pages; never re-classified).",
    )
    p_package.add_argument(
        "--output", required=True,
        help="The run's output directory (holds page_records.jsonl).",
    )
    p_package.add_argument(
        "--package-dir", default=None,
        help="Where to write the package (default: <output>/package).",
    )
    p_package.add_argument(
        "--run-timestamp", type=_iso_timestamp, default=None, metavar="ISO8601",
        help="Freeze the manifest's run_timestamp to this ISO-8601 value (defaults to "
        "the run's classified_at, so re-runs are byte-identical).",
    )
    p_package.add_argument(
        "--log-level", default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Progress verbosity written to stdout (default: INFO).",
    )
    p_package.set_defaults(func=_cmd_package)

    p_extract = sub.add_parser(
        "extract", help="Epic A only: ingest + extract a folder and print a summary."
    )
    p_extract.add_argument("--input", required=True, help="Directory of PDF blobs.")
    p_extract.set_defaults(func=_cmd_extract)

    p_review = sub.add_parser(
        "review", help="Apply a reviewer corrections.csv to a previous run's outputs (E-1)."
    )
    p_review.add_argument(
        "--output", required=True, help="Output directory of the run to correct."
    )
    p_review.add_argument(
        "--corrections", required=True,
        help="Corrections CSV (columns: page_id, action, corrected_type; the "
        "reviewer_id column, if present, is ignored — identity comes from --actor).",
    )
    p_review.add_argument(
        "--actor", default=None,
        help="Reviewer identity for these corrections; must be a valid, active local "
        "account. Falls back to the DOCSORT_ACTOR env var. Required (M/T6): the "
        "corrections.csv reviewer_id column is never trusted.",
    )
    p_review.set_defaults(func=_cmd_review)

    p_corrections = sub.add_parser(
        "corrections",
        help="Export a run's corrections store to a labelled CSV dataset (E-2).",
    )
    p_corrections.add_argument(
        "--output", required=True, help="Output directory of the run (holds corrections.db)."
    )
    p_corrections.add_argument(
        "--to", default=None,
        help="Destination CSV (default: <output>/corrections.csv).",
    )
    p_corrections.set_defaults(func=_cmd_corrections)

    p_score = sub.add_parser(
        "score",
        help="Score pipeline predictions against ground-truth labels (G-3).",
    )
    p_score.add_argument(
        "--predictions", required=True,
        help="Pipeline output JSONL (page_records.jsonl) to score.",
    )
    p_score.add_argument(
        "--ground-truth", required=True,
        help="Ground-truth CSV (columns: page_id, true_type, true_family).",
    )
    p_score.add_argument(
        "--output", required=True,
        help="Directory to write score_report.txt and score_report.json.",
    )
    p_score.set_defaults(func=_cmd_score)

    p_bench = sub.add_parser(
        "bench",
        help="R-1: benchmark two classification engines side by side on a labelled "
        "corpus and store the comparison artifact the ML enablement gate reads.",
    )
    p_bench.add_argument(
        "--input", required=True,
        help="Directory of PDF blobs — the held-out corpus both engines run over.",
    )
    p_bench.add_argument(
        "--ground-truth", required=True,
        help="Ground-truth CSV (columns: page_id, true_type, true_family).",
    )
    p_bench.add_argument(
        "--output", required=True,
        help="Directory to write benchmark_report.json and benchmark_report.txt.",
    )
    p_bench.add_argument(
        "--baseline", default="baseline",
        help="Incumbent engine to measure against (default: baseline).",
    )
    p_bench.add_argument(
        "--candidate", default="ml",
        help="Engine under evaluation (default: ml).",
    )
    p_bench.set_defaults(func=_cmd_bench)

    p_retention = sub.add_parser(
        "retention",
        help="Delete run artifacts, thumbnails, and packages past their retention "
        "window; manifests and the audit trail are never touched (S-5).",
    )
    ret_sub = p_retention.add_subparsers(dest="retention_command", required=True)
    p_retention_run = ret_sub.add_parser(
        "run", help="Enforce retention now (use --dry-run to preview)."
    )
    p_retention_run.add_argument(
        "--dry-run", action="store_true",
        help="Report what WOULD be deleted without deleting anything.",
    )
    p_retention_run.add_argument(
        "--root", action="append", default=None, metavar="DIR",
        help="Directory to scan (repeatable). Default: the configured output dir "
        "and uploads dir.",
    )
    p_retention_run.add_argument(
        "--log-level", default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Progress verbosity written to stdout (default: INFO).",
    )
    p_retention_run.set_defaults(func=_cmd_retention)

    # --- S-3: audit-log transfer + integrity -------------------------------- #
    p_audit = sub.add_parser(
        "audit",
        help="Audit-log maintenance: import a legacy audit.db onto the shared "
        "database, export a run's chain to a portable file, or verify a chain (S-3).",
    )
    audit_sub = p_audit.add_subparsers(dest="audit_command", required=True)

    def _audit_common(p: argparse.ArgumentParser) -> argparse.ArgumentParser:
        """Options every ``audit`` subcommand shares."""
        p.add_argument(
            "--log-level", default="INFO",
            choices=["DEBUG", "INFO", "WARNING", "ERROR"],
            help="Progress verbosity written to stdout (default: INFO).",
        )
        return p

    p_audit_import = audit_sub.add_parser(
        "import",
        help="Import a pre-S-3 audit.db file into the shared database (one-shot "
        "migration). Hashes are preserved; a broken or non-empty target fails loudly.",
    )
    p_audit_import.add_argument(
        "--file", required=True, metavar="AUDIT_DB",
        help="The legacy audit.db to import.",
    )
    p_audit_import.add_argument(
        "--run-dir", default=None, metavar="DIR",
        help="The run output directory this audit belongs to; its scope is derived "
        "from the path, so the imported chain lands where that run's writers look. "
        "Omit to import into the global default scope.",
    )
    p_audit_import.add_argument(
        "--scope", default=None,
        help="Explicit scope, for an import that belongs to no run directory. "
        "Mutually exclusive with --run-dir.",
    )
    _audit_common(p_audit_import)
    p_audit_import.set_defaults(func=_cmd_audit_import)

    p_audit_export = audit_sub.add_parser(
        "export",
        help="Write a run's chain from the shared database to a portable audit.db.",
    )
    p_audit_export.add_argument(
        "--run-dir", required=True, metavar="DIR",
        help="The run output directory (its scope is derived from the path). The "
        "file is written as <DIR>/audit.db unless --out is given.",
    )
    p_audit_export.add_argument(
        "--out", default=None, metavar="AUDIT_DB",
        help="Destination file (default: <run-dir>/audit.db).",
    )
    _audit_common(p_audit_export)
    p_audit_export.set_defaults(func=_cmd_audit_export)

    p_audit_verify = audit_sub.add_parser(
        "verify",
        help="Recompute a hash chain end-to-end. Exit 0 = intact, 2 = broken. "
        "This is the check an S-2 restore drill runs after restoring.",
    )
    p_audit_verify.add_argument(
        "--run-dir", default=None, metavar="DIR",
        help="Verify the chain of the run rooted at DIR (from the shared database).",
    )
    p_audit_verify.add_argument(
        "--file", default=None, metavar="AUDIT_DB",
        help="Verify a standalone audit.db file instead.",
    )
    p_audit_verify.add_argument(
        "--scope", default=None,
        help="Verify an explicit scope in the shared database (e.g. 'access').",
    )
    _audit_common(p_audit_verify)
    p_audit_verify.set_defaults(func=_cmd_audit_verify)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
