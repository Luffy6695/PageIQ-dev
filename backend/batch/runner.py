"""CLI entry point for parallel batch processing (K-1), checkpoint/resume (O-2),
and quarantine + bulk retry (O-5).

Run as ``python -m backend.batch.runner`` (or the ``docsort-batch`` console
script). Follows the argparse-with-subparsers convention of :mod:`backend.cli`.

    python -m backend.batch.runner start      --input <dir> --run-id <uuid>
    python -m backend.batch.runner resume     --run-id <uuid> [--actor <username>]
    python -m backend.batch.runner status     --run-id <uuid>
    python -m backend.batch.runner interrupt  --run-id <uuid>
    python -m backend.batch.runner quarantine --run-id <uuid> [--json]
    python -m backend.batch.runner retry      --run-id <uuid> (--all | --page-id ID ...)

``resume`` is O-2's one-command resume: it is the ONLY resume entry point in the
product (the pilot K-1 resume behavior is superseded by, and absorbed into, this
one path). It refuses an invalid target rather than silently doing nothing, and
records who resumed what from which checkpoint in the run's audit log.

``quarantine`` and ``retry`` are O-5's operator surface, and they extend the
existing batch tooling rather than standing beside it: ``status`` already reports a
run's page counts, so it now reports the quarantined count broken down by failure
reason, ``quarantine`` lists those pages in full, and ``retry`` puts all or a
selected subset of them back through the pipeline in ONE action — no per-page
intervention and no full batch re-run.

The batch state (checkpoint + run history) lives in the database selected by
``DATABASE_URL`` (SQLite file by default; ``--state-db`` overrides for a
self-contained run). Parallelism, checkpoint interval, stale timeout, and the run
output directory are read from the ``BATCH_*`` environment variables
(see :mod:`backend.batch.config`).
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import uuid
from datetime import datetime
from pathlib import Path

from backend.auth.actor import ACTOR_ENV, SYSTEM_ACTOR, ActorError, resolve_operator_actor
from backend.batch.config import BatchConfigError, load_batch_config
from backend.batch.coordinator import BatchCoordinator
from backend.batch.store import CheckpointStore, CheckpointStoreError
from backend.errors import ConfigError
from backend.observability.redact import redact


def _configure_logging(level: str, *, stream=None) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(message)s",
        stream=stream or sys.stdout,
    )


def _configure_cli_logging(args: argparse.Namespace) -> None:
    """Configure logging for a command that may emit machine-readable output.

    With ``--json``, logs go to **stderr** so stdout stays a single parseable
    document. A progress line landing in the middle of a JSON payload is the
    difference between ``wave status --json | jq`` working and silently failing.
    """
    _configure_logging(
        args.log_level, stream=sys.stderr if getattr(args, "json", False) else sys.stdout
    )


def _make_store(args: argparse.Namespace) -> CheckpointStore:
    """Build the checkpoint store: ``--state-db`` path if given, else DATABASE_URL."""
    return CheckpointStore(getattr(args, "state_db", None))


def _cmd_start(args: argparse.Namespace) -> int:
    _configure_logging(args.log_level)
    run_id = args.run_id or uuid.uuid4().hex
    try:
        config = load_batch_config()
    except BatchConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    store = _make_store(args)
    try:
        coordinator = BatchCoordinator(store, config=config)
        summary = coordinator.start(
            run_id,
            Path(args.input),
            batch_id=args.batch_id,
            run_timestamp=args.run_timestamp,
        )
    except (ConfigError, CheckpointStoreError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    finally:
        store.close()

    print(summary.summary())
    for name, path in summary.outputs.items():
        print(f"  {name:>14}: {path}")
    return 0


def _cmd_resume(args: argparse.Namespace) -> int:
    """O-2: resume an interrupted run from its last checkpoint — one command.

    The whole operator-facing surface of O-2: one invocation, one required argument
    (the run id), no manual state editing, no pre-step. Exits 1 with an explanatory
    error on an invalid target (unknown / already running / already completed) and
    exits 2 on a bad configuration, matching ``start``.
    """
    _configure_logging(args.log_level)
    try:
        config = load_batch_config()
    except BatchConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    try:
        # Validated before any state is touched: an unresolvable actor must not
        # half-resume a run (M/T6 — a supplied identity is always checked).
        actor = resolve_operator_actor(args.actor)
    except ActorError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    store = _make_store(args)
    try:
        coordinator = BatchCoordinator(store, config=config)
        summary = coordinator.resume(
            args.run_id, actor=actor, run_timestamp=args.run_timestamp
        )
    except (ConfigError, CheckpointStoreError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    finally:
        store.close()

    print(f"resumed run {args.run_id} as {actor}")
    print(summary.summary())
    for name, path in summary.outputs.items():
        print(f"  {name:>14}: {path}")
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    _configure_logging(args.log_level)
    store = _make_store(args)
    try:
        coordinator = BatchCoordinator(store)
        progress = coordinator.status(args.run_id)
    except CheckpointStoreError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    finally:
        store.close()

    # AC5: total, done, pending, quarantined, worker_count, elapsed (+ processing, pph).
    elapsed = (
        f"{progress.elapsed_seconds:.1f}s" if progress.elapsed_seconds is not None else "n/a"
    )
    pph = f"{progress.pages_per_hour:.0f}" if progress.pages_per_hour is not None else "n/a"
    print(f"run {progress.run_id} [{progress.status}]")
    print(f"  total pages : {progress.total}")
    print(f"  done        : {progress.done}")
    print(f"  pending     : {progress.pending}")
    print(f"  processing  : {progress.processing}")
    print(f"  quarantined : {progress.quarantined}")
    # O-5 Task 2: the breakdown is what makes the count actionable — 400 pages held
    # by one ocr_timeout is a different problem from 400 distinct corrupt blobs.
    for reason, count in progress.quarantine_reasons.items():
        print(f"    {reason:<22}: {count}")
    print(f"  worker_count: {progress.worker_count}")
    print(f"  elapsed     : {elapsed}")
    print(f"  pages/hour  : {pph}")
    if progress.quarantined:
        print(
            f"  retry with: docsort-batch retry --run-id {progress.run_id} --all"
        )
    return 0


def _cmd_quarantine(args: argparse.Namespace) -> int:
    """O-5 Task 2: list a run's quarantined pages with their failure reasons.

    ``--json`` emits the same data as one JSON document for tooling; the default is
    a human-readable table. The free-text failure detail is passed through the S-1
    redactor before printing: an exception raised mid-extract can quote the page it
    choked on, and this command's output is console/log output like any other.
    """
    _configure_logging(args.log_level)
    store = _make_store(args)
    try:
        coordinator = BatchCoordinator(store)
        pages = coordinator.quarantined(args.run_id)
        counts = store.quarantine_reason_counts(args.run_id)
    except CheckpointStoreError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    finally:
        store.close()

    if args.json:
        print(
            json.dumps(
                {
                    "run_id": args.run_id,
                    "quarantined": len(pages),
                    "reasons": counts,
                    "pages": [
                        {
                            "page_id": p.page_id,
                            "source_file_name": p.source_file_name,
                            "source_page_number": p.source_page_number,
                            "reason": p.reason,
                            "stage": p.stage,
                            "attempts": p.attempts,
                            "quarantined_at": p.quarantined_at,
                            "detail": redact(p.detail or ""),
                        }
                        for p in pages
                    ],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    print(f"run {args.run_id}: {len(pages)} quarantined page(s)")
    if not pages:
        return 0
    for reason, count in counts.items():
        print(f"  {reason:<22}: {count}")
    print()
    for p in pages:
        print(
            f"  {p.page_id}  {p.source_file_name} p{p.source_page_number}  "
            f"{p.reason} @{p.stage}  attempts={p.attempts}"
        )
        if p.detail:
            print(f"      {redact(p.detail)}")
    print()
    print(f"  retry all      : docsort-batch retry --run-id {args.run_id} --all")
    print(
        f"  retry selected : docsort-batch retry --run-id {args.run_id} "
        f"--page-id {pages[0].page_id}"
    )
    return 0


def _cmd_retry(args: argparse.Namespace) -> int:
    """O-5 Task 3: retry all quarantined pages of a run, or a selected subset.

    ``--all`` and ``--page-id`` are mutually exclusive and one is required: "retry
    everything" must be asked for explicitly, because a bare ``retry --run-id X`` on
    a 400-page quarantine is not obviously either intent. Exits 1 with an
    explanatory error when the run is unknown, is running, has nothing quarantined,
    or when any selected page is not quarantined here — in which case nothing is
    retried at all.
    """
    _configure_logging(args.log_level)
    try:
        config = load_batch_config()
    except BatchConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    try:
        # Validated before any state is touched, exactly as for resume: an
        # unresolvable identity must not half-retry a run.
        actor = resolve_operator_actor(args.actor)
    except ActorError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    store = _make_store(args)
    try:
        coordinator = BatchCoordinator(store, config=config)
        summary = coordinator.retry_quarantined(
            args.run_id,
            page_ids=args.page_id or None,
            actor=actor,
            run_timestamp=args.run_timestamp,
        )
    except (ConfigError, CheckpointStoreError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    finally:
        store.close()

    scope = "all quarantined pages" if not args.page_id else f"{len(args.page_id)} selected page(s)"
    print(f"retried {scope} of run {args.run_id} as {actor}")
    print(summary.summary())
    if summary.quarantined:
        print(f"  still quarantined: {summary.quarantined}")
        for reason, count in summary.quarantine_reasons.items():
            print(f"    {reason:<22}: {count}")
    for name, path in summary.outputs.items():
        print(f"  {name:>14}: {path}")
    return 0


def _cmd_interrupt(args: argparse.Namespace) -> int:
    _configure_logging(args.log_level)
    store = _make_store(args)
    try:
        coordinator = BatchCoordinator(store)
        coordinator.mark_interrupted(args.run_id)
    except CheckpointStoreError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    finally:
        store.close()
    print(f"run {args.run_id} marked interrupted (resume to continue)")
    return 0


# --------------------------------------------------------------------------- #
# O-4 — wave management
# --------------------------------------------------------------------------- #
def _make_wave_store(args: argparse.Namespace):
    from backend.batch.waves import WaveStore

    return WaveStore(getattr(args, "state_db", None))


def _emit(payload: dict, as_json: bool, lines: list[str]) -> None:
    """Print either the machine shape or the human shape — never both.

    Both come from the SAME dict (``WaveState.to_dict``), which is why the CLI and
    the read API cannot drift apart.
    """
    if as_json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        for line in lines:
            print(line)


def _wave_lines(state) -> list[str]:
    acc, thr = state.to_dict()["accounting"], state.to_dict()["throughput"]
    pph = f"{thr['pages_per_hour']:.0f}" if thr["pages_per_hour"] else "n/a"
    eta = (
        f"{thr['projected_completion_seconds']:.0f}s"
        if thr["projected_completion_seconds"]
        else "n/a"
    )
    return [
        f"wave {state.wave_id} [{state.status}]  {state.name!r}",
        f"  pages total      : {acc['pages_total']}",
        f"  pages done       : {acc['pages_done']}",
        f"  pages in review  : {acc['pages_in_review']}",
        f"  pages quarantined: {acc['pages_quarantined']}",
        f"  pages packaged   : {acc['pages_packaged']}",
        f"  pages remaining  : {acc['pages_remaining']}",
        f"  accounting closes: {acc['closes']}",
        f"  pages/hour       : {pph}",
        f"  projected finish : {eta}",
    ]


def _cmd_wave_create(args: argparse.Namespace) -> int:
    _configure_cli_logging(args)
    from backend.batch.wave_service import create_wave
    from backend.batch.waves import WaveError

    store = _make_wave_store(args)
    try:
        actor = resolve_operator_actor(args.actor) if args.actor else SYSTEM_ACTOR
        state = create_wave(store, args.name, Path(args.input), actor=actor)
    except (WaveError, ActorError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    finally:
        store.close()
    _emit(state.to_dict(), args.json, _wave_lines(state))
    return 0


def _cmd_wave_list(args: argparse.Namespace) -> int:
    _configure_cli_logging(args)
    store = _make_wave_store(args)
    try:
        waves = store.list_waves(status=args.status, limit=args.limit)
    finally:
        store.close()
    if args.json:
        print(json.dumps([w.to_dict() for w in waves], indent=2, sort_keys=True))
        return 0
    if not waves:
        print("no waves")
        return 0
    print(f"{'wave_id':<34}{'status':<12}{'pages':>8}{'done':>8}{'remain':>8}  name")
    for w in waves:
        print(
            f"{w.wave_id:<34}{w.status:<12}{w.pages_total:>8}{w.pages_done:>8}"
            f"{w.pages_remaining:>8}  {w.name}"
        )
    return 0


def _cmd_wave_status(args: argparse.Namespace) -> int:
    _configure_cli_logging(args)
    from backend.batch.waves import WaveError

    store = _make_wave_store(args)
    try:
        # Refresh first so status reflects any run that finished since last time,
        # then read. The refresh is the only aggregate; the read is a PK hit.
        try:
            store.refresh_accounting(args.wave_id)
        except WaveError:
            pass  # surfaced by require() below with the better message
        state = store.require(args.wave_id)
    except WaveError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    finally:
        store.close()
    _emit(state.to_dict(), args.json, _wave_lines(state))
    return 0


def _cmd_wave_start(args: argparse.Namespace) -> int:
    _configure_cli_logging(args)
    from backend.batch.wave_service import start_wave
    from backend.batch.waves import WaveError

    try:
        config = load_batch_config()
    except BatchConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    wave_store = _make_wave_store(args)
    checkpoint_store = _make_store(args)
    try:
        actor = resolve_operator_actor(args.actor) if args.actor else SYSTEM_ACTOR
        summary = start_wave(
            wave_store,
            checkpoint_store,
            args.wave_id,
            config=config,
            run_id=args.run_id,
            actor=actor,
            run_timestamp=args.run_timestamp,
        )
        state = wave_store.require(args.wave_id)
    except (WaveError, ActorError, ConfigError, CheckpointStoreError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    finally:
        checkpoint_store.close()
        wave_store.close()
    if summary is not None:
        print(summary.summary())
    _emit(state.to_dict(), args.json, _wave_lines(state))
    return 0


def _cmd_wave_transition(args: argparse.Namespace) -> int:
    """Backs ``wave review`` and ``wave package`` — one code path, two verbs."""
    _configure_cli_logging(args)
    from backend.batch.wave_service import transition_wave
    from backend.batch.waves import WaveError, WaveStatus

    store = _make_wave_store(args)
    try:
        actor = resolve_operator_actor(args.actor) if args.actor else SYSTEM_ACTOR
        store.refresh_accounting(args.wave_id)
        state = transition_wave(store, args.wave_id, WaveStatus(args.target), actor=actor)
    except (WaveError, ActorError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    finally:
        store.close()
    _emit(state.to_dict(), args.json, _wave_lines(state))
    return 0


def _cmd_wave_archive(args: argparse.Namespace) -> int:
    _configure_cli_logging(args)
    from backend.batch.wave_service import RETAINED_ARTIFACTS, archive_wave
    from backend.batch.waves import WaveError

    store = _make_wave_store(args)
    try:
        actor = resolve_operator_actor(args.actor) if args.actor else SYSTEM_ACTOR
        state, removed, reclaimed = archive_wave(
            store,
            args.wave_id,
            run_dir=args.run_dir,
            actor=actor,
            dry_run=args.dry_run,
        )
    except (WaveError, ActorError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    finally:
        store.close()
    verb = "would reclaim" if args.dry_run else "reclaimed"
    print(f"{verb} {len(removed)} file(s), {reclaimed} byte(s)")
    print(f"retained (never deleted): {', '.join(RETAINED_ARTIFACTS)}")
    _emit(state.to_dict(), args.json, _wave_lines(state))
    return 0


def _add_wave_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--json", action="store_true", help="Machine-readable output.")
    parser.add_argument(
        "--actor",
        default=None,
        help="Operator identity for the audit entry; must be a valid, active local "
        "account. Falls back to the DOCSORT_ACTOR env var, then the system actor.",
    )
    _add_common(parser)


def _build_wave_parser(sub) -> None:
    """``docsort-batch wave …`` — define, queue, and track waves of blobs (O-4)."""
    p_wave = sub.add_parser(
        "wave",
        help="Manage waves of blobs for archive-scale migrations (O-4): define, "
        "queue, track, package, and archive.",
    )
    wsub = p_wave.add_subparsers(dest="wave_command", required=True)

    p_create = wsub.add_parser("create", help="Define a wave over a folder of PDFs.")
    p_create.add_argument("--name", required=True, help="Human-readable wave name.")
    p_create.add_argument("--input", required=True, help="Directory of PDF blobs.")
    _add_wave_common(p_create)
    p_create.set_defaults(func=_cmd_wave_create)

    p_list = wsub.add_parser("list", help="List waves, newest first.")
    p_list.add_argument("--status", default=None, help="Filter by wave status.")
    p_list.add_argument("--limit", type=int, default=100, help="Max waves to list.")
    _add_wave_common(p_list)
    p_list.set_defaults(func=_cmd_wave_list)

    p_status = wsub.add_parser(
        "status", help="Page accounting + throughput for one wave."
    )
    p_status.add_argument("--wave-id", required=True)
    _add_wave_common(p_status)
    p_status.set_defaults(func=_cmd_wave_status)

    p_wstart = wsub.add_parser("start", help="Process a wave's blobs through the pool.")
    p_wstart.add_argument("--wave-id", required=True)
    p_wstart.add_argument(
        "--run-id", default=None, help="Run identifier (default: a fresh uuid)."
    )
    _add_run_timestamp(p_wstart)
    _add_wave_common(p_wstart)
    p_wstart.set_defaults(func=_cmd_wave_start)

    p_review = wsub.add_parser("review", help="Move a wave into the review stage.")
    p_review.add_argument("--wave-id", required=True)
    _add_wave_common(p_review)
    p_review.set_defaults(func=_cmd_wave_transition, target="review")

    p_package = wsub.add_parser("package", help="Mark a wave packaged.")
    p_package.add_argument("--wave-id", required=True)
    _add_wave_common(p_package)
    p_package.set_defaults(func=_cmd_wave_transition, target="packaged")

    p_archive = wsub.add_parser(
        "archive",
        help="Reclaim a packaged wave's bulk artifacts. The manifest, "
        "reconciliation report, and audit trail are NEVER deleted.",
    )
    p_archive.add_argument("--wave-id", required=True)
    p_archive.add_argument(
        "--run-dir",
        default=None,
        help="Directory holding the wave's artifacts (default: <BATCH_RUN_DIR>/<wave_id>).",
    )
    p_archive.add_argument(
        "--dry-run",
        action="store_true",
        help="Report what WOULD be reclaimed without deleting anything.",
    )
    _add_wave_common(p_archive)
    p_archive.set_defaults(func=_cmd_wave_archive)


def _iso_timestamp(value: str) -> datetime:
    """argparse type for --run-timestamp: parse an ISO-8601 string (F-3).

    Mirrors ``docsort run --run-timestamp`` (:mod:`backend.cli`): pinning the batch's
    ``classified_at`` is what makes a killed-and-resumed run byte-comparable against
    an uninterrupted one (O-2 TC-O2-08).
    """
    try:
        return datetime.fromisoformat(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"invalid --run-timestamp {value!r}: expected ISO-8601, "
            "e.g. 2026-07-03T12:00:00+00:00"
        ) from exc


def _add_run_timestamp(parser: argparse.ArgumentParser) -> None:
    """Add ``--run-timestamp`` — only to the commands that actually process pages."""
    parser.add_argument(
        "--run-timestamp",
        type=_iso_timestamp,
        default=None,
        metavar="ISO8601",
        help="Freeze classified_at for pages processed in this invocation to this "
        "ISO-8601 timestamp (F-3). Pin it on both start and resume to make an "
        "interrupted+resumed run byte-identical to an uninterrupted one.",
    )


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--state-db",
        default=None,
        help="Checkpoint/run-history DB path or URL (default: DATABASE_URL, "
        "or the SQLite dev default var/pageiq.db).",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Progress verbosity written to stdout (default: INFO).",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="docsort-batch",
        description="Parallel worker processing for scalable batch throughput (K-1).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_start = sub.add_parser("start", help="Start a new batch run over a folder of PDFs.")
    p_start.add_argument("--input", required=True, help="Directory of PDF blobs.")
    p_start.add_argument(
        "--run-id",
        default=None,
        help="Run identifier (default: a fresh uuid). Reuse to resume the SAME run.",
    )
    p_start.add_argument(
        "--batch-id",
        default=None,
        help="Logical batch id stored with the run (default: the input dir).",
    )
    _add_run_timestamp(p_start)
    _add_common(p_start)
    p_start.set_defaults(func=_cmd_start)

    p_resume = sub.add_parser(
        "resume",
        help="Resume an interrupted run from its last checkpoint (O-2). Already-"
        "processed pages are never redone; the resume is recorded in the audit log.",
    )
    p_resume.add_argument("--run-id", required=True, help="Run identifier to resume.")
    p_resume.add_argument(
        "--actor",
        default=None,
        help="Who is resuming this run; must be a valid, active local account. Falls "
        f"back to the {ACTOR_ENV} env var, then to the system actor "
        f"({SYSTEM_ACTOR}) for an automated restart with no human behind it. "
        "Recorded in the run's audit log either way (O-2).",
    )
    _add_run_timestamp(p_resume)
    _add_common(p_resume)
    p_resume.set_defaults(func=_cmd_resume)

    p_status = sub.add_parser("status", help="Show a run's progress + throughput.")
    p_status.add_argument("--run-id", required=True, help="Run identifier to inspect.")
    _add_common(p_status)
    p_status.set_defaults(func=_cmd_status)

    p_interrupt = sub.add_parser(
        "interrupt", help="Mark a run interrupted to unlock resume."
    )
    p_interrupt.add_argument("--run-id", required=True, help="Run identifier.")
    _add_common(p_interrupt)
    p_interrupt.set_defaults(func=_cmd_interrupt)

    p_quarantine = sub.add_parser(
        "quarantine",
        help="List a run's quarantined pages with their failure reasons (O-5).",
    )
    p_quarantine.add_argument("--run-id", required=True, help="Run identifier.")
    p_quarantine.add_argument(
        "--json",
        action="store_true",
        help="Emit the quarantine list as JSON instead of a table.",
    )
    _add_common(p_quarantine)
    p_quarantine.set_defaults(func=_cmd_quarantine)

    p_retry = sub.add_parser(
        "retry",
        help="Retry quarantined pages — all of them, or a selected subset (O-5). "
        "Retried pages re-enter the normal pipeline; a page that fails again stays "
        "quarantined with its attempt count incremented.",
    )
    p_retry.add_argument("--run-id", required=True, help="Run identifier.")
    # Mutually exclusive AND required: "retry everything" is an explicit request,
    # never the fallback for a command that named no pages.
    selection = p_retry.add_mutually_exclusive_group(required=True)
    selection.add_argument(
        "--all",
        action="store_true",
        help="Retry every quarantined page of the run.",
    )
    selection.add_argument(
        "--page-id",
        action="append",
        default=[],
        metavar="PAGE_ID",
        help="Retry only this page; repeat the flag to select several. Any id that "
        "is not currently quarantined in this run aborts the whole retry.",
    )
    p_retry.add_argument(
        "--actor",
        default=None,
        help="Who is retrying these pages; must be a valid, active local account. "
        f"Falls back to the {ACTOR_ENV} env var, then to the system actor "
        f"({SYSTEM_ACTOR}). Recorded per page in the run's audit log (O-5).",
    )
    _add_run_timestamp(p_retry)
    _add_common(p_retry)
    p_retry.set_defaults(func=_cmd_retry)

    # O-4: the `wave` command group, registered last so run-level commands keep
    # their position in `--help`. Its subcommands live in _build_wave_parser rather
    # than inline here, so the wave lifecycle reads as one block.
    _build_wave_parser(sub)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
