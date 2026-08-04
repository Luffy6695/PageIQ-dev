"""Child-process audit appender for the S-3 cross-process concurrency test.

A module, not an inline closure, because the test needs REAL operating-system
processes: the whole point of S-3 is that appends are safe when a per-process
``threading.Lock`` cannot help, so a thread-based test would prove nothing about it.
``multiprocessing`` on Windows spawns rather than forks, which means the target has
to be importable by name — hence a file.

Usage (invoked by :mod:`tests.test_s3_audit_shared_engine`)::

    python -m tests.helpers.s3_append_process <db_url> <scope> <count> <tag>

Exits non-zero and prints the failure to stderr if any append raises, so the parent
sees a child's problem as a failed exit code rather than as a silently short chain.
"""
from __future__ import annotations

import sys
from datetime import datetime, timezone


def append_many(db_url: str, scope: str, count: int, tag: str) -> int:
    """Append ``count`` entries to ``scope`` in the database at ``db_url``.

    Each entry is distinguishable by ``tag`` so the parent can confirm that BOTH
    processes' writes survived — a test that only counted rows would pass even if one
    process had overwritten the other's.
    """
    # Imported inside the function: on a spawned child this runs after the module is
    # imported, and importing backend.audit pulls in the settings/engine machinery.
    from backend.audit import AuditWriter
    from backend.models import AuditAction, AuditEvent

    writer = AuditWriter(db_url, scope=scope)
    try:
        for i in range(count):
            writer.append(
                AuditEvent(
                    timestamp=datetime(2026, 7, 3, 12, 0, tzinfo=timezone.utc),
                    source_file_id=f"{tag}-blob",
                    source_page_number=i + 1,
                    action=AuditAction.CLASSIFIED,
                    from_value=None,
                    to_value=f"{tag}-type",
                    actor=f"worker-{tag}",
                    confidence=0.9,
                )
            )
    finally:
        writer.close()
    return count


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    db_url, scope, count, tag = argv[0], argv[1], int(argv[2]), argv[3]
    try:
        append_many(db_url, scope, count, tag)
    except Exception as exc:  # noqa: BLE001 - the parent asserts on the exit code
        print(f"child {tag} failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
