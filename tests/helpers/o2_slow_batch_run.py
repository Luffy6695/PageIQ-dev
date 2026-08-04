"""Child-process driver for the O-2 kill-and-resume integration test (TC-O2-01/02).

Started as a subprocess by ``tests/test_o2_checkpoint_resume.py``, then killed
mid-run so the parent can prove the checkpoint survived a real process death (not a
simulated one). Deliberately a separate module rather than inline source passed to
``python -c``: the test needs the child to use the *real* coordinator and store, and
a file on disk is what makes that legible when the test fails.

Usage::

    python -m tests.helpers.o2_slow_batch_run <input_dir> <state_db> <run_dir> \\
        <run_id> <seconds_per_page> <run_timestamp_iso>

Pages are classified by a deliberately slow stub processor so the parent has a
window in which to kill the child while some pages are done and others are not. The
stub is deterministic (no OCR, no model weights), so the resumed run's output can be
compared byte-for-byte against an uninterrupted one.
"""
from __future__ import annotations

import sys
import time
from datetime import datetime
from pathlib import Path

# The child is launched with the repo root on sys.path via `python -m`, so these
# absolute imports resolve the same way they do in the parent test process.
from backend.batch.config import BatchConfig
from backend.batch.coordinator import BatchCoordinator
from backend.batch.store import CheckpointStore
from backend.models import PageHandle, PageRecord, ReviewStatus, page_id_of


class SlowDeterministicProcessor:
    """Classify a page deterministically, slowly.

    Mirrors ``tests/test_batch_coordinator.py``'s CountingProcessor (fabricating a
    record instead of running the real classifier) but sleeps per page so the parent
    can kill the process mid-batch at a predictable point. Every field is derived
    from the page's own identity, so two runs over the same input produce identical
    records — the property TC-O2-08 compares on.
    """

    def __init__(self, seconds_per_page: float) -> None:
        self._delay = seconds_per_page

    def process(
        self,
        handle: PageHandle,
        *,
        classified_at: datetime | None = None,
        text_sink=None,
    ) -> PageRecord:
        time.sleep(self._delay)
        pid = page_id_of(handle.source_file_id, handle.source_page_number)
        if text_sink is not None:
            text_sink(pid, f"slow stub text for {pid}")
        return PageRecord(
            source_file_id=handle.source_file_id,
            source_file_name=handle.source_file_name,
            source_page_number=handle.source_page_number,
            document_instance_id=pid,
            page_of_document="1 of 1",
            document_family="Retirement",
            document_type="Service Retirement Application",
            classification_confidence=0.95,
            review_status=ReviewStatus.AUTO_APPROVED,
            classified_at=classified_at,
            classifier_version="o2-test-v1",
        )


def main(argv: list[str]) -> int:
    input_dir, state_db, run_dir, run_id, delay, run_ts = argv[1:7]
    store = CheckpointStore(state_db)
    try:
        coordinator = BatchCoordinator(
            store,
            # One worker: the kill point is then unambiguous (exactly one page can be
            # mid-flight), which is what makes the parent's assertions exact.
            config=BatchConfig(worker_count=1, run_dir=Path(run_dir)),
            processor=SlowDeterministicProcessor(float(delay)),
        )
        summary = coordinator.start(
            run_id, Path(input_dir), run_timestamp=datetime.fromisoformat(run_ts)
        )
    finally:
        store.close()
    print(summary.summary(), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
