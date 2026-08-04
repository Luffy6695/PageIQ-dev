"""Batch-run artifacts that are not derived from the page records (S-4).

``docsort run`` and ``docsort-batch start`` used to produce different artifact sets:
both wrote ``page_records.jsonl`` (+ CSV, rollup, review queue) via the shared
:func:`backend.orchestrator.write_record_outputs`, but only the sequential path
wrote the two artifacts that are *not* record-derived —
``page_records.original.jsonl`` (E-1) and ``page_text.jsonl`` (E-2). A batch run's
output therefore was not a drop-in for the rest of the pipeline: a reviewer could
not undo a decision back to the as-classified state, and a correction over a batch
run carried no ``text_snippet`` for classifier feedback. ``backend.retention``
governs both filenames, so the retention sweep was also quietly a no-op for them.

This module supplies both, and does so in the way each artifact's semantics require:

* **The original snapshot is rebuilt from the store**, like every other batch output.
  It can be regenerated at any time, because ``batch_page_result.record_json`` holds
  the record exactly as classified — corrections write to ``corrections.db`` and
  refresh ``page_records.jsonl``, and never touch the result table. That makes the
  batch path's snapshot *stronger* than the sequential path's write-once file: it
  cannot drift from the originals even if the file is deleted or overwritten.

* **The page-text sidecar is written incrementally**, as each page is classified,
  because page text is deliberately not persisted anywhere. Keeping raw page text
  out of the database is the point: ``record_json`` already carries the D-2 PII
  fields, and adding full page text to a table that gets backed up off-box would
  widen that exposure considerably for a sidecar whose only consumer is correction
  snippets. The cost is that the sidecar is the one batch artifact not rebuildable
  from the store — a crash loses the text of pages committed since the last flush.
  For a resumed run that means those pages' corrections carry no snippet, which
  :func:`backend.orchestrator.load_page_texts` already tolerates by design.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path


class PageTextSidecar:
    """Thread-safe incremental writer for the E-2 ``page_text.jsonl`` sidecar.

    N worker threads call :meth:`write` concurrently, so appends are serialized by a
    lock and flushed per line: an aborted run keeps the text of every page it managed
    to record rather than losing the whole sidecar, which is what a write-everything-
    at-the-end approach would do.

    Opened in **append** mode, deliberately. A resumed run must not truncate the text
    its earlier attempt recorded for pages that are already ``done`` and will never be
    reprocessed. Duplicate ``page_id`` lines are therefore possible (a page
    reprocessed after an interruption writes a second line) and harmless:
    :func:`backend.orchestrator.load_page_texts` builds a dict, so the later line
    wins — which is the reprocessed text, the one that matches the committed result.
    """

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._handle = self.path.open("a", encoding="utf-8")

    def write(self, page_id: str, text: str) -> None:
        """Append one ``{"page_id", "text"}`` line, matching the sequential format."""
        line = json.dumps({"page_id": page_id, "text": text}, ensure_ascii=False)
        with self._lock:
            self._handle.write(line)
            self._handle.write("\n")
            # Flushed per page so the sidecar survives a kill -9 up to the last
            # committed page, not up to the last OS buffer flush.
            self._handle.flush()

    def close(self) -> None:
        with self._lock:
            if not self._handle.closed:
                self._handle.close()

    def __enter__(self) -> PageTextSidecar:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()
