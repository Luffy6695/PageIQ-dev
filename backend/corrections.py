"""C7 / E-2 — Corrections store (persist & reuse reviewer corrections).

Every reviewer correction applied by the E-1 :class:`~backend.review.ReviewImporter`
is captured here so it can feed back into the classifier over time (02 §2.3,
04 §4.5, 05 C7). Two responsibilities:

* **Persist** — a durable, queryable SQLite store (``corrections.db``) keyed by
  ``page_id`` with **last-write-wins** upsert semantics: re-reviewing a page
  overwrites its previous correction rather than accumulating duplicates.
* **Export** — write the accumulated corrections as a labelled CSV dataset
  (``page_id``, ``text_snippet``, ``true_type``) that feeds keyword-rule tuning
  or ML training (E-2 Task 2).

Local-only by design: a file-based SQLite database, no SaaS or cloud dependency
(00 §constraint 1). Mirrors the storage conventions of :class:`backend.audit.AuditWriter`
(own lock, reused connection, ``check_same_thread=False``) so the two E-epic
SQLite sinks behave the same way.

.. note::
   Alongside ``original_type``/``corrected_type`` (the E-2 spec table) the store
   keeps an optional ``text_snippet`` — a short excerpt of the page's extracted
   text. Page text is not on :class:`~backend.models.PageRecord`, so the snippet is
   supplied by the caller that *does* have it: the pipeline writes a per-page text
   sidecar at run time (``page_text.jsonl``) and :func:`backend.orchestrator.apply_corrections`
   looks the snippet up by ``page_id`` when persisting each correction. When no
   snippet is available (older run, direct API use) the column is emitted empty —
   ``true_type`` alone is still a valid label. Consumers of ``corrections.csv`` see
   the same three columns either way.
"""
from __future__ import annotations

import csv
import sqlite3
import threading
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path

_SCHEMA = """
CREATE TABLE IF NOT EXISTS corrections (
    page_id        TEXT PRIMARY KEY,
    original_type  TEXT,
    corrected_type TEXT NOT NULL,
    reviewer_id    TEXT NOT NULL,
    timestamp      TEXT NOT NULL,
    text_snippet   TEXT NOT NULL DEFAULT ''
);
"""

# Applied to a store opened on a pre-existing DB from before text_snippet existed,
# so an older corrections.db keeps working (E-2). SQLite ALTER TABLE ADD COLUMN is
# a no-op-safe migration: guarded by a column check so re-running is harmless.
_MIGRATIONS: tuple[tuple[str, str], ...] = (
    ("text_snippet", "ALTER TABLE corrections ADD COLUMN text_snippet TEXT NOT NULL DEFAULT ''"),
)

# Longest page-text excerpt stored per correction. Enough context to eyeball a
# label or seed a keyword rule without bloating corrections.db with full pages.
SNIPPET_MAX_CHARS = 500

# E-2 Task 2 — labelled dataset schema for classifier feedback. Kept as a module
# constant so the exporter and its tests share one source of truth (mirrors
# review.CORRECTIONS_COLUMNS / audit._ENTRY_FIELDS).
EXPORT_COLUMNS = ("page_id", "text_snippet", "true_type")


@dataclass(frozen=True)
class CorrectionRecord:
    """A row read back from the corrections store (E-2 schema)."""

    page_id: str
    original_type: str | None
    corrected_type: str
    reviewer_id: str
    timestamp: str  # ISO-8601
    text_snippet: str = ""  # page-text excerpt for classifier feedback (may be empty)


def _iso(value: datetime | date | str) -> str:
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    return str(value)


def _clean_snippet(text: str | None) -> str:
    """Whitespace-collapse and truncate a page-text excerpt for storage (E-2)."""
    if not text:
        return ""
    return " ".join(text.split())[:SNIPPET_MAX_CHARS]


class CorrectionsStore:
    """Durable, queryable SQLite store of reviewer corrections (E-2).

    Thread-safe: a lock serializes writes so an upsert is atomic. The connection
    is opened once and reused. Keyed by ``page_id`` (PRIMARY KEY) so :meth:`persist`
    is idempotent per page — the last correction for a page wins.
    """

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()
        if str(self.path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        # check_same_thread=False + our own lock: safe for the shared-instance use
        # case, matching AuditWriter (E-3).
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)
        self._migrate()
        self._conn.commit()

    def _migrate(self) -> None:
        """Add columns missing from a DB created by an earlier schema version."""
        existing = {
            row["name"]
            for row in self._conn.execute("PRAGMA table_info(corrections)")
        }
        for column, ddl in _MIGRATIONS:
            if column not in existing:
                self._conn.execute(ddl)

    # ---------------------------------------------------------------- persist
    def persist(
        self,
        page_id: str,
        corrected_type: str,
        reviewer_id: str,
        *,
        original_type: str | None = None,
        timestamp: datetime | date | str | None = None,
        text_snippet: str | None = None,
    ) -> CorrectionRecord:
        """Store (or overwrite) the correction for ``page_id`` — last write wins.

        A second call for the same ``page_id`` replaces the earlier row, so the
        store never holds two corrections for one page (E-2 Task 1 / AC3).
        ``text_snippet`` is an optional page-text excerpt for classifier feedback;
        it is whitespace-collapsed and truncated to :data:`SNIPPET_MAX_CHARS`, and
        defaults to empty when the caller has no page text. Returns the stored
        :class:`CorrectionRecord`.
        """
        ts = _iso(timestamp or datetime.now(timezone.utc))
        snippet = _clean_snippet(text_snippet)
        row = {
            "page_id": page_id,
            "original_type": original_type,
            "corrected_type": corrected_type,
            "reviewer_id": reviewer_id,
            "timestamp": ts,
            "text_snippet": snippet,
        }
        with self._lock:
            # INSERT OR REPLACE: the page_id PK makes this last-write-wins with a
            # single row per page (no manual UPDATE/INSERT branching).
            self._conn.execute(
                "INSERT OR REPLACE INTO corrections "
                "(page_id, original_type, corrected_type, reviewer_id, timestamp, text_snippet) "
                "VALUES (:page_id, :original_type, :corrected_type, :reviewer_id, "
                ":timestamp, :text_snippet)",
                row,
            )
            self._conn.commit()
        return CorrectionRecord(**row)

    # ------------------------------------------------------------------ delete
    def delete(self, page_id: str) -> bool:
        """Remove the stored correction for ``page_id`` (E-1 reset/undo).

        Returns ``True`` if a row was deleted, ``False`` if the page had no stored
        correction. Used when a reviewer undoes a decision: the reverted label must
        leave the E-2 dataset so it never teaches a correction the reviewer took
        back. Idempotent — deleting an absent page_id is a harmless no-op.
        """
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM corrections WHERE page_id = ?", (page_id,)
            )
            self._conn.commit()
            return cur.rowcount > 0

    # ------------------------------------------------------------------ query
    def get(self, page_id: str) -> CorrectionRecord | None:
        """The stored correction for ``page_id``, or ``None`` if there is none."""
        r = self._conn.execute(
            "SELECT * FROM corrections WHERE page_id = ?", (page_id,)
        ).fetchone()
        return _row_to_record(r) if r is not None else None

    def all_corrections(self) -> list[CorrectionRecord]:
        """Every correction, ordered by ``page_id`` (deterministic for export/tests)."""
        return [
            _row_to_record(r)
            for r in self._conn.execute("SELECT * FROM corrections ORDER BY page_id ASC")
        ]

    def count(self) -> int:
        """Number of stored corrections."""
        return self._conn.execute("SELECT COUNT(*) FROM corrections").fetchone()[0]

    # ----------------------------------------------------------------- export
    def export_csv(self, path: Path | str) -> int:
        """Write the labelled dataset to ``path`` as CSV; return the row count (E-2 Task 2).

        Columns are :data:`EXPORT_COLUMNS` (``page_id``, ``text_snippet``,
        ``true_type``). ``true_type`` is the reviewed (corrected) type;
        ``text_snippet`` is the page-text excerpt captured at review time (empty
        when none was available). The header is always written, so an empty store
        yields a headers-only file rather than an error (TC-E2-04).
        """
        records = self.all_corrections()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=EXPORT_COLUMNS)
            writer.writeheader()
            for rec in records:
                writer.writerow(
                    {
                        "page_id": rec.page_id,
                        "text_snippet": rec.text_snippet,
                        "true_type": rec.corrected_type,
                    }
                )
        return len(records)

    def close(self) -> None:
        self._conn.close()


def _row_to_record(row: sqlite3.Row) -> CorrectionRecord:
    keys = row.keys()
    return CorrectionRecord(
        page_id=row["page_id"],
        original_type=row["original_type"],
        corrected_type=row["corrected_type"],
        reviewer_id=row["reviewer_id"],
        timestamp=row["timestamp"],
        # Tolerate a row read before the migration ran (defensive; _migrate runs
        # at open, so in practice the column is always present).
        text_snippet=row["text_snippet"] if "text_snippet" in keys else "",
    )
