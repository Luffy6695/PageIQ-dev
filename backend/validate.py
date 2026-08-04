"""D-1 — Output validation (the pipeline exit-point completeness check).

Before records are handed to Export (C8), every :class:`~backend.models.PageRecord`
must be complete and schema-valid per spec 04. This module is that final
``ValidationStep``: it re-validates each record via ``PageRecord.model_validate``
and fails fast with a clear, aggregated error listing every offending page —
rather than letting an incomplete record reach the migration tooling.

Why re-validate a record that was built as a validated model? Records are
assembled incrementally across stages and may be constructed from external or
replayed data (e.g. reviewer corrections, C7). The exit check is the single
guarantee that whatever reaches Export satisfies the 04 contract, regardless of
how it was produced.
"""
from __future__ import annotations

import logging
from collections.abc import Iterable

from pydantic import ValidationError

from backend.errors import RecordValidationError
from backend.models import PageRecord

logger = logging.getLogger(__name__)


def validate_record(record: PageRecord) -> PageRecord:
    """Return a fully validated PageRecord or raise ``RecordValidationError``.

    Round-trips the record through ``PageRecord.model_validate`` so the same 04
    schema rules that guard construction also guard the exit point (a record
    mutated into an invalid state, or built from a plain dict, is caught here).
    """
    try:
        return PageRecord.model_validate(record.model_dump())
    except ValidationError as exc:
        raise RecordValidationError.from_pydantic(record, exc) from exc


def validate_records(records: Iterable[PageRecord]) -> list[PageRecord]:
    """Validate a batch before export; raise on the FIRST-collected set of failures.

    Every record is checked (we do not stop at the first bad one) so the operator
    sees *all* problems at once. If any fail, a single ``RecordValidationError``
    is raised summarizing them; each failure is also logged. On success the
    validated records are returned in source order (unchanged).
    """
    validated: list[PageRecord] = []
    failures: list[str] = []
    for idx, record in enumerate(records):
        try:
            validated.append(validate_record(record))
        except RecordValidationError as exc:
            logger.error("PageRecord validation failed (page index %d): %s", idx, exc)
            failures.append(f"[{idx}] {exc}")
    if failures:
        raise RecordValidationError(
            None,
            f"{len(failures)} record(s) failed 04-schema validation:\n"
            + "\n".join(failures),
        )
    return validated
