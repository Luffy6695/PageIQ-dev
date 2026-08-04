"""Wave read API — what the batch/wave dashboard consumes (O-4 AC-O4-7).

Two endpoints, both read-only:

* ``GET /api/waves``            — the wave list, newest first, optional status filter.
* ``GET /api/waves/{wave_id}``  — one wave's accounting, throughput, and blobs.

**Read-only on purpose.** Creating, starting, packaging, and archiving a wave are
operator actions with audit consequences and, in the archive case, irreversible
disk effects; they belong on the CLI where an operator runs them deliberately with
a resolved identity. Exposing them as HTTP verbs would invite a dashboard button
that archives a wave on a mis-click. The dashboard's job is to *show* the wave.

The payload comes from :meth:`backend.batch.waves.WaveState.to_dict` — the exact
same dict ``docsort-batch wave status --json`` prints — so the CLI and the API can
never disagree about what a wave looks like. A test pins that equivalence.

Role gate: Operator and above (Admin is always permitted by ``require_role``), plus
Auditor and Reviewer, who are read-only over results by the §4 permission matrix.
"""
from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException, Query, status

from backend.auth.roles import Role, require_role
from backend.batch.waves import WaveError, WaveStore

logger = logging.getLogger(__name__)

waves_router = APIRouter(prefix="/waves", tags=["waves"])


def _store() -> WaveStore:
    """Bind to the process-wide ``DATABASE_URL`` engine (no per-request engine)."""
    return WaveStore()


@waves_router.get(
    "",
    dependencies=[
        Depends(require_role(Role.OPERATOR, Role.REVIEWER, Role.AUDITOR))
    ],
)
def list_waves(
    wave_status: str | None = Query(
        default=None,
        alias="status",
        description="Filter by wave status (queued/processing/review/packaged/archived).",
    ),
    limit: int = Query(default=100, ge=1, le=500),
) -> list[dict]:
    """The wave list for the dashboard.

    Reads only the ``waves`` table — the counters are stored, so listing 500 waves
    costs 500 rows rather than 500 aggregates over ``batch_checkpoint`` (AC-O4-8).
    """
    store = _store()
    return [w.to_dict() for w in store.list_waves(status=wave_status, limit=limit)]


@waves_router.get(
    "/{wave_id}",
    dependencies=[
        Depends(require_role(Role.OPERATOR, Role.REVIEWER, Role.AUDITOR))
    ],
)
def get_wave(wave_id: str) -> dict:
    """One wave's full detail: accounting, throughput, blobs, and its runs."""
    store = _store()
    try:
        # Refresh before reading so a dashboard poll reflects a run that finished
        # since the last one. This is the single aggregate on the path; the read
        # itself is a primary-key hit.
        store.refresh_accounting(wave_id)
        state = store.require(wave_id)
    except WaveError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)
        ) from exc

    payload = state.to_dict()
    payload["blobs"] = [
        {
            "source_file_id": b.source_file_id,
            "source_file_name": b.source_file_name,
            "page_count": b.page_count,
            "status": b.status,
        }
        for b in store.blobs(wave_id)
    ]
    payload["run_ids"] = store.runs(wave_id)
    return payload
