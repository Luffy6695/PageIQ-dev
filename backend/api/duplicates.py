"""Duplicate read API — resolving a flagged page to its prior instance (O-6 AC-O6-5).

One endpoint, read-only:

* ``GET /api/duplicates/{page_id}`` — the fingerprint recorded for a page, plus the
  prior instance it duplicates when it is flagged.

**Why this exists as an API and not only in the review queue file.** AC-O6-5 requires
the prior instance to be *resolvable, not just referenced*: a reviewer looking at a
flagged page must be able to reach the original. The queue file carries a resolved
``duplicate_of`` block at export time, but a review UI works page-by-page long after
that file was written — and the prior wave may have been packaged (or archived) in the
meantime, which changes where the original can be found. This endpoint answers from
the live fingerprint store, so the link a reviewer follows is current rather than a
snapshot.

**Read-only on purpose**, mirroring :mod:`backend.api.waves`. Clearing a duplicate
flag is a *correction* with audit consequences and delivery effects, so it goes
through the existing reviewed-corrections path (``not_a_duplicate`` in
:mod:`backend.review`) where identity is resolved and the decision is audited — not
through an HTTP verb that mutates a fingerprint.

Role gate: Operator and above, plus Reviewer and Auditor, who are read-only over
results by the Epic M §4 permission matrix — the same gate the wave read API uses.
A Reviewer is precisely the role that needs this endpoint.
"""
from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException, status

from backend.auth.roles import Role, require_role

logger = logging.getLogger(__name__)

duplicates_router = APIRouter(prefix="/duplicates", tags=["duplicates"])


def _store():
    """The fingerprint store this endpoint reads from.

    Indirected through a module-level function for the same reason
    :mod:`backend.api.waves` does it: the endpoint uses the process-wide
    ``DATABASE_URL`` engine in production, and a test points this at its own SQLite
    file without having to reconfigure the whole app.
    """
    from backend.batch.fingerprints import FingerprintStore

    return FingerprintStore()


def _fingerprint_to_dict(row) -> dict:
    """The stable JSON shape for one fingerprint row.

    Deliberately excludes ``near_hash``/``near_bucket``: they are internal matching
    machinery, and a raw fingerprint is meaningless to a reviewer while being just
    enough to invite someone to reimplement matching outside
    :class:`~backend.batch.fingerprints.FingerprintStore`. ``content_hash`` is
    included because it is a stable, checkable identifier for the content.
    """
    return {
        "page_id": row.page_id,
        "content_hash": row.content_hash,
        "document_instance_id": row.document_instance_id,
        "wave_id": row.wave_id,
        "run_id": row.run_id,
        "source_file_id": row.source_file_id,
        "source_file_name": row.source_file_name,
        "source_page_number": row.source_page_number,
        "first_seen_at": row.first_seen_at,
        "packaged": bool(row.packaged),
        "package_path": row.package_path,
    }


@duplicates_router.get(
    "/{page_id:path}",
    dependencies=[
        Depends(require_role(Role.OPERATOR, Role.REVIEWER, Role.AUDITOR))
    ],
)
def get_duplicate(page_id: str) -> dict:
    """This page's fingerprint, and the prior instance it duplicates if any.

    ``page_id`` is the content-addressed ``<source_file_id>#p<n>``. It is declared as
    a ``:path`` parameter because that id contains a ``#`` — without it the fragment
    would be truncated by strict clients and the lookup would silently miss.

    404 when the page has no fingerprint: either it was processed with
    ``settings.duplicates.enabled: false``, or it has not been processed at all. The
    two are deliberately not distinguished — the API cannot tell them apart, and
    guessing would be worse than saying "no fingerprint recorded".
    """
    store = _store()
    try:
        row = store.get(page_id)
        if row is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=(
                    f"no fingerprint recorded for page {page_id!r} — the page may not "
                    "have been processed, or duplicate detection was disabled for its run"
                ),
            )
        payload = {"fingerprint": _fingerprint_to_dict(row), "duplicate_of": None}
        # Re-run the lookup against the STORE rather than trusting a stored link, so
        # the answer reflects the corpus as it is now (a prior wave packaged since the
        # page was processed will now report its package path).
        from backend.duplicates import Fingerprint, from_signed64

        fingerprint = Fingerprint(
            content_hash=row.content_hash,
            near_hash=None if row.near_hash is None else from_signed64(int(row.near_hash)),
            near_bucket=row.near_bucket,
        )
        match = store.match(page_id, fingerprint)
        if match is not None:
            payload["duplicate_of"] = match.to_dict()
            payload["explanation"] = match.explain()
        return payload
    finally:
        store.close()
