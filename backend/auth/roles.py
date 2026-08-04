"""Roles + server-side permission enforcement (Epic M, T2).

Each account carries exactly one :class:`Role`. The permission matrix (story §4)
is enforced **on the server** by :func:`require_role`, a FastAPI dependency
factory applied to every business endpoint — hiding a control in the UI is never
the enforcement mechanism (the access contract).

Denial semantics (AC3): a signed-in user acting outside their role gets a clear
``403``. The story also requires the denial to be recorded as a ``permission_denied``
access-audit entry; that log is built on the generalized ``AuditWriter`` substrate
in a later task (T7), so the audit write is intentionally NOT emitted here yet —
the single denial site below is where it will attach.

``require_role`` composes with :func:`~backend.auth.session.require_session`, so a
protected endpoint returns ``401`` for an unauthenticated caller (no valid session)
and ``403`` for an authenticated caller whose role is not permitted.
"""
from __future__ import annotations

from enum import Enum

from fastapi import Depends, HTTPException, Request, status

from backend.auth.session import require_session
from backend.auth.store import User
from backend.models import AuditAction


class Role(str, Enum):
    """The four account roles (story §4). Values match the stored (lower-cased) role."""

    ADMIN = "admin"
    OPERATOR = "operator"
    REVIEWER = "reviewer"
    AUDITOR = "auditor"


#: Every non-admin role — i.e. "any authenticated user" for read-only endpoints
#: anyone may reach (Admin is always permitted, see ``require_role``). Reviewers
#: must read source pages to review them; auditors are read-only over everything;
#: operators view their own run results.
AUTHENTICATED: tuple[Role, ...] = (Role.OPERATOR, Role.REVIEWER, Role.AUDITOR)

#: Human-readable capability summary (story §4 permission matrix). Reference for
#: operators/auditors and the frontend's cosmetic role-aware UI; enforcement is the
#: per-endpoint ``require_role`` calls in ``backend/api/app.py``, not this table.
PERMISSION_MATRIX: dict[Role, str] = {
    Role.ADMIN: "Manage users, edit configuration, and everything below.",
    Role.OPERATOR: "Upload blobs, run batches, and view results/dashboards.",
    Role.REVIEWER: "Work the review queue: confirm, correct, reject/reset.",
    Role.AUDITOR: "Read-only: results, review queue, audit log/exports, reports.",
}


def require_role(*allowed: Role):
    """FastAPI dependency factory enforcing the permission matrix (server-side, AC3).

    Returns a dependency that resolves the authenticated user via
    :func:`~backend.auth.session.require_session` (401 if there is no valid,
    non-expired session) and then checks the role: **Admin is always permitted**
    ("everything below", §4), and any role listed in ``allowed`` is permitted.
    Anyone else gets a ``403``.

    Use it in a route's ``dependencies=[...]`` — the resolved user is also returned
    so an endpoint that needs the identity can ``Depends`` on it directly.
    """
    permitted = {Role.ADMIN.value} | {r.value for r in allowed}

    def _dependency(request: Request, user: User = Depends(require_session)) -> User:
        if user.role.casefold() not in permitted:
            # AC3 + AC6: a clear 403, recorded as a `permission_denied` access-audit
            # entry (who / from where / outcome=denied). Local import avoids an
            # import cycle (access_audit -> session -> ... ; roles is imported early).
            from backend.auth.access_audit import log_access_event

            log_access_event(
                request,
                AuditAction.PERMISSION_DENIED,
                actor=user.username,
                outcome="denied",
                to_value=f"{request.method} {request.url.path}",
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="You are not permitted to perform this action.",
            )
        return user

    return _dependency
