"""The single source of actor / reviewer identity (Epic M, T6).

Every correction and every audit actor field must be populated from the
authenticated session — never from a value the client sends (the access
contract). :func:`current_actor` is that single source: a FastAPI dependency that
resolves the signed-in user via :func:`~backend.auth.session.require_session` and
returns the authenticated username. Because it *is* the session lookup, there is
no code path here that could read a client-supplied identity.

Endpoints inject it as ``actor: str = Depends(current_actor)`` and pass that value
into the correction/audit paths. It composes with ``require_role(...)`` (both
depend on ``require_session``, which FastAPI resolves once per request), so a
role-gated endpoint and its actor come from the same verified session.

The CLI has no HTTP session, so it derives its actor separately (a
``--actor``/``DOCSORT_ACTOR`` identity validated against a real local account in
:mod:`backend.cli`); it does not use this dependency.
"""
from __future__ import annotations

from fastapi import Depends

from backend.auth.session import require_session
from backend.auth.store import User


def current_actor(user: User = Depends(require_session)) -> str:
    """Return the authenticated username — the only accepted actor identity (AC5)."""
    return user.username
