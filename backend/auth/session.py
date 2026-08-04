"""Session creation, validation, and idle timeout (Epic M, T1).

Server-side sessions: Starlette's ``SessionMiddleware`` (wired in
``create_app``) signs a cookie that carries only an opaque session id
(:data:`SESSION_ID_KEY`); the authenticated identity and role are read from the
:class:`~backend.auth.store.UserStore`, never trusted from the client.

:func:`require_session` is the FastAPI dependency that gates protected endpoints
— it rejects an unauthenticated caller with 401, enforces the configurable idle
timeout (``auth.idle_timeout_minutes``, AC7), and slides the session's activity
clock forward on each authenticated request. :func:`login_session` /
:func:`logout_session` open and immediately invalidate a session.

The concrete store is built lazily on first use (:func:`get_user_store`) so that
merely importing the API module never touches ``settings.yaml`` — the same
fail-fast-at-runtime, not-at-import contract the API lifespan already keeps.
"""
from __future__ import annotations

import logging
import os
from datetime import datetime, timezone

from fastapi import HTTPException, Request, status

from backend.auth.store import Session, User, UserStore, ensure_bootstrap_admin
from backend.config import load_settings
from backend.db import DATABASE_URL_FROM_ENV

logger = logging.getLogger(__name__)

#: Key under which the opaque session id is stored in the signed session cookie.
SESSION_ID_KEY = "sid"

#: Overrides the configured ``auth.user_db`` path (test isolation / ops), mirroring
#: the existing OUTPUT_DIR / TESSERACT_CMD env-override convention.
USER_DB_ENV = "DOCSORT_USER_DB"
#: First-admin bootstrap credentials (T1 scaffolding — see ensure_bootstrap_admin).
BOOTSTRAP_ADMIN_ENV = "DOCSORT_BOOTSTRAP_ADMIN"
BOOTSTRAP_PASSWORD_ENV = "DOCSORT_BOOTSTRAP_PASSWORD"


def _settings(request: Request):
    """The app's validated settings, loaded + cached on ``app.state`` on first use."""
    state = request.app.state
    settings = getattr(state, "settings", None)
    if settings is None:
        settings = load_settings()
        state.settings = settings
    return settings


def resolve_user_store() -> UserStore:
    """Build a :class:`UserStore` using the standard, app-wide resolution order:

    1. ``DOCSORT_USER_DB`` — an explicit path or DB URL (test isolation / ops).
    2. an **explicitly set** ``DATABASE_URL`` — production Postgres (or a shared dev
       DB): accounts live in the same engine as everything else, so the store uses
       the global engine (``UserStore()`` with no path).
    3. ``settings.auth.user_db`` — the dev SQLite default (``var/users.db``).

    Shared by the API (:func:`get_user_store`), the CLI (``review``), and the dev
    seeder so all three point at the same store on any deployment.
    """
    override = os.environ.get(USER_DB_ENV)
    if override:
        return UserStore(override)
    if DATABASE_URL_FROM_ENV:
        return UserStore()  # global DATABASE_URL engine (prod Postgres)
    return UserStore(load_settings().auth.user_db)


def get_user_store(request: Request) -> UserStore:
    """The process-wide :class:`UserStore`, created + cached on first use.

    Store resolution follows :func:`resolve_user_store` (``DOCSORT_USER_DB`` →
    explicit ``DATABASE_URL`` → ``settings.auth.user_db``). On first creation the
    first admin is bootstrapped from env vars if the store is empty (see
    :func:`~backend.auth.store.ensure_bootstrap_admin`).
    """
    state = request.app.state
    store = getattr(state, "user_store", None)
    if store is None:
        store = resolve_user_store()
        state.user_store = store
        created = ensure_bootstrap_admin(
            store,
            os.environ.get(BOOTSTRAP_ADMIN_ENV),
            os.environ.get(BOOTSTRAP_PASSWORD_ENV),
        )
        if created is not None:
            logger.info("Bootstrapped first admin account %r from env.", created.username)
        elif store.count_users() == 0:
            logger.warning(
                "No user accounts exist and no bootstrap credentials were provided "
                "(set %s / %s). Login is unusable until an account is created.",
                BOOTSTRAP_ADMIN_ENV,
                BOOTSTRAP_PASSWORD_ENV,
            )
    return store


def _idle_timeout_minutes(request: Request) -> int:
    return _settings(request).auth.idle_timeout_minutes


def _is_expired(session: Session, now: datetime) -> bool:
    """True when ``now`` is past the session's ``expires_at`` (idle timeout, AC7)."""
    try:
        expires = datetime.fromisoformat(session.expires_at)
    except ValueError:
        return True  # unparseable timestamp -> treat as expired (fail safe)
    return now >= expires


def login_session(request: Request, store: UserStore, user: User) -> Session:
    """Open a fresh server-side session for ``user`` and set the cookie id.

    Any pre-existing session id in the cookie is invalidated first (session-
    fixation hardening) before the new one is issued.
    """
    old_sid = request.session.get(SESSION_ID_KEY)
    if old_sid:
        store.delete_session(old_sid)
    session = store.create_session(user.user_id, _idle_timeout_minutes(request))
    request.session[SESSION_ID_KEY] = session.session_id
    return session


def logout_session(request: Request, store: UserStore) -> bool:
    """Invalidate the current session immediately: drop the row + clear the cookie (AC7)."""
    sid = request.session.pop(SESSION_ID_KEY, None)
    return store.delete_session(sid) if sid else False


def require_session(request: Request) -> User:
    """FastAPI dependency: resolve the authenticated user or raise 401.

    Rejects a request with no session id, an unknown/expired session, or a
    deactivated account. On success, slides the idle-timeout clock forward and
    returns the :class:`~backend.auth.store.User`. This is the mechanism the access
    contract's "no session, no page" rule is built on; wiring it onto the business
    routers (per the role matrix) is a later task.
    """
    store = get_user_store(request)
    sid = request.session.get(SESSION_ID_KEY)
    if not sid:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Authentication required."
        )
    session = store.get_session(sid)
    if session is None:
        request.session.pop(SESSION_ID_KEY, None)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Session not found."
        )
    now = datetime.now(timezone.utc)
    if _is_expired(session, now):
        store.delete_session(sid)
        request.session.pop(SESSION_ID_KEY, None)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Session expired."
        )
    user = store.get_user_by_id(session.user_id)
    if user is None or not user.is_active:
        store.delete_session(sid)
        request.session.pop(SESSION_ID_KEY, None)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Account is not active."
        )
    store.touch_session(sid, _idle_timeout_minutes(request), now=now)
    return user
