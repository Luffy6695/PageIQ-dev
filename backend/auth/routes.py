"""Auth HTTP surface: ``/api/auth/*`` (Epic M, T1).

Two routers live here:

  * ``router`` (``/api/auth/*``) — session auth: login / logout / me, plus the
    self-service ``change-password`` that completes the forced-first-login change
    (T4). Login is the one auth endpoint reachable without a session (alongside
    ``GET /api/health``); everything else depends on
    :func:`~backend.auth.session.require_session`.
  * ``admin_router`` (``/api/admin/*``) — the Admin-only account lifecycle (T4):
    create, list, deactivate, and reset accounts. Every endpoint is gated by
    ``require_role(Role.ADMIN)``.

Access & account-lifecycle events (sign-in, failed sign-in, lockout, sign-out,
account created/deactivated, password reset) are recorded to the app-global
access-audit log via :mod:`backend.auth.access_audit` (M/T7). Deactivation
"preserves history" by never deleting the account row.
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field

from backend.auth.passwords import (
    generate_temporary_password,
    hash_password,
    verify_password,
)
from backend.auth.access_audit import client_ip, log_access_event
from backend.auth.roles import Role, require_role
from backend.auth.session import (
    _settings,
    get_user_store,
    login_session,
    logout_session,
    require_session,
)
from backend.auth.store import User, UserStoreError
from backend.models import AuditAction

router = APIRouter(prefix="/api/auth", tags=["auth"])


class LoginIn(BaseModel):
    """Sign-in credentials posted by the login screen."""

    username: str = Field(min_length=1)
    password: str = Field(min_length=1)


class UserOut(BaseModel):
    """The authenticated user's public identity (never the password hash)."""

    username: str
    role: str
    must_change_password: bool


def _user_out(user: User) -> UserOut:
    return UserOut(
        username=user.username,
        role=user.role,
        must_change_password=user.must_change_password,
    )


@router.post("/login", response_model=UserOut)
def login(request: Request, body: LoginIn) -> UserOut:
    """Verify credentials and open a session (sets the signed session cookie).

    Returns a single 401 for an unknown username, a wrong password, a deactivated
    account, or a locked account (no account enumeration). Identity is only ever
    established from a verified password — never taken from the client. Every
    outcome is recorded to the access-audit log (AC6): a run of failed attempts
    (``auth.lockout_threshold`` within ``auth.lockout_minutes``) locks the account.
    """
    store = get_user_store(request)
    auth_cfg = _settings(request).auth
    username, ip = body.username, client_ip(request)

    # Already locked? Reject without checking the password, and log the denial.
    if store.recent_failed_logins(username, window_minutes=auth_cfg.lockout_minutes) >= (
        auth_cfg.lockout_threshold
    ):
        store.record_login_attempt(username, "locked", source_ip=ip)
        log_access_event(
            request, AuditAction.SIGN_IN_FAILED, actor=username, outcome="locked"
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Account is temporarily locked after repeated failed sign-ins.",
        )

    user = store.get_user_by_username(username)
    if user is None or not user.is_active or not verify_password(user.password_hash, body.password):
        store.record_login_attempt(username, "failed", source_ip=ip)
        # If this failure reached the threshold, the account is now locked (log it
        # as account_locked); otherwise it is an ordinary denied attempt.
        now_locked = store.recent_failed_logins(
            username, window_minutes=auth_cfg.lockout_minutes
        ) >= auth_cfg.lockout_threshold
        log_access_event(
            request,
            AuditAction.ACCOUNT_LOCKED if now_locked else AuditAction.SIGN_IN_FAILED,
            actor=username,
            outcome="locked" if now_locked else "denied",
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password.",
        )

    store.record_login_attempt(username, "success", source_ip=ip)
    login_session(request, store, user)
    log_access_event(request, AuditAction.SIGNED_IN, actor=user.username, outcome="success")
    return _user_out(user)


@router.post("/logout")
def logout(request: Request, user: User = Depends(require_session)) -> dict[str, str]:
    """End the current session immediately — the server-side row is removed (AC7)."""
    logout_session(request, get_user_store(request))
    log_access_event(request, AuditAction.SIGNED_OUT, actor=user.username, outcome="success")
    return {"status": "signed_out"}


@router.get("/me", response_model=UserOut)
def me(user: User = Depends(require_session)) -> UserOut:
    """The signed-in user (drives the frontend auth gate). 401 if not signed in."""
    return _user_out(user)


class ChangePasswordIn(BaseModel):
    """A signed-in user changing their own password."""

    current_password: str = Field(min_length=1)
    new_password: str = Field(min_length=1)


@router.post("/change-password", response_model=UserOut)
def change_password(
    request: Request, body: ChangePasswordIn, user: User = Depends(require_session)
) -> UserOut:
    """Change one's own password; clears the must-change flag (completes T4's reset/create).

    Verifies the current password before accepting the new one, so a stolen session
    alone cannot rotate the credential. This is the mechanism that lets a user
    satisfy the forced-first-login change an admin's create/reset imposes. Password
    complexity policy is a deferred config concern (M-7); only non-empty and
    different-from-current are enforced here.
    """
    if body.new_password == body.current_password:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="New password must differ from the current password.",
        )
    if not verify_password(user.password_hash, body.current_password):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Current password is incorrect.",
        )
    store = get_user_store(request)
    updated = store.set_password(
        user.user_id, hash_password(body.new_password), must_change_password=False
    )
    return _user_out(updated)


# --------------------------------------------------------------------------- #
# Admin account lifecycle — /api/admin/* (T4). Every endpoint is Admin-only.
# --------------------------------------------------------------------------- #
admin_router = APIRouter(prefix="/api/admin", tags=["admin"])


class CreateUserIn(BaseModel):
    """Admin request to create an account. ``role`` must be one of the four roles."""

    username: str = Field(min_length=1)
    role: Role


class AdminUserOut(BaseModel):
    """An account as seen by the admin screen (never the password hash)."""

    user_id: str
    username: str
    role: str
    is_active: bool
    must_change_password: bool
    created_at: str
    deactivated_at: str | None = None


class CredentialIssuedOut(AdminUserOut):
    """Create/reset response — carries the one-time password, shown to the admin once."""

    temporary_password: str


def _admin_user_out(user: User) -> AdminUserOut:
    return AdminUserOut(
        user_id=user.user_id,
        username=user.username,
        role=user.role,
        is_active=user.is_active,
        must_change_password=user.must_change_password,
        created_at=user.created_at,
        deactivated_at=user.deactivated_at,
    )


def _credential_out(user: User, temporary_password: str) -> CredentialIssuedOut:
    return CredentialIssuedOut(
        **_admin_user_out(user).model_dump(), temporary_password=temporary_password
    )


@admin_router.get("/users", response_model=list[AdminUserOut])
def list_users(request: Request, _admin: User = Depends(require_role(Role.ADMIN))) -> list[AdminUserOut]:
    """List all accounts (active and deactivated) for the admin screen."""
    return [_admin_user_out(u) for u in get_user_store(request).list_users()]


@admin_router.post("/users", response_model=CredentialIssuedOut, status_code=status.HTTP_201_CREATED)
def create_user(
    request: Request, body: CreateUserIn, admin: User = Depends(require_role(Role.ADMIN))
) -> CredentialIssuedOut:
    """Create an account with a one-time password and forced first-login change (AC4).

    A random temporary password is issued (returned once, for the admin to hand
    over) and stored only as an Argon2id hash with ``must_change_password=True``.
    A duplicate username is a ``409``; a blank username a ``400``; an invalid role
    is rejected by request validation (``422``). The creation is recorded to the
    access-audit log (M/T7).
    """
    if not body.username.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="username must not be blank."
        )
    store = get_user_store(request)
    temporary_password = generate_temporary_password()
    try:
        user = store.create_user(
            body.username, temporary_password, body.role.value, must_change_password=True
        )
    except UserStoreError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    log_access_event(
        request,
        AuditAction.ACCOUNT_CREATED,
        actor=admin.username,
        outcome="success",
        to_value=f"{user.username} ({user.role})",
    )
    return _credential_out(user, temporary_password)


@admin_router.post("/users/{user_id}/deactivate", response_model=AdminUserOut)
def deactivate_user(
    request: Request, user_id: str, admin: User = Depends(require_role(Role.ADMIN))
) -> AdminUserOut:
    """Deactivate an account (AC4): it can no longer sign in, but its history stays.

    Deactivation is not deletion — the row and audit trail remain attributable, and
    the account's open sessions are revoked immediately. An admin cannot deactivate
    their own account (``400``, avoids self-lockout); an unknown user is ``404``.
    """
    if user_id == admin.user_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="You cannot deactivate your own account.",
        )
    try:
        user = get_user_store(request).deactivate_user(user_id)
    except UserStoreError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    log_access_event(
        request,
        AuditAction.ACCOUNT_DEACTIVATED,
        actor=admin.username,
        outcome="success",
        to_value=user.username,
    )
    return _admin_user_out(user)


@admin_router.post("/users/{user_id}/reset", response_model=CredentialIssuedOut)
def reset_password(
    request: Request, user_id: str, admin: User = Depends(require_role(Role.ADMIN))
) -> CredentialIssuedOut:
    """Reset an account's password to a new one-time credential (AC4).

    Issues a fresh temporary password (returned once), stores only its hash with
    ``must_change_password=True``, and revokes the account's open sessions so the
    old credential is dead everywhere. An unknown user is ``404``. Recorded to the
    access-audit log (M/T7).
    """
    store = get_user_store(request)
    temporary_password = generate_temporary_password()
    try:
        user = store.set_password(
            user_id, hash_password(temporary_password), must_change_password=True
        )
    except UserStoreError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    store.delete_sessions_for_user(user_id)
    log_access_event(
        request,
        AuditAction.PASSWORD_RESET,
        actor=admin.username,
        outcome="success",
        to_value=user.username,
    )
    return _credential_out(user, temporary_password)
