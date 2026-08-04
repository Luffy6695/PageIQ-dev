"""Access & account-lifecycle audit log (Epic M / T7).

Reuses the E-3 :class:`backend.audit.AuditWriter` — the SAME class, hash-chained
append-only schema, ``verify_chain()``, query, and CSV export — but writes to its
own app-global **chain**, because access/account events are not tied to any upload
(story §0.5: "same audit substrate, not the same file").

S-3 turned "not the same file" into "not the same scope": access events go to
:data:`~backend.audit.ACCESS_SCOPE` on the shared ``DATABASE_URL`` engine, so they
are backed up with everything else instead of sitting in a loose SQLite file that a
restore drill could miss. ``DOCSORT_ACCESS_AUDIT_DB`` still selects a standalone
file when set — the test-isolation and ops escape hatch, unchanged.

One writer per app, built lazily and cached on ``app.state`` (mirroring the user
store). Events are recorded with the authenticated actor, the source IP ("from
where"), and an outcome (``success`` / ``denied`` / ``locked``) as AC6 requires;
they carry a NULL ``page_id`` since they are not page-scoped.
"""
from __future__ import annotations

import os
from datetime import datetime, timezone

from fastapi import Request

from backend.auth.access_audit_store import AccessAuditStore
from backend.audit import ACCESS_SCOPE, AuditWriter
from backend.auth.session import _settings
from backend.db import DATABASE_URL_FROM_ENV
from backend.models import AuditAction, AuditEvent

#: Overrides the configured ``auth.access_audit_db`` path (test isolation / ops),
#: mirroring the DOCSORT_USER_DB override convention.
ACCESS_AUDIT_DB_ENV = "DOCSORT_ACCESS_AUDIT_DB"


def resolve_access_audit_store(config_path: str | None = None) -> AccessAuditStore:
    """Build the access-audit store, resolving *where* the log lives (O-3).

    Precedence mirrors :func:`backend.auth.session.get_user_store`:

    1. ``DOCSORT_ACCESS_AUDIT_DB`` — an explicit operator/test override always wins.
    2. an **explicitly set** ``DATABASE_URL`` — production Postgres. This is the O-3
       fix: identity and the audit trail *for* that identity must share one engine.
       Otherwise enabling Postgres moves accounts into the database while leaving
       the record of who signed in, and what they were denied, on the app host's
       disk — where it is outside backup/retention and lost with the host.
    3. ``config_path`` — the configured ``auth.access_audit_db`` (dev default, a
       local SQLite file). Resolved by the caller, which has the request/settings.
    """
    override = os.environ.get(ACCESS_AUDIT_DB_ENV)
    if override:
        return AccessAuditStore(override)
    if DATABASE_URL_FROM_ENV:
        return AccessAuditStore()  # global DATABASE_URL engine (prod Postgres)
    return AccessAuditStore(config_path)


def client_ip(request: Request) -> str | None:
    """The caller's source IP ("from where", AC6), or None if unavailable."""
    return request.client.host if request.client else None


def get_access_auditor(request: Request) -> AccessAuditStore:
    """The process-wide access-audit store, created + cached on first use.

    Resolution order is :func:`resolve_access_audit_store` — env override, then an
    explicit ``DATABASE_URL`` (production Postgres), then the configured path.
    Resolution, mirroring :func:`backend.auth.session.get_user_store` so both auth
    stores answer "which engine am I on?" the same way:

    1. ``DOCSORT_ACCESS_AUDIT_DB`` — an explicit standalone file (test isolation, ops).
    2. an explicitly set ``DATABASE_URL`` — **production**: the shared engine, under
       :data:`~backend.audit.ACCESS_SCOPE`, so access events are backed up with
       everything else instead of in a loose file a restore drill could miss (S-3).
    3. ``settings.auth.access_audit_db`` — the zero-setup dev default.
    """
    state = request.app.state
    auditor = getattr(state, "access_auditor", None)
    if auditor is None:
        auditor = resolve_access_audit_store(_settings(request).auth.access_audit_db)
        override = os.environ.get(ACCESS_AUDIT_DB_ENV)
        if override:
            auditor = AuditWriter(override)
        elif DATABASE_URL_FROM_ENV:
            auditor = AuditWriter(scope=ACCESS_SCOPE)
        else:
            auditor = AuditWriter(_settings(request).auth.access_audit_db)
        state.access_auditor = auditor
    return auditor


def log_access_event(
    request: Request,
    action: AuditAction,
    *,
    actor: str,
    outcome: str,
    from_value: str | None = None,
    to_value: str | None = None,
    now: datetime | None = None,
) -> None:
    """Append one access/account event to the access-audit log (who/when/where/outcome).

    Non-page-scoped, so ``source_file_id``/``source_page_number`` are None (NULL
    ``page_id``). ``source_ip`` is taken from the request; the actor is always the
    server-known identity, never a client-supplied value.
    """
    get_access_auditor(request).append(
        AuditEvent(
            timestamp=now or datetime.now(timezone.utc),
            source_file_id=None,
            source_page_number=None,
            action=action,
            from_value=from_value,
            to_value=to_value,
            actor=actor,
            confidence=None,
            source_ip=client_ip(request),
            outcome=outcome,
        )
    )
