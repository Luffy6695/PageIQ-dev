"""Actor identity resolution for CLI-triggered, audited actions (M/T6, O-2).

Any command that writes an audit entry needs to say *who* did it, and a
caller-supplied string is not evidence: the project's rule (M/T6) is that an actor
must resolve to a real, active local account before it is written to the audit log.
That rule was implemented inline in ``docsort review``; O-2 needs the same
guarantee for ``docsort-batch resume``, so it lives here once instead of twice.

Two shapes of caller:

* **A human ran the command** — they pass ``--actor`` (or set ``DOCSORT_ACTOR``).
  The name is validated against the user store and rejected if it is unknown or
  deactivated. See :func:`resolve_human_actor`.
* **An automated supervisor ran it** — systemd restarting a killed batch, a
  Kubernetes liveness restart, a cron sweep. There is no human to name, and
  blocking the resume would defeat the point of making interruption cheap. These
  callers get an explicit, non-forgeable *system* actor label instead. See
  :func:`resolve_operator_actor`.

The distinction matters for reading the audit log: ``system:docsort-batch`` is a
truthful "an automated restart did this", never a stand-in for an unnamed human.
"""
from __future__ import annotations

import os

#: Env var a human actor can be supplied through instead of a command-line flag.
ACTOR_ENV = "DOCSORT_ACTOR"

#: The actor recorded when a resume is triggered with no human identity supplied.
#: Namespaced with ``system:`` so it cannot collide with a real username (the user
#: store rejects ``:`` in usernames) — an auditor can always tell the two apart.
SYSTEM_ACTOR = "system:docsort-batch"


class ActorError(Exception):
    """The supplied actor identity is missing or is not a valid active account."""


def validate_actor(actor: str) -> str:
    """Return ``actor``'s canonical username, or raise if it is not a valid account.

    Resolves the store exactly as the API and ``docsort review`` do
    (``DOCSORT_USER_DB`` → explicit ``DATABASE_URL`` → ``auth.user_db``), so an
    identity that works in one entry point works in all of them.
    """
    from backend.auth.session import resolve_user_store

    store = resolve_user_store()
    try:
        user = store.get_user_by_username(actor)
    finally:
        store.close()
    if user is None or not user.is_active:
        raise ActorError(
            f"actor {actor!r} is not a valid, active local account "
            "(create one with an admin before performing audited actions)."
        )
    return user.username


def resolve_human_actor(actor: str | None) -> str:
    """Resolve a **required** human actor from ``--actor`` / ``DOCSORT_ACTOR``.

    Used where an audited action is meaningless without a named human — e.g.
    applying reviewer corrections, where the decision itself is the human's.
    """
    actor = actor or os.environ.get(ACTOR_ENV)
    if not actor:
        raise ActorError(
            f"an actor identity is required: pass --actor or set {ACTOR_ENV}."
        )
    return validate_actor(actor)


def resolve_operator_actor(actor: str | None) -> str:
    """Resolve an **optional** operator actor, falling back to :data:`SYSTEM_ACTOR`.

    For operational actions that a machine may legitimately trigger (O-2 resume).
    A supplied name is still fully validated — the fallback is for *absence* of an
    identity, never a way to skip validation of one that was given.
    """
    actor = actor or os.environ.get(ACTOR_ENV)
    if not actor:
        return SYSTEM_ACTOR
    return validate_actor(actor)
