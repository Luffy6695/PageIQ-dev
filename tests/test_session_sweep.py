"""Expired session rows must be reclaimed, not accumulate forever.

Expired sessions are already *rejected* at request time, so this is not an access
control test — it is about unbounded growth. Every sign-in inserts a row and only an
explicit sign-out removes one, so every session a user abandons by closing the browser
stays in the table permanently. On a long-lived deployment that table grows without
limit and the ``idx_sessions_user`` lookup pays for dead rows forever.

The sweep must also be *precise*: deleting a live session would sign a working user out
mid-task, which is worse than the leak it fixes.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from backend.auth.store import UserStore


@pytest.fixture
def store(tmp_path) -> UserStore:
    s = UserStore(str(tmp_path / "users.db"))
    try:
        yield s
    finally:
        s.close()


def _user(store: UserStore, name: str):
    return store.create_user(name, "Str0ngPw!23", "operator")


def test_expired_session_is_removed(store: UserStore):
    now = datetime.now(timezone.utc)
    user = _user(store, "alice")
    # A session created 2 hours ago with a 30-minute timeout is long expired.
    store.create_session(user.user_id, 30, now=now - timedelta(hours=2))

    assert store.delete_expired_sessions(now=now) == 1


def test_live_session_is_never_touched(store: UserStore):
    """The dangerous failure mode: sweeping an active session signs a user out."""
    now = datetime.now(timezone.utc)
    user = _user(store, "bob")
    live = store.create_session(user.user_id, 30, now=now)

    assert store.delete_expired_sessions(now=now) == 0
    assert store.get_session(live.session_id) is not None


def test_sweep_is_selective_with_a_mix(store: UserStore):
    now = datetime.now(timezone.utc)
    user = _user(store, "carol")
    for age_hours in (5, 4, 3):
        store.create_session(user.user_id, 30, now=now - timedelta(hours=age_hours))
    live = store.create_session(user.user_id, 30, now=now)

    assert store.delete_expired_sessions(now=now) == 3
    assert store.get_session(live.session_id) is not None


def test_sweep_is_idempotent(store: UserStore):
    """Running it twice must not error or delete anything the second time."""
    now = datetime.now(timezone.utc)
    user = _user(store, "dave")
    store.create_session(user.user_id, 30, now=now - timedelta(hours=2))

    assert store.delete_expired_sessions(now=now) == 1
    assert store.delete_expired_sessions(now=now) == 0


def test_sweep_on_empty_table(store: UserStore):
    assert store.delete_expired_sessions() == 0


def test_boundary_not_yet_expired(store: UserStore):
    """A session expiring one second from now is still valid — do not sweep it.

    Guards the comparison operator: `<=` instead of `<` would evict a session in the
    same instant it is still being accepted at request time.
    """
    now = datetime.now(timezone.utc)
    user = _user(store, "erin")
    # expires_at = created + 30min; evaluate 30min - 1s later.
    store.create_session(user.user_id, 30, now=now)
    assert store.delete_expired_sessions(now=now + timedelta(minutes=30, seconds=-1)) == 0
