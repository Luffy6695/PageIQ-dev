"""Seed a fixed set of DEV accounts so every machine shares the same logins.

The account store (``var/users.db``) holds Argon2id password hashes and is
gitignored on purpose (never commit password hashes / session data). That means
it is NOT shared through git — each checkout starts empty. This script closes
that gap for local development: it creates (or re-syncs) a known, throwaway set
of accounts so two developers can log in with the *same* credentials without
copying the database file around.

    python scripts/seed_dev_users.py            # create/refresh the dev accounts
    python scripts/seed_dev_users.py --list     # just show what's in the store

Path resolution mirrors the app and CLI: the ``DOCSORT_USER_DB`` env var wins,
otherwise ``auth.user_db`` from config (default ``var/users.db``). Run it against
the same DB the backend uses and both of you get identical, ready-to-use logins.

Idempotent: an account that already exists has its password reset to the value
below (and ``must_change_password`` cleared), so re-running always converges to
the documented credentials regardless of the store's prior state.

WARNING — DEV ONLY. These are well-known, low-entropy passwords committed to the
repo. Never run this against a production/staging store, and never reuse these
credentials outside local development.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow `python scripts/seed_dev_users.py` from the repo root even if the
# package isn't installed (mirrors the other scripts in this folder).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.auth.passwords import hash_password  # noqa: E402
from backend.auth.session import resolve_user_store  # noqa: E402
from backend.auth.store import UserStore  # noqa: E402

# (username, password, role) — one account per role in the permission matrix
# (backend/auth/roles.py §4). DEV-ONLY throwaway credentials.
DEV_USERS: list[tuple[str, str, str]] = [
    ("admin", "Admin@dev123", "admin"),
    ("operator", "Operator@dev123", "operator"),
    ("reviewer", "Reviewer@dev123", "reviewer"),
    ("auditor", "Auditor@dev123", "auditor"),
]


def _list(store: UserStore) -> int:
    users = store.list_users()
    if not users:
        print("(no accounts in the store)")
        return 0
    print(f"{len(users)} account(s):")
    for u in users:
        state = "active" if u.is_active else "inactive"
        flag = " must-change-password" if u.must_change_password else ""
        print(f"  {u.username:<12} {u.role:<9} {state}{flag}")
    return 0


def seed(store: UserStore) -> None:
    """Create or password-reset each DEV account so it matches DEV_USERS exactly."""
    for username, password, role in DEV_USERS:
        existing = store.get_user_by_username(username)
        if existing is None:
            store.create_user(username, password, role, must_change_password=False)
            print(f"  created  {username:<12} ({role})")
        else:
            # Converge to the documented password and clear the change-on-login
            # flag; leaves role/lifecycle as-is (a deactivated account stays so).
            store.set_password(
                existing.user_id, hash_password(password), must_change_password=False
            )
            note = "" if existing.is_active else " [inactive — reactivate via admin]"
            print(f"  refreshed {username:<11} ({existing.role}){note}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="seed_dev_users", description=__doc__)
    parser.add_argument(
        "--list",
        action="store_true",
        help="Show the accounts currently in the store and exit (no changes).",
    )
    args = parser.parse_args(argv)

    store = resolve_user_store()
    print(f"user store: {store.path}")
    try:
        if args.list:
            return _list(store)
        seed(store)
    finally:
        store.close()

    print("\nDev accounts ready. Sign in with:")
    for username, password, role in DEV_USERS:
        print(f"  {role:<9} {username} / {password}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
