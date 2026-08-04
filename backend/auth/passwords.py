"""Password hashing for the auth layer (Epic M, T1).

Argon2id via ``argon2-cffi`` — the build's chosen algorithm (story §0.3; do not
also add bcrypt). Passwords are **never** stored or transmitted in a reversible
form (AC2): only the Argon2id hash string is persisted, and it embeds its own
random salt and cost parameters, so nothing here can recover an original
password — only verify a candidate against a stored hash.

This module is the single place hashing happens. Lockout accounting (repeated
failed sign-ins → temporary lock, AC6) belongs with the access-audit work in a
later task and is deliberately not implemented here.
"""
from __future__ import annotations

import secrets

from argon2 import PasswordHasher
from argon2.exceptions import VerificationError

# Library defaults are Argon2id with modern cost parameters — sufficient for the
# demo/on-prem deployment. One shared, thread-safe hasher instance.
_HASHER = PasswordHasher()


def hash_password(password: str) -> str:
    """Return an Argon2id hash string for ``password`` (salt + params embedded).

    Raises ``ValueError`` on an empty password so a blank credential can never be
    stored (account creation and reset are the only callers).
    """
    if not password:
        raise ValueError("password must be a non-empty string")
    return _HASHER.hash(password)


def verify_password(password_hash: str, password: str) -> bool:
    """True iff ``password`` matches the stored Argon2id ``password_hash``.

    Returns ``False`` (never raises) on a mismatch or a malformed/empty stored
    hash, so callers get a plain boolean and a bad hash can't crash a login. A
    rehash-needed hash still verifies ``True`` — transparent re-hashing on cost
    upgrades is a future concern, not required for T1.
    """
    if not password_hash or not password:
        return False
    try:
        return _HASHER.verify(password_hash, password)
    # VerifyMismatchError subclasses VerificationError (wrong password); a
    # malformed stored hash raises InvalidHash, a ValueError subclass. Catching
    # both by base class stays correct across argon2-cffi versions (the exact
    # InvalidHash* name has changed between releases).
    except (VerificationError, ValueError):
        return False


def generate_temporary_password(nbytes: int = 12) -> str:
    """Issue a random, one-time password (URL-safe) for admin create/reset (T4).

    Used for "one-time credential issuance": the admin endpoints hand the returned
    string to the operator once and store only its Argon2id hash with
    ``must_change_password=True``, so it must be changed at first sign-in. Uses
    :mod:`secrets` (CSPRNG); ~16 characters at the default ``nbytes``.
    """
    return secrets.token_urlsafe(nbytes)
