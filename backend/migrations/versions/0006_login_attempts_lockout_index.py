"""login_attempts lockout index

Adds the composite index covering the lockout count's full WHERE clause
(``lower(username)`` + ``outcome`` + a ``ts`` range) — the query
:meth:`backend.auth.store.UserStore.recent_failed_logins` runs on **every sign-in
attempt**, including successful ones.

Why it matters: ``login_attempts`` is append-only and never pruned, so with only
``idx_login_attempts_user`` (username alone) the count re-scans every attempt a
username has ever made. That cost grows without bound and lands on the login path,
where it is also the hot path for a brute-force attempt — exactly when the table is
growing fastest.

``lower(username)`` mirrors how the store compares (case-insensitively, matching
account lookup), so the index is usable by that query rather than merely present.
Expression indexes are portable here: ``lower()`` exists on SQLite and Postgres
alike, the same portability choice ``uq_users_username_ci`` makes in 0001.

Index-only change: no table is rewritten and no data is touched, so this applies to
a populated production database without downtime and downgrades cleanly.

Revision ID: 0006
Revises: 0005
Create Date: 2026-07-28

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '0006'
down_revision: Union[str, Sequence[str], None] = '0005'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

INDEX_NAME = "idx_login_attempts_lockout"


def upgrade() -> None:
    """Add the composite lockout index.

    Written with ``op.create_index`` + ``sa.text`` rather than ``batch_alter_table``
    because the leading element is an *expression*: SQLite cannot reflect
    expression-based indexes, so a batch (copy-and-swap) operation would silently
    drop it during the table rebuild.
    """
    op.create_index(
        INDEX_NAME,
        "login_attempts",
        [sa.text("lower(username)"), "outcome", "ts"],
        unique=False,
    )


def downgrade() -> None:
    """Drop the composite lockout index (leaves 0001's username index in place)."""
    op.drop_index(INDEX_NAME, table_name="login_attempts")
