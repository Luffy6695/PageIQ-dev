"""users, sessions, login_attempts

Revision ID: 0001
Revises:
Create Date: 2026-07-16

The first schema migration (the app-global auth substrate). Revision IDs use a
zero-padded sequential scheme (0001, 0002, …) instead of Alembic's random hex, so
the version files sort and read in apply order; new revisions are auto-numbered by
the hook in ``backend/migrations/env.py``.
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '0001'
down_revision: Union[str, Sequence[str], None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table('login_attempts',
    sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
    sa.Column('username', sa.String(), nullable=False),
    sa.Column('ts', sa.String(), nullable=False),
    sa.Column('outcome', sa.String(), nullable=False),
    sa.Column('source_ip', sa.String(), nullable=True),
    sa.PrimaryKeyConstraint('id')
    )
    with op.batch_alter_table('login_attempts', schema=None) as batch_op:
        batch_op.create_index('idx_login_attempts_user', ['username'], unique=False)

    op.create_table('users',
    sa.Column('user_id', sa.String(), nullable=False),
    sa.Column('username', sa.String(), nullable=False),
    sa.Column('password_hash', sa.String(), nullable=False),
    sa.Column('role', sa.String(), nullable=False),
    sa.Column('is_active', sa.Boolean(), nullable=False),
    sa.Column('must_change_password', sa.Boolean(), nullable=False),
    sa.Column('created_at', sa.String(), nullable=False),
    sa.Column('deactivated_at', sa.String(), nullable=True),
    sa.PrimaryKeyConstraint('user_id')
    )
    # Case-insensitive UNIQUE username. Hand-added because autogenerate can't emit
    # this expression-based index (SQLite can't reflect functional indexes). The
    # lower(username) form is portable: it creates a working unique constraint on
    # BOTH SQLite and Postgres (replacing the old SQLite-only COLLATE NOCASE).
    op.create_index(
        'uq_users_username_ci', 'users', [sa.text('lower(username)')], unique=True
    )
    op.create_table('sessions',
    sa.Column('session_id', sa.String(), nullable=False),
    sa.Column('user_id', sa.String(), nullable=False),
    sa.Column('created_at', sa.String(), nullable=False),
    sa.Column('last_seen_at', sa.String(), nullable=False),
    sa.Column('expires_at', sa.String(), nullable=False),
    sa.ForeignKeyConstraint(['user_id'], ['users.user_id'], ),
    sa.PrimaryKeyConstraint('session_id')
    )
    with op.batch_alter_table('sessions', schema=None) as batch_op:
        batch_op.create_index('idx_sessions_user', ['user_id'], unique=False)


def downgrade() -> None:
    """Downgrade schema."""
    with op.batch_alter_table('sessions', schema=None) as batch_op:
        batch_op.drop_index('idx_sessions_user')

    op.drop_table('sessions')
    op.drop_index('uq_users_username_ci', table_name='users')
    op.drop_table('users')
    with op.batch_alter_table('login_attempts', schema=None) as batch_op:
        batch_op.drop_index('idx_login_attempts_user')

    op.drop_table('login_attempts')
