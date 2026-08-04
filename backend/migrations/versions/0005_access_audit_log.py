"""access_audit_log — app-global access/account audit trail (O-3)

Moves the Epic M/T7 access-audit log off a local SQLite file and into whichever
engine ``DATABASE_URL`` selects, alongside ``users`` / ``sessions``. Identity and
the audit trail *for* that identity must not live in different places: with the
file-backed writer, enabling Postgres left the record of who signed in — and what
they were denied — on the app host's disk.

Also installs the engine-appropriate **append-only guard** (E-3 immutability). The
per-run ``audit.db`` uses SQLite ``RAISE(ABORT)`` triggers, which have no Postgres
equivalent, so the guard is created per dialect here and by
:func:`backend.auth.access_audit_store.install_append_only_guard` on SQLite opens.

Deliberately out of scope: the per-run ``audit.db`` / ``corrections.db``. Those are
per-run output artifacts (listed in a run's ``outputs``, downloaded through the API,
swept by retention), not app-global state.

Revision ID: 0005
Revises: 0004
Create Date: 2026-07-27 21:09:32.136657

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '0005'
down_revision: Union[str, Sequence[str], None] = '0004'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

#: Shared by both dialects so callers match one string whichever engine raised.
APPEND_ONLY_MESSAGE = "access_audit_log is append-only"


def _install_guard() -> None:
    """Create the UPDATE/DELETE guard for the active dialect (idempotent)."""
    bind = op.get_bind()
    if bind.dialect.name == "sqlite":
        op.execute(
            f"""
            CREATE TRIGGER IF NOT EXISTS access_audit_log_no_update
            BEFORE UPDATE ON access_audit_log
            BEGIN
                SELECT RAISE(ABORT, '{APPEND_ONLY_MESSAGE}: UPDATE is forbidden');
            END;
            """
        )
        op.execute(
            f"""
            CREATE TRIGGER IF NOT EXISTS access_audit_log_no_delete
            BEFORE DELETE ON access_audit_log
            BEGIN
                SELECT RAISE(ABORT, '{APPEND_ONLY_MESSAGE}: DELETE is forbidden');
            END;
            """
        )
    else:
        # PostgreSQL: no RAISE(ABORT); raise from a PL/pgSQL trigger function.
        # No trailing semicolons: `alembic upgrade --sql` appends its own, and a
        # doubled ";;" is a syntax error when the rendered DDL is run by hand.
        op.execute(
            f"""
            CREATE OR REPLACE FUNCTION access_audit_log_append_only()
            RETURNS TRIGGER AS $$
            BEGIN
                RAISE EXCEPTION '{APPEND_ONLY_MESSAGE}: % is forbidden', TG_OP;
            END;
            $$ LANGUAGE plpgsql
            """
        )
        for op_name in ("update", "delete"):
            op.execute(
                f"DROP TRIGGER IF EXISTS access_audit_log_no_{op_name} "
                f"ON access_audit_log"
            )
            op.execute(
                f"""
                CREATE TRIGGER access_audit_log_no_{op_name}
                BEFORE {op_name.upper()} ON access_audit_log
                FOR EACH ROW EXECUTE FUNCTION access_audit_log_append_only()
                """
            )


def _drop_guard() -> None:
    """Remove the guard so ``downgrade()`` can drop the table.

    A BEFORE DELETE trigger does not block DROP TABLE on either engine, but the
    Postgres trigger function would be left orphaned, so clean both up explicitly.
    """
    bind = op.get_bind()
    suffix = "" if bind.dialect.name == "sqlite" else " ON access_audit_log"
    op.execute(f"DROP TRIGGER IF EXISTS access_audit_log_no_update{suffix}")
    op.execute(f"DROP TRIGGER IF EXISTS access_audit_log_no_delete{suffix}")
    if bind.dialect.name != "sqlite":
        op.execute("DROP FUNCTION IF EXISTS access_audit_log_append_only()")


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table('access_audit_log',
    sa.Column('log_id', sa.Integer(), autoincrement=True, nullable=False),
    sa.Column('timestamp', sa.String(), nullable=False),
    sa.Column('action', sa.String(), nullable=False),
    sa.Column('page_id', sa.String(), nullable=True),
    sa.Column('actor_id', sa.String(), nullable=False),
    sa.Column('before_value', sa.String(), nullable=True),
    sa.Column('after_value', sa.String(), nullable=True),
    sa.Column('confidence', sa.Float(), nullable=True),
    sa.Column('source_ip', sa.String(), nullable=True),
    sa.Column('outcome', sa.String(), nullable=True),
    sa.Column('prev_hash', sa.String(), nullable=False),
    sa.Column('entry_hash', sa.String(), nullable=False),
    sa.PrimaryKeyConstraint('log_id')
    )
    with op.batch_alter_table('access_audit_log', schema=None) as batch_op:
        batch_op.create_index('idx_access_audit_action', ['action'], unique=False)
        batch_op.create_index('idx_access_audit_actor', ['actor_id'], unique=False)
        batch_op.create_index('idx_access_audit_timestamp', ['timestamp'], unique=False)

    _install_guard()


def downgrade() -> None:
    """Downgrade schema."""
    _drop_guard()

    with op.batch_alter_table('access_audit_log', schema=None) as batch_op:
        batch_op.drop_index('idx_access_audit_timestamp')
        batch_op.drop_index('idx_access_audit_actor')
        batch_op.drop_index('idx_access_audit_action')

    op.drop_table('access_audit_log')
