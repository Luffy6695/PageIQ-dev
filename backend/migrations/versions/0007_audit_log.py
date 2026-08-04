"""S-3: audit_log on the shared engine (append-only, hash-chained)

Revision ID: 0004
Revises: 0003
Create Date: 2026-07-28

Brings the audit log onto the same database as everything else. It was the last
store still opening a raw ``sqlite3`` connection against a file path, which left
two problems that get worse at archive scale:

1. **Backup/restore spanned two engines.** Postgres held users, sessions, and batch
   state; the tamper-evident audit trail sat in loose SQLite files. The S-2 restore
   drill had to cover both, and a restore that recovered the database but not the
   audit files would have looked like a success.
2. **Appends were serialized by a per-process lock.** That is sufficient for one
   API process with N worker threads and insufficient for anything past it — two
   worker processes, or a second API instance behind a load balancer, could
   interleave reads of the chain head and write two entries claiming the same
   position.

``PRIMARY KEY (scope, log_id)`` fixes (2) at the storage layer rather than in
application code: the chain position is claimed by the INSERT, so a racing writer
loses on the primary key and retries against the winner's entry. This is why the
key is a composite of scope + position and ``log_id`` is **not** a serial/identity
column — the value is derived from the scope's current head, so the application
must supply it. Making it autoincrement here would silently remove the guarantee.

``scope`` is the chain key: one table now holds what used to be many files (one per
run, plus the app-global access log), and hashes chain within a scope. It stores a
digest of the run's output directory, never the path itself — an on-prem archive
path routinely embeds a member name (D-2), and the audit table must not become a
new place that leaks one.

Append-only enforcement is installed here as a Postgres trigger pair over a
``plpgsql`` function, mirroring the SQLite triggers
:func:`backend.audit.install_immutability` creates. The immutability guarantee must
not depend on which engine you are on, or on whether the table was created by this
migration or by ``create_all`` on SQLite.

Safe on an existing deployment: this only CREATEs. No pilot-era table is touched,
so there is nothing to backfill and no lock taken on live data. Audit files written
before this revision are migrated separately and explicitly, by
``docsort audit import`` — a data migration an operator runs and verifies, not
something a schema upgrade should do silently to evidence.
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '0007'
down_revision: Union[str, Sequence[str], None] = '0006'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


# Blocks UPDATE and DELETE at the database layer, so the log is immutable against a
# direct psql prompt and not only against the Python API (E-3 Task 2). Kept in sync
# with backend.audit._POSTGRES_IMMUTABILITY.
_APPEND_ONLY_FUNCTION = """
CREATE OR REPLACE FUNCTION audit_log_append_only() RETURNS trigger AS $$
BEGIN
    RAISE EXCEPTION 'audit_log is append-only: % is forbidden', TG_OP;
END;
$$ LANGUAGE plpgsql
"""


def upgrade() -> None:
    """Create ``audit_log`` and its append-only guards."""
    op.create_table(
        'audit_log',
        # The chain key. 128 chars fits the derived "dir:<32-hex>" form with room
        # for the hand-written scopes ops tooling and tests use.
        sa.Column('scope', sa.String(length=128), nullable=False),
        # The entry's 1-based position within its scope. Deliberately not an
        # identity column: see the module docstring.
        sa.Column('log_id', sa.Integer(), autoincrement=False, nullable=False),
        # ISO-8601 strings, like every other timestamp in this schema, so the same
        # values work identically on SQLite and Postgres.
        sa.Column('timestamp', sa.String(), nullable=False),
        sa.Column('action', sa.String(), nullable=False),
        # NULL for a non-page-scoped event (M/T7): access and account-lifecycle
        # events belong to no page.
        sa.Column('page_id', sa.String(), nullable=True),
        sa.Column('actor_id', sa.String(), nullable=False),
        sa.Column('before_value', sa.String(), nullable=True),
        sa.Column('after_value', sa.String(), nullable=True),
        sa.Column('confidence', sa.Float(), nullable=True),
        # M/T7 (AC6): "from where" + outcome, hashed only when present so rows
        # written before T7 stay verifiable under the original formula.
        sa.Column('source_ip', sa.String(), nullable=True),
        sa.Column('outcome', sa.String(), nullable=True),
        sa.Column('prev_hash', sa.String(), nullable=False),
        sa.Column('entry_hash', sa.String(), nullable=False),
        sa.PrimaryKeyConstraint('scope', 'log_id'),
    )
    # The N-5 drill-down: "this page's trail" inside a run's chain.
    op.create_index(
        'idx_audit_log_scope_page', 'audit_log', ['scope', 'page_id'], unique=False
    )

    if op.get_bind().dialect.name == 'postgresql':
        op.execute(_APPEND_ONLY_FUNCTION)
        op.execute(
            "CREATE TRIGGER audit_log_no_update BEFORE UPDATE ON audit_log "
            "FOR EACH ROW EXECUTE FUNCTION audit_log_append_only()"
        )
        op.execute(
            "CREATE TRIGGER audit_log_no_delete BEFORE DELETE ON audit_log "
            "FOR EACH ROW EXECUTE FUNCTION audit_log_append_only()"
        )
    else:
        # SQLite: the same guarantee, expressed as RAISE(ABORT) triggers.
        op.execute(
            "CREATE TRIGGER IF NOT EXISTS audit_log_no_update "
            "BEFORE UPDATE ON audit_log BEGIN "
            "SELECT RAISE(ABORT, 'audit_log is append-only: UPDATE is forbidden'); END"
        )
        op.execute(
            "CREATE TRIGGER IF NOT EXISTS audit_log_no_delete "
            "BEFORE DELETE ON audit_log BEGIN "
            "SELECT RAISE(ABORT, 'audit_log is append-only: DELETE is forbidden'); END"
        )


def downgrade() -> None:
    """Drop ``audit_log``, its guards, and its index.

    Note what this destroys: the audit trail itself. A downgrade is a schema
    rollback, not a data-preserving one — export any scope worth keeping to a
    portable file (``docsort audit export``) before running it.
    """
    if op.get_bind().dialect.name == 'postgresql':
        op.execute("DROP TRIGGER IF EXISTS audit_log_no_update ON audit_log")
        op.execute("DROP TRIGGER IF EXISTS audit_log_no_delete ON audit_log")
        op.execute("DROP FUNCTION IF EXISTS audit_log_append_only()")
    else:
        op.execute("DROP TRIGGER IF EXISTS audit_log_no_update")
        op.execute("DROP TRIGGER IF EXISTS audit_log_no_delete")

    op.drop_index('idx_audit_log_scope_page', table_name='audit_log')
    op.drop_table('audit_log')
