"""O-2: run-state checkpoint marker + resume provenance on batch_runs

Revision ID: 0003
Revises: 0002
Create Date: 2026-07-28

O-2 (checkpoint/resume at archive scale) extends the run-state row that K-1
introduced rather than replacing it — the durable work queue (``batch_checkpoint``)
and the content-addressed result table (``batch_page_result``) already satisfy
O-2's durability and idempotency requirements, so this migration only adds what
O-2 needs on top:

* ``last_checkpoint_position`` / ``last_checkpoint_at`` — the checkpoint marker an
  operator (and the resume audit entry) reads to see how far a run got.
* ``resume_count`` / ``last_resumed_at`` / ``last_resumed_by`` — resume provenance,
  so "who resumed this run, when, how many times" is answerable from run state and
  not only from the audit log.

Every column is nullable or has a server default, so this is a safe online add on
an existing Postgres deployment with in-flight run history: existing rows get
position 0 / resume_count 0, which reads correctly as "never checkpointed, never
resumed" for pilot-era runs.
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '0003'
down_revision: Union[str, Sequence[str], None] = '0002'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Add the O-2 checkpoint-marker and resume-provenance columns."""
    with op.batch_alter_table('batch_runs', schema=None) as batch_op:
        # server_default is required (not just default=): an ALTER on a table with
        # existing rows must give those rows a value for a NOT NULL column.
        batch_op.add_column(
            sa.Column(
                'last_checkpoint_position',
                sa.Integer(),
                nullable=False,
                server_default='0',
            )
        )
        batch_op.add_column(
            sa.Column('last_checkpoint_at', sa.String(), nullable=True)
        )
        batch_op.add_column(
            sa.Column(
                'resume_count', sa.Integer(), nullable=False, server_default='0'
            )
        )
        batch_op.add_column(sa.Column('last_resumed_at', sa.String(), nullable=True))
        batch_op.add_column(sa.Column('last_resumed_by', sa.String(), nullable=True))

    # The idempotency lookup (O-2 Task 2) is a primary-key hit on
    # batch_page_result.page_id, so it is already an indexed lookup and needs no
    # index here. This index serves the *reporting* direction — "which pages of this
    # run have results" — which the run-scoped output rebuild walks.
    with op.batch_alter_table('batch_page_result', schema=None) as batch_op:
        batch_op.create_index(
            'idx_batch_page_result_run', ['run_id'], unique=False
        )


def downgrade() -> None:
    """Drop the O-2 columns + index."""
    with op.batch_alter_table('batch_page_result', schema=None) as batch_op:
        batch_op.drop_index('idx_batch_page_result_run')

    with op.batch_alter_table('batch_runs', schema=None) as batch_op:
        batch_op.drop_column('last_resumed_by')
        batch_op.drop_column('last_resumed_at')
        batch_op.drop_column('resume_count')
        batch_op.drop_column('last_checkpoint_at')
        batch_op.drop_column('last_checkpoint_position')
