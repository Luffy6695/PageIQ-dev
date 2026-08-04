"""O-5: page quarantine record on batch_checkpoint (+ migrate legacy 'error' rows)

Revision ID: 0004
Revises: 0003
Create Date: 2026-07-29

O-5 (quarantine failed pages with reasons + bulk retry) keeps quarantine state
*alongside* run state rather than in a separate store (O-5 §4), so a quarantined
page is the same ``batch_checkpoint`` row it always was, in the ``quarantined``
status, carrying its failure record:

* ``quarantine_reason`` — the failure category
  (:class:`~backend.batch.quarantine.QuarantineReason`), so the quarantine list and
  the reconciliation report can group and count failures meaningfully.
* ``quarantine_stage`` — which per-page stage raised it (extract/classify/tag/route).
* ``quarantined_at`` — when it was filed.
* ``quarantine_attempts`` — how many times the page has failed. Never reset, so a
  page that keeps failing on retry is a growing count rather than a replaced record.

Every added column is nullable or has a server default, so this is a safe online add
on a deployment with in-flight run history.

**The status rename.** O-5 replaces the pilot's terminal ``error`` page status with
``quarantined``: a failed page is not a noted-and-forgotten error but a tracked,
categorised, retryable item that must appear in the run's page accounting. Keeping
both values would mean two names for one condition, so existing ``error`` rows are
rewritten here. Their specific cause was never recorded (the pilot stored only a
free-text message, which is preserved in ``error_message``), so they are classified
as ``unexpected_error`` at stage ``unknown`` with one recorded attempt — an honest
"this failed once, cause unclassified" rather than an invented category.
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '0004'
down_revision: Union[str, Sequence[str], None] = '0003'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Add the O-5 quarantine columns, then migrate legacy ``error`` rows."""
    with op.batch_alter_table('batch_checkpoint', schema=None) as batch_op:
        batch_op.add_column(sa.Column('quarantine_reason', sa.String(), nullable=True))
        batch_op.add_column(sa.Column('quarantine_stage', sa.String(), nullable=True))
        batch_op.add_column(sa.Column('quarantined_at', sa.String(), nullable=True))
        # server_default is required (not just default=): an ALTER on a table with
        # existing rows must give those rows a value for a NOT NULL column.
        batch_op.add_column(
            sa.Column(
                'quarantine_attempts',
                sa.Integer(),
                nullable=False,
                server_default='0',
            )
        )

    # Pre-O-5 failures become quarantined pages so they are counted, listed, and
    # retryable like any other failure — otherwise an upgraded deployment would hold
    # pages in a status nothing reports on. `quarantined_at` reuses the row's own
    # completed_at (when the failure was recorded) instead of stamping "now", which
    # would date every historical failure to the migration.
    op.execute(
        """
        UPDATE batch_checkpoint
           SET status = 'quarantined',
               quarantine_reason = 'unexpected_error',
               quarantine_stage = 'unknown',
               quarantined_at = completed_at,
               quarantine_attempts = 1
         WHERE status = 'error'
        """
    )

    # The listing query is "this run's quarantined pages", already served by the
    # K-1 (run_id, status) index — no new index is needed.


def downgrade() -> None:
    """Restore the ``error`` status, then drop the O-5 columns."""
    op.execute(
        "UPDATE batch_checkpoint SET status = 'error' WHERE status = 'quarantined'"
    )
    with op.batch_alter_table('batch_checkpoint', schema=None) as batch_op:
        batch_op.drop_column('quarantine_attempts')
        batch_op.drop_column('quarantined_at')
        batch_op.drop_column('quarantine_stage')
        batch_op.drop_column('quarantine_reason')
