"""O-4 — wave management: ``waves``, ``wave_blobs``, and ``batch_runs.wave_id``.

A wave is the management unit above a run: a named, tracked set of source blobs
that moves through queued -> processing -> review -> packaged -> archived, so a
multi-million-page archive is a managed programme rather than one giant run.

Two tables and one column:

* ``waves`` — the wave record, its lifecycle status, and its **stored** page
  accounting and throughput. The counters are stored rather than derived because
  ``wave status`` and the dashboard must be constant-work reads; aggregating
  ``batch_checkpoint`` on every poll is exactly the query archive scale cannot
  afford (O-4 AC-O4-8).
* ``wave_blobs`` — the blobs enrolled in a wave, with per-blob page counts, so a
  wave reports its size before a single page is processed.
* ``batch_runs.wave_id`` — **nullable**. A run started without a wave stays a
  perfectly valid run (AC-O4-9); waves are a layer over runs, not a precondition.

Safe on an existing deployment: this only CREATEs a table pair and ADDs one
nullable column. No existing row is rewritten, nothing is backfilled, and no lock
is taken on live batch data.

Numbering note: this is ``0008`` and chains to ``0007`` (the S-3/S-4 ``audit_log``
revision), not to ``0003``. The O-4 story text predates ``audit_log`` landing, and
both were renumbered onto the mainline chain (head ``0006``) when the R-1/O-4 branch
merged into a ``dev`` that had independently added ``0004``–``0006``: two branches
had each numbered from ``0003``, which alembic reports as multiple heads.
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '0008'
down_revision: Union[str, Sequence[str], None] = '0007'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Create the wave tables and attach runs to waves."""
    op.create_table(
        'waves',
        sa.Column('wave_id', sa.String(), nullable=False),
        sa.Column('name', sa.String(), nullable=False),
        # queued | processing | review | packaged | archived
        sa.Column('status', sa.String(), nullable=False),
        sa.Column('source_dir', sa.String(), nullable=True),
        sa.Column('created_by', sa.String(), nullable=True),
        # ISO-8601 strings, matching the batch/auth convention: the same metadata
        # then behaves identically on SQLite and PostgreSQL.
        sa.Column('created_at', sa.String(), nullable=True),
        sa.Column('started_at', sa.String(), nullable=True),
        sa.Column('completed_at', sa.String(), nullable=True),
        sa.Column('archived_at', sa.String(), nullable=True),
        # Stored page accounting (AC-O4-3). Invariant:
        #   pages_total == pages_done + pages_in_review + pages_quarantined
        #                  + pages_remaining
        sa.Column('pages_total', sa.Integer(), nullable=False, server_default='0'),
        sa.Column('pages_done', sa.Integer(), nullable=False, server_default='0'),
        sa.Column('pages_in_review', sa.Integer(), nullable=False, server_default='0'),
        # O-5 forward-compat: counts batch_checkpoint rows in 'error' today, which is
        # exactly the page set O-5 formalizes into batch_quarantine. Neither this
        # column nor the invariant changes when O-5 lands.
        sa.Column('pages_quarantined', sa.Integer(), nullable=False, server_default='0'),
        sa.Column('pages_packaged', sa.Integer(), nullable=False, server_default='0'),
        # Stored throughput (AC-O4-4).
        sa.Column('elapsed_seconds', sa.Float(), nullable=True),
        sa.Column('pages_per_hour', sa.Float(), nullable=True),
        sa.Column('archived_bytes', sa.Integer(), nullable=False, server_default='0'),
        sa.PrimaryKeyConstraint('wave_id'),
    )
    op.create_index('idx_waves_status', 'waves', ['status'])

    op.create_table(
        'wave_blobs',
        sa.Column('wave_id', sa.String(), nullable=False),
        sa.Column('source_file_id', sa.String(), nullable=False),
        sa.Column('source_file_name', sa.String(), nullable=False),
        sa.Column('source_file_path', sa.String(), nullable=False),
        sa.Column('page_count', sa.Integer(), nullable=False, server_default='0'),
        sa.Column('status', sa.String(), nullable=False, server_default='pending'),
        # Composite PK: a blob is enrolled in a wave at most once, and the
        # content-addressed source_file_id makes that idempotent across re-scans.
        sa.PrimaryKeyConstraint('wave_id', 'source_file_id'),
    )
    op.create_index('idx_wave_blobs_wave', 'wave_blobs', ['wave_id'])

    # Nullable: existing runs keep working and simply have no wave (AC-O4-9).
    op.add_column('batch_runs', sa.Column('wave_id', sa.String(), nullable=True))
    op.create_index('idx_batch_runs_wave', 'batch_runs', ['wave_id'])


def downgrade() -> None:
    """Drop the wave tables and the runs column (reverses :func:`upgrade` exactly)."""
    op.drop_index('idx_batch_runs_wave', table_name='batch_runs')
    op.drop_column('batch_runs', 'wave_id')
    op.drop_index('idx_wave_blobs_wave', table_name='wave_blobs')
    op.drop_table('wave_blobs')
    op.drop_index('idx_waves_status', table_name='waves')
    op.drop_table('waves')
