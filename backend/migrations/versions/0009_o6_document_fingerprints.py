"""O-6 — ``document_fingerprints``: cross-wave duplicate detection.

Revision ID: 0009
Revises: 0008
Create Date: 2026-07-30

One table, whose whole purpose is to answer "has this content been seen before,
anywhere?" — across runs, across waves, and long after the earlier wave's bulk
artifacts have been archived away.

Two fingerprints per page, because the same document arrives twice in two different
ways and only one of them is a byte match:

* ``content_hash`` — SHA-256 of the page's NORMALIZED TEXT (not of the file bytes: a
  byte-identical redelivery is already collapsed by F-3 idempotency). This is what
  catches the same document arriving as a *different file* — re-exported or
  re-assembled into another PDF.
* ``near_hash`` — a 64-bit SimHash of the same normalized text, so a **re-scan** of
  the same physical page (a different byte stream in every pixel, and different OCR
  noise) is still recognised as the same document. Nullable: a page with too little
  text to fingerprint gets exact matching only, rather than a fingerprint that would
  collide with every other near-blank page.

**The two indexes are the feature, not a tuning detail** (AC-O6-9). Duplicate
detection runs on every page, so a scan is not merely a slow implementation — it is
an O(N²) ingest. ``idx_document_fingerprints_content`` serves exact matching;
``idx_document_fingerprints_bucket`` serves near matching, which is why
``near_bucket`` (the fingerprint's leading bits) is a stored, indexed column rather
than something computed at query time: a computed prefix cannot be indexed for
equality, so the lookup would degrade to the scan the story forbids. Both are
composite with ``wave_id`` so ``scope: wave`` filters on the index too, instead of
fetching every global match and discarding most of it.

``page_id`` is the primary key — the content-addressed ``<source_file_id>#p<n>`` —
so re-processing a page (a resume, a quarantine retry) upserts its single row instead
of recording a second instance (AC-O6-1). Without that key a resumed run would detect
every reprocessed page as a duplicate of itself.

Safe on an existing deployment: this only CREATEs one table. No existing row is
rewritten, nothing is backfilled, and no lock is taken on live batch data. A
deployment that never enables ``settings.duplicates`` simply leaves it empty.
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '0009'
down_revision: Union[str, Sequence[str], None] = '0008'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Create the cross-wave fingerprint table and its two lookup indexes."""
    op.create_table(
        'document_fingerprints',
        # The content-addressed page identity — see the module docstring for why this
        # is the PK and not a surrogate id.
        sa.Column('page_id', sa.String(), nullable=False),
        sa.Column('content_hash', sa.String(), nullable=False),
        # BigInteger: a 64-bit SimHash does not fit a 32-bit INTEGER on PostgreSQL.
        sa.Column('near_hash', sa.BigInteger(), nullable=True),
        sa.Column('near_bucket', sa.Integer(), nullable=True),
        # --- provenance, so a match is RESOLVABLE and not merely detected (AC-O6-5).
        # Nullable throughout: detection works for a wave-less run, and the sequential
        # `docsort run` path has neither a run nor a wave.
        sa.Column('document_instance_id', sa.String(), nullable=True),
        sa.Column('wave_id', sa.String(), nullable=True),
        sa.Column('run_id', sa.String(), nullable=True),
        sa.Column('source_file_id', sa.String(), nullable=False),
        sa.Column('source_file_name', sa.String(), nullable=True),
        sa.Column('source_page_number', sa.Integer(), nullable=False),
        # ISO-8601 string, matching the batch/auth convention so the same metadata
        # behaves identically on SQLite and PostgreSQL.
        sa.Column('first_seen_at', sa.String(), nullable=True),
        # Set when the owning wave is packaged, so a later duplicate can tell the
        # reviewer the original actually shipped, and where.
        sa.Column(
            'packaged', sa.Boolean(), nullable=False, server_default=sa.false()
        ),
        sa.Column('package_path', sa.String(), nullable=True),
        sa.PrimaryKeyConstraint('page_id'),
    )
    op.create_index(
        'idx_document_fingerprints_content',
        'document_fingerprints',
        ['content_hash', 'wave_id'],
    )
    op.create_index(
        'idx_document_fingerprints_bucket',
        'document_fingerprints',
        ['near_bucket', 'wave_id'],
    )


def downgrade() -> None:
    """Drop the fingerprint table and its indexes.

    Fully reversible: the table is pure derived data — every fingerprint can be
    recomputed from the pages themselves — so dropping it loses detection history but
    no source-of-truth record. Page records keep their own
    ``duplicate_of_page_id`` links independently.
    """
    op.drop_index('idx_document_fingerprints_bucket', table_name='document_fingerprints')
    op.drop_index('idx_document_fingerprints_content', table_name='document_fingerprints')
    op.drop_table('document_fingerprints')
