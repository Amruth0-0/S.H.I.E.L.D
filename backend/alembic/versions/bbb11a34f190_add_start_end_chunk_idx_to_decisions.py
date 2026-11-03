"""add_start_end_chunk_idx_to_decisions

Revision ID: bbb11a34f190
Revises: 167d82fff752
Create Date: 2026-10-07

Adds ``start_chunk_idx`` / ``end_chunk_idx`` to the decisions table so the
model introduced in ddd3e3d is actually represented in the migrated schema.
No ``duration_ms`` column exists on the model — verified via
``git grep duration_ms`` and ``git show ddd3e3d -- backend/models/tables.py`` —
so there is nothing to migrate for it.
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'bbb11a34f190'
down_revision: Union[str, Sequence[str], None] = '167d82fff752'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column(
        'decisions',
        sa.Column('start_chunk_idx', sa.Integer(), server_default=sa.text('0'), nullable=False),
    )
    op.add_column(
        'decisions',
        sa.Column('end_chunk_idx', sa.Integer(), server_default=sa.text('0'), nullable=False),
    )


def downgrade() -> None:
    """Downgrade schema."""
    with op.batch_alter_table('decisions') as batch_op:
        batch_op.drop_column('end_chunk_idx')
        batch_op.drop_column('start_chunk_idx')
