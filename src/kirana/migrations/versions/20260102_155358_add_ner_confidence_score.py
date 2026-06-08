"""Add NER confidence score and entity type index.

Revision ID: 20260102_155358
Revises: 20240101_0001
Create Date: 2026-01-02 15:53:58.000000
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '20260102_155358'
down_revision: Union[str, None] = '20240101_0001'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # Add confidence_score column to named_entity_mentions table
    op.add_column(
        'named_entity_mentions',
        sa.Column('confidence_score', sa.Float(), nullable=True)
    )

    # Add index on entity_type for faster filtering
    op.create_index(
        'ix_named_entity_mentions_entity_type',
        'named_entity_mentions',
        ['entity_type'],
        unique=False
    )


def downgrade() -> None:
    # Drop index
    op.drop_index('ix_named_entity_mentions_entity_type', table_name='named_entity_mentions')

    # Drop column
    op.drop_column('named_entity_mentions', 'confidence_score')







