"""Add NER entity categories table.

Revision ID: 20260103_0001
Revises: 20260102_155358
Create Date: 2026-01-03 00:01:00.000000
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


# revision identifiers, used by Alembic.
revision: str = '20260103_0001'
down_revision: Union[str, None] = '20260102_155358'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # Create ner_entity_categories table
    op.create_table(
        'ner_entity_categories',
        sa.Column('category_id', postgresql.UUID(as_uuid=True), primary_key=True, server_default=sa.text('gen_random_uuid()')),
        sa.Column('category_name', sa.String(length=100), nullable=False),
        sa.Column('description', sa.Text(), nullable=True),
        sa.Column('is_active', sa.Boolean(), nullable=False, server_default='true'),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.func.now(), onupdate=sa.func.now(), nullable=False),
        sa.UniqueConstraint('category_name', name='uq_ner_entity_categories_category_name'),
    )

    # Create indexes
    op.create_index(
        'idx_ner_entity_categories_name',
        'ner_entity_categories',
        ['category_name'],
        unique=False
    )
    op.create_index(
        'idx_ner_entity_categories_active',
        'ner_entity_categories',
        ['is_active'],
        unique=False
    )


def downgrade() -> None:
    # Drop indexes
    op.drop_index('idx_ner_entity_categories_active', table_name='ner_entity_categories')
    op.drop_index('idx_ner_entity_categories_name', table_name='ner_entity_categories')

    # Drop table
    op.drop_table('ner_entity_categories')

