"""Add coreference resolution: entities table and entity_id in named_entity_mentions

Revision ID: 20260117_000001_add_coreference_entities
Revises: 20260103_193426
Create Date: 2026-01-17

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


# revision identifiers, used by Alembic.
revision: str = '20260117_000001_add_coreference_entities'
down_revision: Union[str, None] = "20260103_999999"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # Create entities table
    op.create_table(
        'entities',
        sa.Column('entity_id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('processed_doc_id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('canonical_name', sa.Text(), nullable=False),
        sa.Column('entity_type', sa.String(length=50), nullable=False),
        sa.Column('first_mention_chunk_id', postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column('first_mention_text', sa.Text(), nullable=False),
        sa.Column('aliases', postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.ForeignKeyConstraint(
            ['processed_doc_id'],
            ['processed_documents.processed_doc_id'],
            ondelete='CASCADE'
        ),
        sa.ForeignKeyConstraint(
            ['first_mention_chunk_id'],
            ['chunks.chunk_id'],
            ondelete='SET NULL'
        ),
        sa.PrimaryKeyConstraint('entity_id')
    )

    # Create indexes for entities table
    op.create_index(
        op.f('ix_entities_processed_doc_id'),
        'entities',
        ['processed_doc_id'],
        unique=False
    )
    op.create_index(
        op.f('ix_entities_canonical_name'),
        'entities',
        ['canonical_name'],
        unique=False
    )
    op.create_index(
        op.f('ix_entities_entity_type'),
        'entities',
        ['entity_type'],
        unique=False
    )

    # Add entity_id column to named_entity_mentions
    op.add_column(
        'named_entity_mentions',
        sa.Column('entity_id', postgresql.UUID(as_uuid=True), nullable=True)
    )

    # Create foreign key constraint
    op.create_foreign_key(
        'fk_named_entity_mentions_entity_id',
        'named_entity_mentions',
        'entities',
        ['entity_id'],
        ['entity_id'],
        ondelete='SET NULL'
    )

    # Create index on entity_id
    op.create_index(
        op.f('ix_named_entity_mentions_entity_id'),
        'named_entity_mentions',
        ['entity_id'],
        unique=False
    )


def downgrade() -> None:
    # Drop index on entity_id in named_entity_mentions
    op.drop_index(
        op.f('ix_named_entity_mentions_entity_id'),
        table_name='named_entity_mentions'
    )

    # Drop foreign key constraint
    op.drop_constraint(
        'fk_named_entity_mentions_entity_id',
        'named_entity_mentions',
        type_='foreignkey'
    )

    # Drop entity_id column from named_entity_mentions
    op.drop_column('named_entity_mentions', 'entity_id')

    # Drop indexes from entities table
    op.drop_index(op.f('ix_entities_entity_type'), table_name='entities')
    op.drop_index(op.f('ix_entities_canonical_name'), table_name='entities')
    op.drop_index(op.f('ix_entities_processed_doc_id'), table_name='entities')

    # Drop entities table
    op.drop_table('entities')
