"""Add wiki_generation atoms, merged, articles tables.

Revision ID: 20260330_000001
Revises: 20260329_000001
Create Date: 2026-03-30
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB, UUID

revision: str = "20260330_000001"
down_revision: Union[str, None] = "20260329_000001"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "wiki_generation_atoms",
        sa.Column("atom_id", UUID(as_uuid=True), nullable=False),
        sa.Column("processed_doc_id", UUID(as_uuid=True), nullable=False),
        sa.Column("chunk_id", UUID(as_uuid=True), nullable=False),
        sa.Column("payload", JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()")),
        sa.ForeignKeyConstraint(["chunk_id"], ["chunks.chunk_id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(
            ["processed_doc_id"],
            ["processed_documents.processed_doc_id"],
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("atom_id"),
    )
    op.create_index(
        "ix_wiki_generation_atoms_processed_doc_id",
        "wiki_generation_atoms",
        ["processed_doc_id"],
    )
    op.create_index(
        "ix_wiki_generation_atoms_chunk_id",
        "wiki_generation_atoms",
        ["chunk_id"],
    )

    op.create_table(
        "wiki_generation_merged",
        sa.Column("processed_doc_id", UUID(as_uuid=True), nullable=False),
        sa.Column("entity_id", UUID(as_uuid=True), nullable=False),
        sa.Column("payload", JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.text("now()")),
        sa.ForeignKeyConstraint(
            ["processed_doc_id"],
            ["processed_documents.processed_doc_id"],
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(["entity_id"], ["entities.entity_id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("processed_doc_id", "entity_id"),
    )

    op.create_table(
        "wiki_generation_articles",
        sa.Column("processed_doc_id", UUID(as_uuid=True), nullable=False),
        sa.Column("entity_id", UUID(as_uuid=True), nullable=False),
        sa.Column("markdown", sa.Text(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.text("now()")),
        sa.ForeignKeyConstraint(
            ["processed_doc_id"],
            ["processed_documents.processed_doc_id"],
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(["entity_id"], ["entities.entity_id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("processed_doc_id", "entity_id"),
    )


def downgrade() -> None:
    op.drop_table("wiki_generation_articles")
    op.drop_table("wiki_generation_merged")
    op.drop_index("ix_wiki_generation_atoms_chunk_id", table_name="wiki_generation_atoms")
    op.drop_index("ix_wiki_generation_atoms_processed_doc_id", table_name="wiki_generation_atoms")
    op.drop_table("wiki_generation_atoms")
