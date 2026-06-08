"""Add fandom_wiki chunk extractions, entity merged claims, entity drafts.

Revision ID: 20260402_000001
Revises: 20260401_000001
Create Date: 2026-04-02
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB, UUID

revision: str = "20260402_000001"
down_revision: Union[str, None] = "20260401_000001"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "fandom_wiki_chunk_extractions",
        sa.Column("processed_doc_id", UUID(as_uuid=True), nullable=False),
        sa.Column("chunk_id", UUID(as_uuid=True), nullable=False),
        sa.Column("schema_version", sa.String(length=32), nullable=False),
        sa.Column("model_id", sa.String(length=256), nullable=False),
        sa.Column("payload", JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("error", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()")),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
        ),
        sa.ForeignKeyConstraint(
            ["chunk_id"],
            ["chunks.chunk_id"],
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["processed_doc_id"],
            ["processed_documents.processed_doc_id"],
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("processed_doc_id", "chunk_id"),
    )
    op.create_index(
        "ix_fandom_wiki_chunk_extractions_status",
        "fandom_wiki_chunk_extractions",
        ["processed_doc_id", "status"],
    )

    op.create_table(
        "fandom_wiki_entity_merged",
        sa.Column("processed_doc_id", UUID(as_uuid=True), nullable=False),
        sa.Column("entity_id", UUID(as_uuid=True), nullable=False),
        sa.Column("schema_version", sa.String(length=32), nullable=False),
        sa.Column("model_id", sa.String(length=256), nullable=False),
        sa.Column("payload", JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()")),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
        ),
        sa.ForeignKeyConstraint(
            ["entity_id"],
            ["entities.entity_id"],
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["processed_doc_id"],
            ["processed_documents.processed_doc_id"],
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("processed_doc_id", "entity_id"),
    )

    op.create_table(
        "fandom_wiki_entity_drafts",
        sa.Column("processed_doc_id", UUID(as_uuid=True), nullable=False),
        sa.Column("entity_id", UUID(as_uuid=True), nullable=False),
        sa.Column("schema_version", sa.String(length=32), nullable=False),
        sa.Column("model_id", sa.String(length=256), nullable=False),
        sa.Column("payload", JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()")),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
        ),
        sa.ForeignKeyConstraint(
            ["entity_id"],
            ["entities.entity_id"],
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["processed_doc_id"],
            ["processed_documents.processed_doc_id"],
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("processed_doc_id", "entity_id"),
    )


def downgrade() -> None:
    op.drop_table("fandom_wiki_entity_drafts")
    op.drop_table("fandom_wiki_entity_merged")
    op.drop_index(
        "ix_fandom_wiki_chunk_extractions_status",
        table_name="fandom_wiki_chunk_extractions",
    )
    op.drop_table("fandom_wiki_chunk_extractions")
