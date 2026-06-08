"""Add entity_relations table (G4 semantic edges).

Revision ID: 20260524_000001
Revises: 20260522_000001
Create Date: 2026-05-24
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, UUID

revision: str = "20260524_000001"
down_revision: str | None = "20260522_000001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "entity_relations",
        sa.Column("relation_id", UUID(as_uuid=True), nullable=False),
        sa.Column("processed_doc_id", UUID(as_uuid=True), nullable=False),
        sa.Column("subject_entity_id", UUID(as_uuid=True), nullable=False),
        sa.Column("object_entity_id", UUID(as_uuid=True), nullable=False),
        sa.Column("predicate_text", sa.Text(), nullable=False),
        sa.Column("predicate_kind", sa.String(length=32), nullable=True),
        sa.Column("keywords", JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("evidence_chunk_ids", ARRAY(UUID(as_uuid=True)), nullable=True),
        sa.Column("weight", sa.Float(), nullable=True),
        sa.Column("confidence", sa.Float(), nullable=True),
        sa.Column("source", sa.String(length=32), nullable=False),
        sa.Column("source_ref", JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("knowledge_run_id", UUID(as_uuid=True), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["processed_doc_id"],
            ["processed_documents.processed_doc_id"],
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["subject_entity_id"],
            ["entities.entity_id"],
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["object_entity_id"],
            ["entities.entity_id"],
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("relation_id"),
        sa.CheckConstraint(
            "subject_entity_id <> object_entity_id",
            name="ck_entity_relations_distinct_endpoints",
        ),
    )
    op.create_index(
        "ix_entity_relations_doc_subject",
        "entity_relations",
        ["processed_doc_id", "subject_entity_id"],
    )
    op.create_index(
        "ix_entity_relations_doc_object",
        "entity_relations",
        ["processed_doc_id", "object_entity_id"],
    )


def downgrade() -> None:
    op.drop_index("ix_entity_relations_doc_object", table_name="entity_relations")
    op.drop_index("ix_entity_relations_doc_subject", table_name="entity_relations")
    op.drop_table("entity_relations")
