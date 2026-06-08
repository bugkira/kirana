"""Add document_global_entity_catalogs for coref catalog audit snapshots.

Revision ID: 20260403_000002
Revises: 20260403_000001
Create Date: 2026-04-03
"""

# pylint: skip-file
# ruff: noqa: INP001

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "20260403_000002"
down_revision: str | None = "20260403_000001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "document_global_entity_catalogs",
        sa.Column("processed_doc_id", sa.Uuid(), nullable=False),
        sa.Column("schema_version", sa.String(length=32), nullable=False),
        sa.Column("model_id", sa.String(length=256), nullable=True),
        sa.Column("raw_ner_stats", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("llm_catalog_response", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("pre_merge_entities", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("merged_entities", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()")),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
        ),
        sa.ForeignKeyConstraint(
            ["processed_doc_id"],
            ["processed_documents.processed_doc_id"],
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("processed_doc_id"),
    )


def downgrade() -> None:
    op.drop_table("document_global_entity_catalogs")
