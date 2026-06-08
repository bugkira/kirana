"""Add document_ontologies and document_ontology_entity_schemas.

Revision ID: 20260522_000001
Revises: 20260403_000002
Create Date: 2026-05-22
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB, UUID

revision: str = "20260522_000001"
down_revision: str | None = "20260403_000002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "document_ontology_entity_schemas",
        sa.Column("processed_doc_id", UUID(as_uuid=True), nullable=False),
        sa.Column("entity_id", UUID(as_uuid=True), nullable=False),
        sa.Column("schema_version", sa.String(length=32), nullable=False),
        sa.Column("model_id", sa.String(length=256), nullable=False),
        sa.Column("payload", JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False, server_default="ok"),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()")),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.text("now()")),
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
        "document_ontologies",
        sa.Column("processed_doc_id", UUID(as_uuid=True), nullable=False),
        sa.Column("schema_version", sa.String(length=32), nullable=False),
        sa.Column("model_id_o0", sa.String(length=256), nullable=False),
        sa.Column("model_id_o1", sa.String(length=256), nullable=True),
        sa.Column("payload", JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()")),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.text("now()")),
        sa.ForeignKeyConstraint(
            ["processed_doc_id"],
            ["processed_documents.processed_doc_id"],
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("processed_doc_id"),
    )


def downgrade() -> None:
    op.drop_table("document_ontologies")
    op.drop_table("document_ontology_entity_schemas")
