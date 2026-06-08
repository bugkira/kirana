"""Add document glossary runs and entries.

Revision ID: 20260403_000001
Revises: 20260402_000002
Create Date: 2026-04-03
"""

# pylint: skip-file

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = "20260403_000001"
down_revision: Union[str, None] = "20260402_000002"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "document_glossary_runs",
        sa.Column("glossary_run_id", sa.Uuid(), nullable=False),
        sa.Column("processed_doc_id", sa.Uuid(), nullable=False),
        sa.Column("source_id", sa.Uuid(), nullable=True),
        sa.Column("params", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("cold_schema", sa.String(length=64), nullable=True),
        sa.Column("llm_schema", sa.String(length=64), nullable=True),
        sa.Column("model_id", sa.String(length=256), nullable=True),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("error", sa.Text(), nullable=True),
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
        sa.ForeignKeyConstraint(
            ["source_id"],
            ["source_documents.source_id"],
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("glossary_run_id"),
    )
    op.create_index(
        "ix_document_glossary_runs_processed_doc_id",
        "document_glossary_runs",
        ["processed_doc_id"],
        unique=False,
    )

    op.create_table(
        "document_glossary_entries",
        sa.Column("entry_id", sa.Uuid(), nullable=False),
        sa.Column("glossary_run_id", sa.Uuid(), nullable=False),
        sa.Column("processed_doc_id", sa.Uuid(), nullable=False),
        sa.Column("norm_key", sa.Text(), nullable=False),
        sa.Column("classification", sa.String(length=32), nullable=False),
        sa.Column("headword_display", sa.Text(), nullable=False),
        sa.Column("definition", sa.Text(), nullable=False),
        sa.Column("morphology", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column(
            "examples",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default=sa.text("'[]'::jsonb"),
        ),
        sa.Column("surface_forms", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("provenance", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()")),
        sa.ForeignKeyConstraint(
            ["glossary_run_id"],
            ["document_glossary_runs.glossary_run_id"],
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["processed_doc_id"],
            ["processed_documents.processed_doc_id"],
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("entry_id"),
        sa.UniqueConstraint("glossary_run_id", "norm_key", name="uq_glossary_entry_run_norm"),
    )
    op.create_index(
        "ix_document_glossary_entries_processed_doc_id",
        "document_glossary_entries",
        ["processed_doc_id"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_document_glossary_entries_processed_doc_id", table_name="document_glossary_entries")
    op.drop_table("document_glossary_entries")
    op.drop_index("ix_document_glossary_runs_processed_doc_id", table_name="document_glossary_runs")
    op.drop_table("document_glossary_runs")
