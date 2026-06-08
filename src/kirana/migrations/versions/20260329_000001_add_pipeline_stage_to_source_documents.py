"""Add pipeline_stage to source_documents.

Revision ID: 20260329_000001
Revises: 20260302_000001
Create Date: 2026-03-29
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "20260329_000001"
down_revision: Union[str, None] = "20260302_000001"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "source_documents",
        sa.Column("pipeline_stage", sa.String(length=64), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("source_documents", "pipeline_stage")
