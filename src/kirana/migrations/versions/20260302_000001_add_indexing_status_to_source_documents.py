"""Add indexing_status, indexing_error, indexing_updated_at to
source_documents.

Revision ID: 20260302_000001
Revises: 20260225_000001
Create Date: 2026-03-02
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "20260302_000001"
down_revision: Union[str, None] = "20260225_000001"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "source_documents",
        sa.Column("indexing_status", sa.String(length=50), nullable=True),
    )
    op.add_column(
        "source_documents",
        sa.Column("indexing_error", sa.Text(), nullable=True),
    )
    op.add_column(
        "source_documents",
        sa.Column(
            "indexing_updated_at",
            sa.DateTime(timezone=True),
            nullable=True,
        ),
    )
    # Mark existing rows as completed (legacy documents)
    op.execute(
        sa.text(
            "UPDATE source_documents SET indexing_status = 'completed' "
            "WHERE indexing_status IS NULL"
        )
    )


def downgrade() -> None:
    op.drop_column("source_documents", "indexing_updated_at")
    op.drop_column("source_documents", "indexing_error")
    op.drop_column("source_documents", "indexing_status")
