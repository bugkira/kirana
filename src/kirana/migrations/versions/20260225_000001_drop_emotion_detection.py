"""Drop emotion detection fields from chunks and structural_units.

Revision ID: 20260225_000001
Revises: 20260117_000001_add_coreference_entities
Create Date: 2026-02-25
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


# revision identifiers, used by Alembic.
revision: str = "20260225_000001"
down_revision: Union[str, None] = "20260117_000001_add_coreference_entities"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # Drop indexes
    op.drop_index("ix_structural_units_emotion_label", table_name="structural_units")
    op.drop_index("ix_chunks_emotion_label", table_name="chunks")

    # Drop columns from structural_units
    op.drop_column("structural_units", "emotion_model_name")
    op.drop_column("structural_units", "emotion_distribution")
    op.drop_column("structural_units", "emotion_confidence")
    op.drop_column("structural_units", "emotion_label")

    # Drop columns from chunks
    op.drop_column("chunks", "emotion_model_name")
    op.drop_column("chunks", "emotion_distribution")
    op.drop_column("chunks", "emotion_confidence")
    op.drop_column("chunks", "emotion_label")


def downgrade() -> None:
    # Add emotion detection fields to chunks table
    op.add_column(
        "chunks",
        sa.Column("emotion_label", sa.String(length=50), nullable=True),
    )
    op.add_column(
        "chunks",
        sa.Column("emotion_confidence", sa.Float(), nullable=True),
    )
    op.add_column(
        "chunks",
        sa.Column(
            "emotion_distribution",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=True,
        ),
    )
    op.add_column(
        "chunks",
        sa.Column("emotion_model_name", sa.String(length=100), nullable=True),
    )

    # Add emotion detection fields to structural_units table
    op.add_column(
        "structural_units",
        sa.Column("emotion_label", sa.String(length=50), nullable=True),
    )
    op.add_column(
        "structural_units",
        sa.Column("emotion_confidence", sa.Float(), nullable=True),
    )
    op.add_column(
        "structural_units",
        sa.Column(
            "emotion_distribution",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=True,
        ),
    )
    op.add_column(
        "structural_units",
        sa.Column("emotion_model_name", sa.String(length=100), nullable=True),
    )

    op.create_index(
        "ix_chunks_emotion_label",
        "chunks",
        ["emotion_label"],
        unique=False,
    )
    op.create_index(
        "ix_structural_units_emotion_label",
        "structural_units",
        ["emotion_label"],
        unique=False,
    )
