"""Add titles to entities.

Revision ID: 20260402_000002
Revises: 20260402_000001
Create Date: 2026-04-02
"""

# pylint: skip-file

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


# revision identifiers, used by Alembic.
revision: str = "20260402_000002"
down_revision: Union[str, None] = "20260402_000001"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "entities",
        sa.Column("titles", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
    )
    op.create_index(op.f("ix_entities_titles"), "entities", ["titles"], unique=False)


def downgrade() -> None:
    op.drop_index(op.f("ix_entities_titles"), table_name="entities")
    op.drop_column("entities", "titles")

