"""Expand alembic_version.version_num for long revision IDs.

Revision ID: 20260103_999999
Revises: 20260103_193426
Create Date: 2026-01-03
"""
from typing import Sequence, Union

from alembic import op

revision: str = "20260103_999999"
down_revision: Union[str, None] = "20260103_193426"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute(
        "ALTER TABLE alembic_version ALTER COLUMN version_num TYPE VARCHAR(128)"
    )


def downgrade() -> None:
    op.execute(
        "ALTER TABLE alembic_version ALTER COLUMN version_num TYPE VARCHAR(32)"
    )
