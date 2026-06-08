"""Drop wiki_generation atoms, merged, articles tables.

Revision ID: 20260401_000001
Revises: 20260330_000001
Create Date: 2026-04-01
"""

from typing import Sequence, Union

from alembic import op

revision: str = "20260401_000001"
down_revision: Union[str, None] = "20260330_000001"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.drop_table("wiki_generation_articles")
    op.drop_table("wiki_generation_merged")
    op.drop_index("ix_wiki_generation_atoms_chunk_id", table_name="wiki_generation_atoms")
    op.drop_index("ix_wiki_generation_atoms_processed_doc_id", table_name="wiki_generation_atoms")
    op.drop_table("wiki_generation_atoms")


def downgrade() -> None:
    raise NotImplementedError(
        "wiki_generation_* tables removed; restore from migration 20260330_000001 if needed",
    )
