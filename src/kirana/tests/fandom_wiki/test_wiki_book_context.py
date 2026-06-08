# src/kirana/tests/fandom_wiki/test_wiki_book_context.py
from __future__ import annotations

from uuid import uuid4

from kirana.fandom_wiki.wiki_book_context import (
    BookCharacterLinkTarget,
    BookLinkContext,
    _build_conflict_groups,
)


def test_build_conflict_groups_two_ivans() -> None:
    e1, e2 = uuid4(), uuid4()
    targets = [
        BookCharacterLinkTarget(
            entity_id=e1,
            canonical_name="Иван Петрович",
            entity_type="персонаж",
            wiki_title="Иван_Петрович",
            aliases=["Иван Петрович", "Иван"],
        ),
        BookCharacterLinkTarget(
            entity_id=e2,
            canonical_name="Иван Сидоров",
            entity_type="персонаж",
            wiki_title="Иван_Сидоров",
            aliases=["Иван Сидоров", "Иван"],
        ),
    ]
    groups = _build_conflict_groups(targets)
    assert len(groups) >= 1
    flat = {e1, e2}
    assert any(flat <= set(g) for g in groups)
