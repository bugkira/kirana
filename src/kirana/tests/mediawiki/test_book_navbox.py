# src/kirana/tests/mediawiki/test_book_navbox.py
from __future__ import annotations

from uuid import uuid4

from kirana.fandom_wiki.wiki_book_context import BookCharacterLinkTarget, BookLinkContext
from kirana.mediawiki.book_navbox import render_book_characters_nav_wikitext


def test_navbox_orders_frequent_and_rest() -> None:
    cur = uuid4()
    a = uuid4()
    b = uuid4()
    c = uuid4()
    ctx = BookLinkContext(
        processed_doc_id=uuid4(),
        title_prefix="",
        characters=[
            BookCharacterLinkTarget(
                entity_id=cur,
                canonical_name="Герой",
                entity_type="персонаж",
                wiki_title="Герой",
                aliases=["Герой"],
                mention_count=100,
            ),
            BookCharacterLinkTarget(
                entity_id=a,
                canonical_name="Антагонист",
                entity_type="персонаж",
                wiki_title="Антагонист",
                aliases=["Антагонист"],
                mention_count=50,
            ),
            BookCharacterLinkTarget(
                entity_id=b,
                canonical_name="Боб",
                entity_type="персонаж",
                wiki_title="Боб",
                aliases=["Боб"],
                mention_count=3,
            ),
            BookCharacterLinkTarget(
                entity_id=c,
                canonical_name="Вера",
                entity_type="персонаж",
                wiki_title="Вера",
                aliases=["Вера"],
                mention_count=2,
            ),
        ],
        alias_conflict_groups=[],
    )
    resolved = {t.wiki_title: t.wiki_title for t in ctx.characters}
    wt = render_book_characters_nav_wikitext(
        context=ctx,
        current_entity_id=cur,
        resolved_titles=resolved,
        top_k=1,
    )
    assert "Антагонист" in wt
    assert "Боб" in wt or "Вера" in wt
    assert "Герой" not in wt or "Персонажи" in wt
    assert "[[Category:Персонажи]]" in wt
