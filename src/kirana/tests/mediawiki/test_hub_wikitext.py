# src/kirana/tests/mediawiki/test_hub_wikitext.py
from kirana.mediawiki.hub_wikitext import HubMainPagePayload, hub_main_page_wikitext


def test_hub_main_page_wikitext_contains_blocks() -> None:
    p = HubMainPagePayload(
        welcome_plain="Добро пожаловать в тестовую вики.",
        spotlight_wiki_title="Герой",
        spotlight_blurb_plain="Кратко о герое.",
        dyk_lines_wikitext=["* [[Другой]] — второй персонаж."],
        navigation_category_items=[("Персонажи", "Персонажи")],
        include_recent_changes_link=True,
        include_spoiler_notice=True,
    )
    wt = hub_main_page_wikitext(p)
    assert "kirana-hub-notice" in wt
    assert "== Добро пожаловать ==" in wt
    assert "<nowiki>" in wt
    assert "== В центре внимания ==" in wt
    assert "[[Герой]]" in wt
    assert "== Знаете ли" in wt
    assert "Special:Random" in wt
    assert "== Навигация ==" in wt
    assert "Category:Персонажи" in wt
    assert "RecentChanges" in wt


def test_hub_minimal_welcome_only() -> None:
    p = HubMainPagePayload(
        welcome_plain="Только приветствие.",
        include_spoiler_notice=False,
        include_recent_changes_link=False,
    )
    wt = hub_main_page_wikitext(p)
    assert "Добро пожаловать" in wt
    assert "В центре внимания" not in wt
