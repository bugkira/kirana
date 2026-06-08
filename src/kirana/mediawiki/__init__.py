# src/kirana/mediawiki/__init__.py
"""Клиент MediaWiki Action API и рендер черновиков fandom_wiki в wikitext."""

# book_navbox тянет fandom_wiki → pipeline → mediawiki_publish; импортируем последним.
from kirana.mediawiki.book_navbox import render_book_characters_nav_wikitext
from kirana.mediawiki.client import MediaWikiApiClient, MediaWikiApiError, ResolvedWikiTitle
from kirana.mediawiki.geography_fundamentals_wikitext import geography_fundamentals_v0_to_wikitext
from kirana.mediawiki.hub_wikitext import HubMainPagePayload, hub_main_page_wikitext
from kirana.mediawiki.mechanics_fundamentals_wikitext import mechanics_fundamentals_v0_to_wikitext
from kirana.mediawiki.wikitext import (
    draft_infobox_to_template_invocation,
    draft_to_wikitext,
    sanitize_mediawiki_title,
)

__all__ = [
    "HubMainPagePayload",
    "MediaWikiApiClient",
    "MediaWikiApiError",
    "ResolvedWikiTitle",
    "hub_main_page_wikitext",
    "render_book_characters_nav_wikitext",
    "draft_infobox_to_template_invocation",
    "draft_to_wikitext",
    "sanitize_mediawiki_title",
    "geography_fundamentals_v0_to_wikitext",
    "mechanics_fundamentals_v0_to_wikitext",
]
