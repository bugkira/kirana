# src/kirana/fandom_wiki/__init__.py
"""Схемы данных для книжной фандом-вики и снапшот документа для будущего пайплайна."""

from __future__ import annotations

from typing import Any

from kirana.fandom_wiki.document_snapshot import (
    SnapshotLoaderDeps,
    load_document_wiki_snapshot,
)
from kirana.fandom_wiki.document_snapshot_models import (
    DocumentWikiSnapshot,
    SnapshotChunkWithMentions,
    SnapshotEntityBrief,
    SnapshotMentionView,
)
from kirana.fandom_wiki.llm_schemas import FANDOM_WIKI_LLM_SCHEMA_VERSION
from kirana.fandom_wiki.schemas import (
    FANDOM_WIKI_SCHEMA_VERSION,
    ArticleSectionNode,
    CharacterInfoboxDraft,
    FandomCharacterArticleDraft,
    InfoboxGroup,
    InfoboxGroupKind,
    InfoboxRow,
    SectionIntent,
    SourcedClaim,
)

__all__ = [
    "FANDOM_WIKI_LLM_SCHEMA_VERSION",
    "FANDOM_WIKI_SCHEMA_VERSION",
    "FandomWikiPipelineDeps",
    "ArticleSectionNode",
    "CharacterInfoboxDraft",
    "DocumentWikiSnapshot",
    "FandomCharacterArticleDraft",
    "InfoboxGroup",
    "InfoboxGroupKind",
    "InfoboxRow",
    "SectionIntent",
    "SnapshotChunkWithMentions",
    "SnapshotEntityBrief",
    "SnapshotLoaderDeps",
    "SnapshotMentionView",
    "SourcedClaim",
    "load_document_wiki_snapshot",
    "resolve_prompt_profile",
    "run_fandom_wiki_for_document",
    "run_fandom_wiki_for_document_with_clients",
    "WikiPromptProfile",
]


def __getattr__(name: str) -> Any:
    """Ленивая загрузка: pipeline тянет mediawiki → избегаем циклических импортов при старте пакета."""
    if name in ("FandomWikiPipelineDeps", "run_fandom_wiki_for_document", "run_fandom_wiki_for_document_with_clients"):
        from kirana.fandom_wiki import pipeline as _pipeline

        return getattr(_pipeline, name)
    if name == "resolve_prompt_profile":
        from kirana.fandom_wiki.prompt_profile import resolve_prompt_profile

        return resolve_prompt_profile
    if name == "WikiPromptProfile":
        from kirana.fandom_wiki.prompt_profile import WikiPromptProfile

        return WikiPromptProfile
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)
