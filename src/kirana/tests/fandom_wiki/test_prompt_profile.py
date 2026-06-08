# src/kirana/tests/fandom_wiki/test_prompt_profile.py
"""Профиль промптов Phase A/B/C: encyclopedia vs narrative."""

from __future__ import annotations

from kirana.fandom_wiki.llm.prompts import system_prompts_for_profile
from kirana.fandom_wiki.prompt_profile import resolve_prompt_profile


def test_resolve_explicit_overrides_format() -> None:
    assert (
        resolve_prompt_profile(
            processed_format="fb2",
            explicit_setting="encyclopedia",
            narrative_formats=["fb2"],
        )
        == "encyclopedia"
    )
    assert (
        resolve_prompt_profile(
            processed_format="html",
            explicit_setting="narrative",
            narrative_formats=["fb2"],
        )
        == "narrative"
    )


def test_resolve_auto_narrative_by_format() -> None:
    assert (
        resolve_prompt_profile(
            processed_format="fb2",
            explicit_setting=None,
            narrative_formats=["fb2", "txt"],
        )
        == "narrative"
    )
    assert (
        resolve_prompt_profile(
            processed_format="TXT",
            explicit_setting=None,
            narrative_formats=["fb2", "txt"],
        )
        == "narrative"
    )


def test_resolve_auto_encyclopedia_default() -> None:
    assert (
        resolve_prompt_profile(
            processed_format="html",
            explicit_setting=None,
            narrative_formats=["fb2"],
        )
        == "encyclopedia"
    )
    assert (
        resolve_prompt_profile(
            processed_format=None,
            explicit_setting=None,
            narrative_formats=["fb2"],
        )
        == "encyclopedia"
    )


def test_system_prompts_narrative_differs_from_encyclopedia() -> None:
    enc = system_prompts_for_profile("encyclopedia")
    nar = system_prompts_for_profile("narrative")
    assert "энциклопедической статьи" in enc.phase_a
    assert "художественного фрагмента" in nar.phase_a
    assert "вики-статьи" in enc.phase_c
    assert "карточки персонажа" in nar.phase_c
