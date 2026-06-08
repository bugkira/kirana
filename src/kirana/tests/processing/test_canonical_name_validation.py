# src/kirana/tests/processing/test_canonical_name_validation.py

from __future__ import annotations

from kirana.processing.canonical_name_validation import (
    looks_like_machine_canonical,
    pick_best_canonical_surface,
    sanitize_entity_canonical_fields,
)


def test_machine_id_detection() -> None:
    assert looks_like_machine_canonical("Drake")
    assert looks_like_machine_canonical("Граф_Василевский_1")
    assert looks_like_machine_canonical("Pykh")
    assert not looks_like_machine_canonical("Граф Василевский")
    assert not looks_like_machine_canonical("Дрейк")


def test_sanitize_replaces_latin_with_cyrillic() -> None:
    canon, fm, aliases = sanitize_entity_canonical_fields(
        "Drake",
        "Дрейк",
        ["Дрейк"],
    )
    assert canon == "Дрейк"
    assert "Drake" in aliases


def test_sanitize_snake_case_suffix() -> None:
    canon, _fm, aliases = sanitize_entity_canonical_fields(
        "Граф_Василевский_1",
        "Граф",
        ["Граф", "василиск"],
    )
    assert not looks_like_machine_canonical(canon)
    assert "Граф_Василевский_1" in aliases


def test_pick_best_prefers_full_name() -> None:
    best = pick_best_canonical_surface(["граф", "Граф Василевский", "Graf"])
    assert best == "Граф Василевский"
