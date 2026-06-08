"""VKR multi-panel figure helpers: Russian letter labels under subplots."""

from __future__ import annotations

from typing import Any

PANEL_LETTERS = "абвгдежзийклмнопрстуфхцчшщъыьэюя"


def add_panel_label(ax: Any, letter: str) -> None:
    """Place panel label below the subplot (а), б), …)."""
    ax.text(
        0.5,
        -0.14,
        f"{letter})",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=13,
        fontweight="bold",
    )


def next_panel_letter(index: int) -> str:
    if index >= len(PANEL_LETTERS):
        msg = f"Panel index {index} exceeds available letters"
        raise IndexError(msg)
    return PANEL_LETTERS[index]
