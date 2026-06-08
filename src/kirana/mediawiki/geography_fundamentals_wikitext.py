# src/kirana/mediawiki/geography_fundamentals_wikitext.py
# ruff: noqa: TCH001
"""Рендер GeographyFundamentalsV0 в wikitext для MediaWiki."""

from __future__ import annotations

import html

from kirana.world_model.geography_fundamentals import (
    GeographyEvidenceItem,
    GeographyFundamentalsV0,
    GeographyStringAxis,
)


def _p(text: str | None) -> str:
    t = (text or "").strip()
    return html.escape(t, quote=False) if t else "''(нет данных)''"


def _bullet_evidence(quote: str, epistemic_note: str | None) -> str:
    q = (quote or "").strip()
    if not q:
        return ""
    line = f"* «{_p(q)}»"
    en = (epistemic_note or "").strip()
    if en:
        line += f" — {_p(en)}"
    return line


def _evidence_cell(evidence: list[GeographyEvidenceItem]) -> str:
    parts = [b for b in (_bullet_evidence(ev.quote, ev.epistemic_note) for ev in evidence) if b]
    if not parts:
        return "''—''"
    return "<br>".join(parts)


def _axis_row(label: str, ax: GeographyStringAxis) -> list[str]:
    return [
        "|-",
        f"| {_p(label)}",
        f"| {_p(ax.value or '')}",
        f"| {_evidence_cell(ax.evidence)}",
    ]


def geography_fundamentals_v0_to_wikitext(gf: GeographyFundamentalsV0) -> str:
    """Собирает статью: резюме, макро-местность, оси, лакуны, зацепки."""
    macro = gf.macro_physical_sketch
    ax = gf.axes
    lines: list[str] = [
        "Эта страница собрана из структурированного синтеза домена "
        "''geography_space'' (модель Kirana). Текст должен опираться на цитаты из книги; "
        "при расхождении с первоисточником приоритет у первоисточника.",
        "",
        "== Резюме ==",
        _p(gf.summary),
        "",
        "== Макро-местность (карта словами) ==",
        "=== Связный абзац ===",
        _p(macro.narrative),
        "",
        '{| class="wikitable"',
        "! Крупный слой !! Содержание !! Опоры (цитаты)",
        *_axis_row("Суша и рельеф (крупно)", macro.major_landforms),
        *_axis_row("Гидрография", macro.hydrography),
        *_axis_row("Климат / биомы", macro.climate_or_biome_hints),
        *_axis_row("Грубая ориентация", macro.coarse_orientation),
        "|}",
        "",
        "== Оси географии ==",
        '{| class="wikitable"',
        "! Ось !! Содержание !! Опоры (цитаты)",
        *_axis_row("Пространственная модель", ax.spatial_model),
        *_axis_row("Масштаб и топология", ax.scale_and_topology),
        *_axis_row("Мобильность между частями", ax.mobility_between_parts),
        *_axis_row("Слои и измерения", ax.layers_and_dimensions),
        *_axis_row("Местная таксономия", ax.local_taxonomy),
        *_axis_row("Картография в мире", ax.cartography_in_world),
        "|}",
        "",
    ]

    if gf.unresolved:
        lines.append("== Неразрешённые вопросы ==")
        lines.extend(f"* {_p(u)}" for u in gf.unresolved if (u or "").strip())
        lines.append("")

    hooks = gf.cross_domain_hooks
    if hooks.needs_mechanics_link or hooks.needs_polities_factions or (hooks.notes or "").strip():
        lines.append("== Зацепки для соседних доменов ==")
        if hooks.needs_mechanics_link:
            lines.append("* Связать с механикой (перемещения, порталы, технологии).")
        if hooks.needs_polities_factions:
            lines.append("* Нужны политии / фракции по регионам (отдельный домен).")
        if (hooks.notes or "").strip():
            lines.append(f"* {_p(hooks.notes)}")
        lines.append("")

    lines.append("[[Category:Kirana geography fundamentals]]")
    return "\n".join(lines).strip() + "\n"
