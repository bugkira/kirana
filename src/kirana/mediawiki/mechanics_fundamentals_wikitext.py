# src/kirana/mediawiki/mechanics_fundamentals_wikitext.py
# ruff: noqa: TCH001 — модели мира используются в рантайме (не только в аннотациях).
"""Рендер MechanicsFundamentalsV0 в wikitext для MediaWiki."""

from __future__ import annotations

import html

from kirana.world_model.mechanics_fundamentals import (
    MechanicsEvidenceItem,
    MechanicsFundamentalsV0,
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


def _evidence_cell(evidence: list[MechanicsEvidenceItem]) -> str:
    parts = [b for b in (_bullet_evidence(ev.quote, ev.epistemic_note) for ev in evidence) if b]
    if not parts:
        return "''—''"
    return "<br>".join(parts)


def mechanics_fundamentals_v0_to_wikitext(mf: MechanicsFundamentalsV0) -> str:
    """Собирает статью: резюме, таблица осей, лакуны, зацепки для следующих доменов."""
    ax = mf.axes
    lines: list[str] = [
        "Эта страница собрана из структурированного синтеза домена "
        "''mechanics_reality'' (модель Kirana). Текст должен опираться на цитаты из книги; "
        "при расхождении с первоисточником приоритет у первоисточника.",
        "",
        "== Резюме ==",
        _p(mf.summary),
        "",
        "== Оси механики ==",
        '{| class="wikitable"',
        "! Ось !! Содержание !! Опоры (цитаты)",
        "|-",
        "| Источник импульса",
        f"| {_p(ax.impulse_source.value or '')}",
        f"| {_evidence_cell(ax.impulse_source.evidence)}",
        "|-",
        "| Доступ",
        f"| {_p(ax.access.value or '')}",
        f"| {_evidence_cell(ax.access.evidence)}",
        "|-",
        "| Модальность",
        f"| {_p(ax.modality.value or '')}",
        f"| {_evidence_cell(ax.modality.evidence)}",
        "|-",
        "| Цена и пределы",
        f"| {_p(ax.costs_and_limits.value or '')}",
        f"| {_evidence_cell(ax.costs_and_limits.evidence)}",
        "|-",
        "| Жёсткость правил",
        f"| {_p(ax.rule_hardness.value)}",
        f"| {_evidence_cell(ax.rule_hardness.evidence)}",
        "|-",
        "| Биосфера",
        f"| {_p(ax.biosphere_interface.value or '')}",
        f"| {_evidence_cell(ax.biosphere_interface.evidence)}",
        "|}",
        "",
    ]

    if mf.unresolved:
        lines.append("== Неразрешённые вопросы ==")
        lines.extend(f"* {_p(u)}" for u in mf.unresolved if (u or "").strip())
        lines.append("")

    hooks = mf.cross_domain_hooks
    if hooks.needs_geography or hooks.needs_meanings_laws or (hooks.notes or "").strip():
        lines.append("== Зацепки для следующих доменов ==")
        if hooks.needs_geography:
            lines.append("* Нужна география / пространственная модель.")
        if hooks.needs_meanings_laws:
            lines.append("* Нужны смыслы, законы, институты (отдельный домен).")
        if (hooks.notes or "").strip():
            lines.append(f"* {_p(hooks.notes)}")
        lines.append("")

    lines.append("[[Category:Kirana mechanics fundamentals]]")
    return "\n".join(lines).strip() + "\n"
