#!/usr/bin/env python3
"""Apply manual review fixes to coref_cases_v2_reviewed.json."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

_EVAL = Path(__file__).resolve().parent
if str(_EVAL) not in sys.path:
    sys.path.insert(0, str(_EVAL))

from coref_case_lib import clusters_from_links, eval_dir, write_json  # noqa: E402

# case_id -> links_to_score (alias -> canonical, дословные span'ы из текста)
CASE_LINKS: dict[str, dict[str, str]] = {
    "ya_i_moi_letuchii_mish-s0828-s0839": {
        "мышь": "Пых",
        "Мышь": "Пых",
        "Пыхом": "Пых",
        "пушистика": "Пых",
        "горничная": "Мэри",
        "горничной": "Мэри",
    },
    "ya_i_moi_letuchii_mish-s1120-s1131": {
        "граф": "Дрейк",
        "Собеседник": "Дрейк",
        "мышь": "Пых",
    },
    "pushkin_pik_dama-s0304-s0315": {
        "графиня": "графиня",
    },
    "pushkin_pik_dama-s0076-s0087": {
        "Елецкая": "Лизавета",
        "Лизанька": "Лизавета",
        "Барышня": "Лизавета",
        "Paul": "Томский",
        "бабушка": "Дарья Петровна",
        "княгиня Дарья Петровна": "Дарья Петровна",
    },
    "pushkin_pik_dama-s0084-s0095": {
        "Paul": "Томский",
        "Лизанька": "Лизавета",
        "Барышня": "Лизавета",
        "барышнею": "Лизавета",
    },
    "ya_i_moi_letuchii_mish-s4632-s4643": {
        "граф": "василиск",
        "мышь": "Пых",
    },
    "ya_i_moi_letuchii_mish-s3968-s3979": {
        "граф": "василиск",
    },
    "ya_i_moi_letuchii_mish-s2868-s2879": {
        "граф": "василиск",
        "хозяин": "василиск",
        "пленницей": "Кэт",
        "девушка": "Кэт",
    },
    "pushkin_pik_dama-s0100-s0111": {
        "Лизанька": "Лизавета",
        "grand'maman": "графиня",
    },
    "ya_i_moi_letuchii_mish-s2768-s2779": {
        "василиска": "василиск",
        "василиску": "василиск",
        "Дрейк": "василиск",
        "мышь": "Пых",
    },
    "ya_i_moi_letuchii_mish-s1808-s1819": {
        "принц": "Тан",
        "Принц": "Тан",
        "принца": "Тан",
        "принцем": "Тан",
        "Мышь": "Пых",
    },
    "ya_i_moi_letuchii_mish-s2864-s2875": {
        "Мышь": "Пых",
        "хозяин": "василиск",
    },
    "ya_i_moi_letuchii_mish-s1600-s1611": {
        "мышь": "Пых",
        "Мышь": "Пых",
        "Пыхом": "Пых",
        "Тана": "Тан",
        "парень": "Тан",
    },
    "ya_i_moi_letuchii_mish-s2100-s2111": {
        "мышь": "Пых",
        "Пыхом": "Пых",
        "мышу": "Пых",
    },
    "ya_i_moi_letuchii_mish-s0752-s0763": {
        "граф": "Дрейк",
        "графа": "Дрейк",
        "Василиск": "Дрейк",
        "мышь": "Пых",
        "Пыха": "Пых",
        "мышом": "Пых",
    },
    "ya_i_moi_letuchii_mish-s1496-s1507": {
        "мышь": "Пых",
        "Мышь": "Пых",
        "Пыхторий": "Пых",
        "Пыху": "Пых",
        "Парень": "Тан",
        "парень": "Тан",
        "Тан": "Тан",
    },
    "ya_i_moi_letuchii_mish-s5052-s5063": {
        "василиска": "василиск",
        "графа": "василиск",
        "мышь": "Пых",
        "Мышь": "Пых",
        "мыша": "Пых",
    },
    "ya_i_moi_letuchii_mish-s1804-s1815": {
        "принц": "Тан",
        "его высочества": "Тан",
        "пушистик": "Пых",
        "мышь": "Пых",
        "Мышь": "Пых",
    },
    "pushkin_pik_dama-s0384-s0395": {
        "Германне": "Германн",
        "Лизавете Ивановне": "Лизавета",
        "Лизаветы Ивановны": "Лизавета",
        "Томским": "Томский",
        "Томского": "Томский",
        "старая графиня": "графиня",
    },
    "pushkin_pik_dama-s0048-s0059": {
        "дядя": "Иван Ильич",
        "Покойный Чаплицкий": "Чаплицкий",
    },
    "ya_i_moi_letuchii_mish-s1596-s1607": {
        "мышь": "Пых",
        "Мышь": "Пых",
        "Пыхом": "Пых",
        "парень": "Тан",
    },
    "ya_i_moi_letuchii_mish-s0832-s0843": {
        "мышь": "Пых",
        "Мышь": "Пых",
        "мышом": "Пых",
        "пушистика": "Пых",
        "горничная": "Мэри",
        "горничной": "Мэри",
    },
    "ya_i_moi_letuchii_mish-s1744-s1755": {
        "мышь": "Пых",
        "Пыхом": "Пых",
        "Мыша": "Пых",
    },
    "loginov_svyatoslav_mnogorukiy_bog_dalayna-s2772-s2783": {
        "Шоорана": "Шооран",
        "сказителем": "Киирмон",
        "сказитель": "Киирмон",
    },
    "ya_i_moi_letuchii_mish-s0968-s0979": {
        "Дрейка": "Дрейк",
        "василиска": "Дрейк",
        "дворецкий": "Алистер",
        "Дворецкий": "Алистер",
        "мыша": "Пых",
    },
}


def _filter_links(links: dict[str, str], fragments: list[Any]) -> dict[str, str]:
    text = " ".join(
        frag.get("text") if isinstance(frag, dict) else str(frag) for frag in fragments
    )
    out: dict[str, str] = {}
    for alias, canon in links.items():
        if alias not in text:
            continue
        if alias.casefold() == canon.casefold():
            continue
        out[alias] = canon
    return out


def apply_fixes(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    fixed: list[dict[str, Any]] = []
    for case in cases:
        case_id = str(case.get("case_id") or "")
        links = dict(CASE_LINKS.get(case_id, {}))
        links = _filter_links(links, case.get("fragments") or [])
        clusters = clusters_from_links(links)
        for link_alias, link_canon in links.items():
            found = False
            for cluster in clusters:
                if cluster["canonical"].casefold() == link_canon.casefold():
                    if link_alias not in cluster["members"]:
                        cluster["members"].append(link_alias)
                    cluster["members"] = sorted(set(cluster["members"]))
                    found = True
                    break
            if not found:
                clusters.append({"canonical": link_canon, "members": sorted({link_alias, link_canon})})
        case = dict(case)
        case["status"] = "expert_ok"
        case["gold_coref"] = {"clusters": clusters, "links_to_score": links}
        review = dict(case.get("review") or {})
        review["author"] = "manual_review"
        review["notes"] = "Правка очевидных ошибок LLM-черновика (canonical, ложные merge)."
        case["review"] = review
        fixed.append(case)
    return fixed


def main() -> None:
    src = eval_dir() / "coref_cases_v2_reviewed.json"
    cases = json.loads(src.read_text(encoding="utf-8"))
    fixed = apply_fixes(cases)
    write_json(src, fixed)
    write_json(eval_dir() / "coref_cases_v2_expert_ok.json", fixed)
    print(f"Fixed {len(fixed)} cases -> {src}")


if __name__ == "__main__":
    main()
