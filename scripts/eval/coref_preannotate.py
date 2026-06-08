#!/usr/bin/env python3
"""LLM pre-annotation for mined coref candidates (draft v2 cases)."""

from __future__ import annotations

# ruff: noqa: E402,I001

import argparse
import asyncio
import json
import logging
import re
import sys
from pathlib import Path
from typing import Any

_EVAL = Path(__file__).resolve().parent
_ROOT = _EVAL.parents[0]
for path in (_ROOT / "src", _EVAL):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from coref_case_lib import case_v2_from_candidate, eval_dir, lemma_hint, read_jsonl, write_json  # noqa: E402
from coref_llm import DEFAULT_COREF_MODEL, make_coref_llm  # noqa: E402


def _build_prompt(candidate: dict[str, Any]) -> str:
    fragments = candidate.get("fragments") or []
    surfaces = candidate.get("surfaces") or []
    phenomena = candidate.get("phenomena") or []
    case_id = candidate.get("candidate_id") or "unknown"
    fragments_block = "\n".join(f"  [{idx}] {frag}" for idx, frag in enumerate(fragments))
    surfaces_block = "\n".join(f"  - {surface}" for surface in surfaces) if surfaces else "  (нет)"
    phenomena_line = ", ".join(phenomena) if phenomena else "не указаны"

    return f"""# Задача
Разметить **кореференцию персонажей** (PERSON) в фрагменте художественного текста на русском языке.
Это черновик gold-эталона для оценки компонента coref (связывание alias → канон), не NER.

# Вход
case_id: {case_id}
типичные явления: {phenomena_line}

## Фрагменты (последовательные чанки)
{fragments_block}

## Кандидатные поверхности (подсказка miner; список может быть неполным)
{surfaces_block}

# Определения
- **Упоминание (mention)** — строка из текста: имя, прозвище, титул, роль («граф», «мышь»).
- **Канон (canonical)** — одна устойчивая идентичность персонажа в **именительном падеже единственного числа** (лемма): «василиск», «Пых», «Лизавета».
- **Кластер** — множество упоминаний одного персонажа; у кластера один `canonical`.
- **links_to_score** — только **неочевидные** связи alias/дескриптор → канон (титул, прозвище, падежная форма). Тривиальное «Пых» → «Пых» не включать.

# Правила разметки
1. Работай **только** с персонажами (PERSON). Локации, организации, предметы — игнорируй.
2. **Не включай** местоимения (он, она, его, ему…) в `members` и `links_to_score`.
3. Каждый `canonical` — короткая строка без пояснений; **не** составные описания («граф василевский» — плохо; «Дрейк» или «василиск» — хорошо).
4. Ключи в `links_to_score` — **дословные** подстроки из текста (как в оригинале по регистру/падежу): «граф», «мышь», «Лизанька».
5. Значения в `links_to_score` — **канон** из `clusters`, в именительном падеже.
6. Если персонаж один — всё равно заполни `clusters`; `links_to_score` может быть пустым.
7. Если связь спорная или неочевидна из текста — **не добавляй** в `links_to_score`.
8. Кластеры **не пересекаются**: одно упоминание — один кластер.

# Формат ответа
Верни **один** JSON-объект без markdown и без комментариев.

```json
{{
  "clusters": [
    {{
      "canonical": "василиск",
      "members": ["василиск", "граф", "графа", "Дрейк"]
    }},
    {{
      "canonical": "Пых",
      "members": ["Пых", "мышь", "Мышь"]
    }}
  ],
  "links_to_score": {{
    "граф": "василиск",
    "графа": "василиск",
    "мышь": "Пых"
  }},
  "difficulty": "easy|medium|hard",
  "notes": "кратко: что было неоднозначно или пустая строка"
}}
```

# Самопроверка перед ответом
- Все ключи `links_to_score` есть в `members` соответствующего кластера?
- Нет местоимений?
- `canonical` в именительном падеже?
- Нет выдуманных имён, которых нет во фрагментах?"""


def _parse_json_response(text: str) -> dict[str, Any]:
    text = text.strip()
    try:
        payload = json.loads(text)
        if isinstance(payload, dict):
            return payload
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        msg = "LLM response is not JSON"
        raise ValueError(msg)
    payload = json.loads(match.group(0))
    if not isinstance(payload, dict):
        msg = "LLM JSON root must be object"
        raise TypeError(msg)
    return payload


def _normalize_links(raw_links: Any) -> dict[str, str]:
    if isinstance(raw_links, dict):
        return {str(k).strip(): str(v).strip() for k, v in raw_links.items() if str(k).strip() and str(v).strip()}
    if isinstance(raw_links, list):
        out: dict[str, str] = {}
        for item in raw_links:
            if not isinstance(item, dict):
                continue
            alias = item.get("alias") or item.get("from") or item.get("source")
            canon = item.get("canonical") or item.get("to") or item.get("target")
            if alias and canon:
                out[str(alias).strip()] = str(canon).strip()
        return out
    return {}


def _normalize_clusters(raw_clusters: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_clusters, list):
        return []
    clusters: list[dict[str, Any]] = []
    for cluster in raw_clusters:
        if not isinstance(cluster, dict):
            continue
        canonical = str(cluster.get("canonical") or "").strip()
        members = cluster.get("members") or []
        if not isinstance(members, list):
            members = []
        if canonical:
            cluster["canonical"] = lemma_hint(canonical)
        cluster["members"] = sorted({str(item).strip() for item in members if str(item).strip()})
        clusters.append(cluster)
    return clusters


async def _preannotate_one(llm, candidate: dict[str, Any]) -> dict[str, Any]:
    prompt = _build_prompt(candidate)
    response = await llm.ainvoke(prompt)
    content = response.content if hasattr(response, "content") else str(response)
    payload = _parse_json_response(str(content))
    clusters = _normalize_clusters(payload.get("clusters"))
    links = _normalize_links(payload.get("links_to_score"))
    normalized_links = {str(k).strip(): lemma_hint(str(v)) for k, v in links.items()}
    gold_coref = {"clusters": clusters, "links_to_score": normalized_links}
    case = case_v2_from_candidate(candidate, gold_coref=gold_coref, status="draft")
    case["taxonomy"]["difficulty"] = payload.get("difficulty") or case["taxonomy"]["difficulty"]
    case["review"]["notes"] = payload.get("notes") or case["review"]["notes"]
    case["review"]["author"] = "llm_preannotate"
    return case


async def _run(args: argparse.Namespace) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    candidates = read_jsonl(args.in_path)
    if args.limit:
        candidates = candidates[: args.limit]
    llm, model_name = make_coref_llm(model_name=args.model, json_mode=True)
    print(f"pre-annotate model: {model_name}")
    cases: list[dict[str, Any]] = []
    for candidate in candidates:
        case = await _preannotate_one(llm, candidate)
        cases.append(case)
        print(f"preannotated: {case.get('case_id')}")
    write_json(args.out, cases)
    print(f"Wrote {len(cases)} draft v2 cases -> {args.out}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LLM pre-annotation for coref candidates.")
    parser.add_argument("--in", dest="in_path", type=Path, default=eval_dir() / "coref_candidates.jsonl")
    parser.add_argument("--out", type=Path, default=eval_dir() / "coref_cases_v2_draft.json")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--model", default=None, help=f"LLM for pre-annotation (default: {DEFAULT_COREF_MODEL})")
    return parser.parse_args()


def main() -> None:
    asyncio.run(_run(parse_args()))


if __name__ == "__main__":
    main()
