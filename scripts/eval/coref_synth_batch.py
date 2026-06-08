#!/usr/bin/env python3
"""Generate synthetic coref v2 cases via deterministic slot-filling templates."""

from __future__ import annotations

# ruff: noqa: E402,I001

import argparse
import sys
from pathlib import Path
from typing import Any

_EVAL = Path(__file__).resolve().parent
_ROOT = _EVAL.parents[0]
for path in (_ROOT / "src", _EVAL):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from coref_case_lib import case_v2_from_candidate, clusters_from_links, eval_dir, write_json  # noqa: E402


TEMPLATES: list[dict[str, Any]] = [
    {
        "template_id": "t_title_alias_01",
        "text_template": "{CHAR_A_NOM} посмотрел на {CHAR_B_ACC}. {DESCR_B_NOM} улыбнулся, а {CHAR_A_NOM} отвернулся.",
        "slots": {
            "CHAR_A": {"nom": "Виктор", "acc": "Виктора", "gender": "M"},
            "CHAR_B": {"nom": "василиск", "acc": "василиска", "gender": "M"},
            "DESCR_B": {"nom": "граф", "gender": "M"},
        },
        "gold_links": {"граф": "василиск"},
        "phenomena": ["title_as_name", "proximity_trap"],
        "scene_type": "title_alias",
    },
    {
        "template_id": "t_nickname_01",
        "text_template": "{CHAR_A_NOM} сунула кружку {CHAR_B_DAT} в лапы. {DESCR_B_NOM} пискнул: «Караул!»",
        "slots": {
            "CHAR_A": {"nom": "Кэт", "dat": "Кэт", "gender": "F"},
            "CHAR_B": {"nom": "Пых", "dat": "Пыху", "gender": "M"},
            "DESCR_B": {"nom": "Мышь", "gender": "F"},
        },
        "gold_links": {"Мышь": "Пых"},
        "phenomena": ["nickname"],
        "scene_type": "nickname",
    },
    {
        "template_id": "t_proximity_trap_01",
        "text_template": "{CHAR_A_NOM} сел на скамейку. Рядом стоял {CHAR_B_NOM}. {DESCR_A_NOM} улыбнулся. {DESCR_B_NOM} нахмурился.",
        "slots": {
            "CHAR_A": {"nom": "Витя", "gender": "M"},
            "CHAR_B": {"nom": "Боря", "gender": "M"},
            "DESCR_A": {"nom": "рыжий", "gender": "M"},
            "DESCR_B": {"nom": "очкарик", "gender": "M"},
        },
        "gold_links": {"рыжий": "Витя", "очкарик": "Боря"},
        "phenomena": ["descriptor_split", "proximity_trap"],
        "scene_type": "descriptor_split",
    },
    {
        "template_id": "t_case_variants_01",
        "text_template": "{CHAR_B_NOM} вошёл в зал. {CHAR_B_GEN} уже ждали. К {CHAR_B_DAT} подошла {CHAR_A_NOM}.",
        "slots": {
            "CHAR_A": {"nom": "Кэт", "gender": "F"},
            "CHAR_B": {"nom": "василиск", "gen": "василиска", "dat": "василиску", "gender": "M"},
        },
        "gold_links": {"василиска": "василиск", "василиску": "василиск"},
        "phenomena": ["name_variants"],
        "scene_type": "name_variants",
    },
    {
        "template_id": "t_dialogue_01",
        "text_template": "— {DESCR_B_NOM}, ответь, — сказал {CHAR_A_NOM}. {CHAR_B_NOM} молчал. {DESCR_B_NOM} наконец кивнул.",
        "slots": {
            "CHAR_A": {"nom": "Кэт", "gender": "F"},
            "CHAR_B": {"nom": "Пых", "gender": "M"},
            "DESCR_B": {"nom": "мышь", "gender": "F"},
        },
        "gold_links": {"мышь": "Пых"},
        "phenomena": ["dialogue_multi_speaker", "nickname"],
        "scene_type": "dialogue_multi_speaker",
    },
]


def _render(template: dict[str, Any]) -> tuple[list[str], dict[str, str], list[str]]:
    text = template["text_template"]
    slots = template["slots"]
    mapping: dict[str, str] = {}
    surfaces: set[str] = set()
    for key, forms in slots.items():
        for form_key, form_value in forms.items():
            if form_key == "gender":
                continue
            token = f"{{{key}_{form_key.upper()}}}"
            mapping[token] = form_value
            surfaces.add(form_value)
    for token, value in mapping.items():
        text = text.replace(token, value)
    links = dict(template.get("gold_links") or {})
    for alias in links:
        surfaces.add(alias)
    return [text], links, sorted(surfaces)


def build_synthetic_cases() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for template in TEMPLATES:
        fragments, links, surfaces = _render(template)
        candidate = {
            "candidate_id": f"synth-{template['template_id']}",
            "source_path": f"/synthetic/{template['template_id']}.txt",
            "fragments": fragments,
            "surfaces": surfaces,
            "phenomena": template.get("phenomena") or [],
            "difficulty": "controlled",
            "notes": f"synthetic template {template['template_id']}",
        }
        gold_coref = {
            "clusters": clusters_from_links(links),
            "links_to_score": links,
        }
        case = case_v2_from_candidate(candidate, gold_coref=gold_coref, status="frozen")
        case["source"]["kind"] = "synthetic"
        case["taxonomy"]["scene_type"] = template.get("scene_type") or "synthetic"
        cases.append(case)
    return cases


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate synthetic coref v2 cases.")
    parser.add_argument("--out", type=Path, default=eval_dir() / "coref_cases_v2_synthetic.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cases = build_synthetic_cases()
    write_json(args.out, cases)
    print(f"Wrote {len(cases)} synthetic v2 cases -> {args.out}")


if __name__ == "__main__":
    main()
