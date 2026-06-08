from __future__ import annotations

import asyncio
import csv
import sys
import logging
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

_EVAL = Path(__file__).resolve().parent
_ROOT = _EVAL.parents[0]
for path in (_ROOT / "src", _EVAL):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from coref_llm import DEFAULT_COREF_MODEL, make_coref_llm  # noqa: E402
from kirana.processing.common.models import ProcessedDocContext, TextFragment
from kirana.processing.steps.coreference_step import resolve_coreferences_global_catalog_first


@dataclass(frozen=True)
class Mention:
    text: str
    typ: str = "PERSON"


def _ent(m: Mention, text: str) -> dict:
    start = text.find(m.text)
    end = start + len(m.text) if start >= 0 else 0
    return {
        "entity_text": m.text,
        "entity_type": m.typ,
        "start_offset_in_chunk": max(0, start),
        "end_offset_in_chunk": max(0, end),
        "confidence_score": 0.9,
        "ner_model_used": "synthetic",
    }


@dataclass(frozen=True)
class Scenario:
    scenario_id: str
    description: str
    fragments_text: list[str]
    # Each fragment has a list of Mention objects (synthetic NER mentions injected).
    mentions_by_fragment: list[list[Mention]]
    # Descriptive mentions expected to be linked to a canonical person.
    expected_links: dict[str, str]  # alias_text -> canonical_name
    # Aliases we expect alias mining to at least detect (even if not linked).
    expected_detect: list[str]


def _make_llm(model_name: str | None = None):
    llm, resolved = make_coref_llm(model_name=model_name)
    return llm, resolved


def _build_fragments(*, scenario: Scenario) -> tuple[ProcessedDocContext, list[TextFragment]]:
    processed_doc_id = uuid4()
    unit_id = uuid4()
    ctx = ProcessedDocContext(
        source_id=uuid4(),
        filepath=f"/synthetic/{scenario.scenario_id}.txt",
        processed_doc_id=processed_doc_id,
        detected_format="txt",
        language="ru",
    )
    frags: list[TextFragment] = []
    for i, text in enumerate(scenario.fragments_text):
        mentions = scenario.mentions_by_fragment[i] if i < len(scenario.mentions_by_fragment) else []
        frags.append(
            TextFragment(
                parent_unit_db_id=unit_id,
                processed_doc_id=processed_doc_id,
                text=text,
                sequence_order_in_unit=i,
                entities=[_ent(m, text) for m in mentions],
                chunk_db_id=uuid4(),
            ),
        )
    return ctx, frags


def _scenarios() -> list[Scenario]:
    return [
        Scenario(
            scenario_id="single_entity_aliases",
            description="Один персонаж: Витя/Виктор + дескрипторы рыжий/очкарик.",
            fragments_text=[
                "Витя вошёл в комнату. Виктор улыбнулся и сказал: «Я тут».",
                "Рыжий молча смотрел в окно. Очкарик поправил очки и отвернулся. Он вздохнул.",
                "Виктору стало неловко. Витя решил уйти, но рыжий его остановил.",
            ],
            mentions_by_fragment=[
                [Mention("Витя"), Mention("Виктор")],
                [Mention("Он")],
                [Mention("Виктору"), Mention("Витя")],
            ],
            expected_links={"рыжий": "Виктор", "Очкарик": "Виктор"},
            expected_detect=["рыжий", "Очкарик"],
        ),
        Scenario(
            scenario_id="two_entities_confusable_descriptors",
            description="Два персонажа: рыжий и очкарик относятся к разным людям, проверяем смешение.",
            fragments_text=[
                "Витя сел на скамейку. Рядом стоял Боря и молчал.",
                "Рыжий улыбнулся. Очкарик нахмурился. Он сказал: «Пора идти».",
                "Боря ушёл первым. Витя задержался и поправил ремень.",
            ],
            mentions_by_fragment=[
                [Mention("Витя"), Mention("Боря")],
                [Mention("Он")],
                [Mention("Боря"), Mention("Витя")],
            ],
            expected_links={"Рыжий": "Витя", "Очкарик": "Боря"},
            expected_detect=["Рыжий", "Очкарик"],
        ),
        Scenario(
            scenario_id="pronouns_only_middle",
            description="Середина только местоимения (он/ему/его), проверяем устойчивость к длинной анафоре.",
            fragments_text=[
                "Виктор пришёл поздно и молча сел.",
                "Он долго смотрел на дверь. Ему было тяжело. Его руки дрожали.",
                "Витя спросил Виктора, всё ли в порядке. Виктор кивнул.",
            ],
            mentions_by_fragment=[
                [Mention("Виктор")],
                [Mention("Он"), Mention("Ему"), Mention("Его")],
                [Mention("Витя"), Mention("Виктора"), Mention("Виктор")],
            ],
            expected_links={"Он": "Виктор", "Ему": "Виктор", "Его": "Виктор"},
            expected_detect=["Он", "Ему", "Его"],
        ),
        Scenario(
            scenario_id="dialogue_heavy_no_speaker_tags",
            description="Диалог без тэгов говорящего; дескриптор «очкарик» должен привязаться к Боря.",
            fragments_text=[
                "— Эй, очкарик! — крикнули ему в спину. — Чего тебе? — Боре пришлось отозваться.",
                "— Ты опять опоздал. — Да. — Почему? — Не скажу.",
            ],
            mentions_by_fragment=[
                [Mention("Боре")],
                [],
            ],
            expected_links={"очкарик": "Боря"},
            expected_detect=["очкарик"],
        ),
        Scenario(
            scenario_id="gender_ambiguity",
            description="Она/он + редкие имена; проверяем, что не путает каноны.",
            fragments_text=[
                "Ася вошла и увидела Борю. Она улыбнулась.",
                "Он отвернулся. Она сказала: «Пойдём».",
            ],
            mentions_by_fragment=[
                [Mention("Ася"), Mention("Борю"), Mention("Она")],
                [Mention("Он"), Mention("Она")],
            ],
            expected_links={"Она": "Ася", "Он": "Боря"},
            expected_detect=["Она", "Он"],
        ),
    ]


def _extract_alias_mining_mentions(entities: list[dict]) -> list[dict]:
    return [e for e in entities if e.get("ner_model_used") == "alias_mining_llm"]


def _compute_metrics(*, scenario: Scenario, output: dict) -> dict:
    # Build observed mapping alias_text -> canonical_name (only for alias_mining_llm rows)
    observed: dict[str, str | None] = {}
    observed_detect: set[str] = set()
    for frag in output.get("fragments") or []:
        for e in _extract_alias_mining_mentions(frag.get("entities") or []):
            alias = e.get("entity_text")
            if isinstance(alias, str) and alias.strip():
                observed_detect.add(alias)
                observed[alias] = e.get("canonical_name")

    expected_links = scenario.expected_links
    # Accuracy over expected links: alias text must be detected AND linked to expected canonical.
    total = len(expected_links)
    correct = 0
    detected = 0
    for alias_text, expected_canon in expected_links.items():
        # try exact, else case-insensitive match among observed keys
        key = None
        if alias_text in observed:
            key = alias_text
        else:
            for k in observed.keys():
                if k.casefold() == alias_text.casefold():
                    key = k
                    break
        if key is None:
            continue
        detected += 1
        if observed.get(key) == expected_canon:
            correct += 1

    # False link rate: among observed alias mining mentions, proportion linked to wrong non-null canonical.
    false_links = 0
    linked = 0
    # Build expected canonical set to avoid counting other canon names as necessarily wrong in multi-entity scenarios.
    expected_canon_set = set(expected_links.values())
    for alias, canon in observed.items():
        if canon is None:
            continue
        linked += 1
        # If alias is in expected_links, compare to expected; else treat as false only if canon not in expected set.
        exp = None
        for k, v in expected_links.items():
            if k.casefold() == alias.casefold():
                exp = v
                break
        if exp is not None and canon != exp:
            false_links += 1
        elif exp is None and canon not in expected_canon_set:
            false_links += 1

    coverage = 0.0
    if scenario.expected_detect:
        hit = 0
        for s in scenario.expected_detect:
            if any(k.casefold() == s.casefold() for k in observed_detect):
                hit += 1
        coverage = hit / max(1, len(scenario.expected_detect))

    return {
        "scenario_id": scenario.scenario_id,
        "alias_link_accuracy": (correct / total) if total else 0.0,
        "expected_link_detect_rate": (detected / total) if total else 0.0,
        "false_link_rate": (false_links / linked) if linked else 0.0,
        "alias_detect_coverage": coverage,
        "canonical_names_n": len(output.get("canonical_names") or []),
    }


def _write_metrics_csv(*, metrics_path: Path, metrics_rows: list[dict]) -> None:
    if not metrics_rows:
        return
    fieldnames = list(metrics_rows[0].keys())
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in metrics_rows:
            w.writerow(r)


def _parse_scenario_ids(argv: list[str], all_scenarios: list[Scenario]) -> list[str] | None:
    # Usage: python coref_synthetic_eval.py --scenario-id foo --scenario-id bar
    ids: list[str] = []
    i = 0
    while i < len(argv):
        if argv[i] == "--scenario-id" and i + 1 < len(argv):
            ids.append(argv[i + 1])
            i += 2
            continue
        i += 1
    if not ids:
        return None
    existing = {s.scenario_id for s in all_scenarios}
    unknown = [x for x in ids if x not in existing]
    if unknown:
        raise SystemExit(f"Unknown --scenario-id: {unknown}. Known: {sorted(existing)}")
    return ids


async def main() -> dict:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    llm, model_name = _make_llm()
    print(f"coref synthetic eval model: {model_name}", file=sys.stderr)
    out_root = Path(__file__).resolve().parent
    outputs_dir = out_root / "coref_synthetic_outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)
    cases_path = out_root / "coref_synthetic_cases.json"
    metrics_path = out_root / "coref_synthetic_metrics.csv"

    metrics_rows: list[dict] = []
    scenario_rows: list[dict] = []

    all_scenarios = _scenarios()
    selected_ids = _parse_scenario_ids(sys.argv[1:], all_scenarios)
    selected = [s for s in all_scenarios if selected_ids is None or s.scenario_id in selected_ids]

    for idx, scenario in enumerate(selected, start=1):
        print(f"[coref-synth] scenario {idx}/{len(selected)}: {scenario.scenario_id}", file=sys.stderr)
        ctx, frags = _build_fragments(scenario=scenario)
        reg, snap = await resolve_coreferences_global_catalog_first(
            fragments=frags,
            context=ctx,
            llm=llm,
            model_id=model_name,
        )

        scenario_out = {
            "scenario_id": scenario.scenario_id,
            "description": scenario.description,
            "canonical_names": sorted(reg.list_all_canonical_names()) if reg is not None else [],
            "snapshot": snap.model_dump() if snap is not None else None,
            "fragments": [
                {
                    "text": f.text,
                    "entities": [
                        {
                            "entity_text": e.get("entity_text"),
                            "entity_type": e.get("entity_type"),
                            "canonical_name": e.get("canonical_name"),
                            "ner_model_used": e.get("ner_model_used"),
                        }
                        for e in (f.entities or [])
                    ],
                }
                for f in frags
            ],
        }
        scenario_rows.append(
            {
                "scenario_id": scenario.scenario_id,
                "description": scenario.description,
                "expected_links": scenario.expected_links,
                "expected_detect": scenario.expected_detect,
            },
        )
        metrics_rows.append(_compute_metrics(scenario=scenario, output=scenario_out))

        # save per-scenario output
        import json

        (outputs_dir / f"{scenario.scenario_id}.json").write_text(
            json.dumps(scenario_out, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        _write_metrics_csv(metrics_path=metrics_path, metrics_rows=metrics_rows)

    import json

    cases_path.write_text(
        json.dumps(scenario_rows, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    return {
        "model": str(settings.llm_model_name),
        "scenarios": scenario_rows,
        "metrics": metrics_rows,
    }


if __name__ == "__main__":
    result = asyncio.run(main())
    import json

    print(json.dumps(result, ensure_ascii=False, indent=2))

