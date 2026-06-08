from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from pydantic import SecretStr

from kirana.config import settings
from kirana.llm.http_client import make_openai_compatible_httpx_clients
from kirana.processing.common.models import ProcessedDocContext, TextFragment
from kirana.processing.steps.character_extraction_v2.step import build_character_dictionary_v2


@dataclass(frozen=True)
class EvalCase:
    case_id: str
    fragments: list[str]
    expected_present: list[str]  # surfaces we expect to appear among aliases (casefold match)
    notes: str | None = None


def _strip_markup(s: str) -> str:
    s = re.sub(r"<[^>]+>", "", s)
    s = s.replace("\u00a0", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _make_llm():
    from langchain_openai import ChatOpenAI

    model_name = settings.deep_research_planner_model_name or settings.llm_model_name
    llm_kwargs = {
        "model": model_name,
        "temperature": 0,
        "api_key": SecretStr(settings.openai_api_key),
    }
    if settings.openai_base_url:
        llm_kwargs["base_url"] = settings.openai_base_url
    http_client, http_async_client = make_openai_compatible_httpx_clients(
        provider="openai",
        model=str(model_name),
    )
    if http_client is not None:
        llm_kwargs["http_client"] = http_client
    if http_async_client is not None:
        llm_kwargs["http_async_client"] = http_async_client
    return ChatOpenAI(**llm_kwargs)


def _synthetic_cases() -> list[EvalCase]:
    return [
        EvalCase(
            case_id="synth_single_entity_aliases",
            fragments=[
                "Витя вошёл в комнату. Виктор улыбнулся и сказал: «Я тут».",
                "Рыжий молча смотрел в окно. Очкарик поправил очки и отвернулся.",
            ],
            expected_present=["Витя", "Виктор"],
            notes="Один персонаж с двумя именами; ожидаем хотя бы попадание имён в aliases.",
        ),
        EvalCase(
            case_id="synth_two_entities",
            fragments=[
                "Витя сел на скамейку. Рядом стоял Боря и молчал.",
                "Очкарик нахмурился. Рыжий улыбнулся.",
            ],
            expected_present=["Витя", "Боря"],
            notes="Два персонажа; ожидаем 2 канона или хотя бы оба имени в aliases.",
        ),
    ]


def _real_cases_from_json() -> list[EvalCase]:
    p = Path(__file__).resolve().parent / "coref_real_cases.json"
    raw = json.loads(p.read_text(encoding="utf-8"))
    out: list[EvalCase] = []
    for c in raw:
        cid = str(c.get("case_id"))
        frags = [_strip_markup(x) for x in (c.get("fragments") or [])]
        # For character extraction eval we only require presence of key surfaces in dictionary aliases.
        seed = [str(x) for x in (c.get("seed_person_mentions") or [])]
        expected_present = sorted({*seed, *[str(x) for x in (c.get("expected_links") or {}).keys()]})
        out.append(EvalCase(case_id=f"real_{cid}", fragments=frags, expected_present=expected_present, notes=str(c.get("notes") or "")))
    return out


def _collect_aliases(dictionary_obj: dict) -> set[str]:
    aliases: set[str] = set()
    chars = (dictionary_obj.get("characters") or {})
    for _cid, rec in chars.items():
        for a in rec.get("aliases") or []:
            if isinstance(a, str) and a.strip():
                aliases.add(a)
    return aliases


async def _run_case(case: EvalCase, llm) -> tuple[dict, dict]:
    processed_doc_id = uuid4()
    unit_id = uuid4()
    frags: list[TextFragment] = []
    for i, t in enumerate(case.fragments):
        frags.append(
            TextFragment(
                parent_unit_db_id=unit_id,
                processed_doc_id=processed_doc_id,
                text=t,
                sequence_order_in_unit=i,
                entities=[],
                chunk_db_id=uuid4(),
            ),
        )

    ctx = ProcessedDocContext(
        source_id=uuid4(),
        filepath=f"/eval/{case.case_id}.txt",
        processed_doc_id=processed_doc_id,
        detected_format="txt",
        language="ru",
    )

    dictionary = await build_character_dictionary_v2(
        fragments=frags,
        context=ctx,
        llm=llm,
        fragments_per_window=settings.character_v2_fragments_per_window,
        overlap=settings.character_v2_overlap_fragments,
        state_top_k=settings.character_v2_state_top_k,
        state_recency_windows=settings.character_v2_state_recency_windows,
    )

    dictionary_obj = {
        "characters": {
            cid: {
                "character_id": rec.character_id,
                "aliases": rec.aliases,
                "titles": rec.titles,
                "observed_count": rec.observed_count,
                "is_background": rec.is_background,
                "is_active": rec.is_active,
                "is_mentioned_only": rec.is_mentioned_only,
                "evidence_quotes": rec.evidence_quotes[:5],
            }
            for cid, rec in (dictionary.characters.items() if dictionary is not None else {})
        }
    }

    aliases = _collect_aliases(dictionary_obj)
    aliases_cf = {a.casefold() for a in aliases}
    expected = [x for x in case.expected_present if x and x.strip()]
    hits = [x for x in expected if x.casefold() in aliases_cf]
    metrics = {
        "case_id": case.case_id,
        "characters_n": len(dictionary_obj["characters"]),
        "aliases_n": len(aliases),
        "expected_present_n": len(expected),
        "expected_present_hit_n": len(hits),
        "expected_present_hit_rate": (len(hits) / len(expected)) if expected else 0.0,
        "misses_sample": expected[:20] if len(hits) == 0 else [x for x in expected if x not in hits][:20],
        "notes": case.notes,
    }

    return dictionary_obj, metrics


async def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    llm = _make_llm()

    cases = [*_synthetic_cases(), *_real_cases_from_json()]
    out_dir = Path(__file__).resolve().parent / "character_eval_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics_rows: list[dict] = []
    for case in cases:
        d, m = await _run_case(case, llm)
        (out_dir / f"{case.case_id}.json").write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
        metrics_rows.append(m)

    metrics_path = Path(__file__).resolve().parent / "character_eval_metrics.json"
    metrics_path.write_text(json.dumps(metrics_rows, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main())

