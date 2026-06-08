#!/usr/bin/env python3
"""Graph-QA probe: 8 relational questions, Kirana Mode A vs C with graph prompt block."""

from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage

_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(_ROOT / ".env")
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

SOURCE_ID = "1eda8341-a27a-45f9-bf72-b2a5dc0ef706"
TOP_K = 10
OUT = Path(__file__).resolve().parent / "ya_graph_questions_ac_answers_v2.json"
PREV = Path(__file__).resolve().parent / "ya_graph_questions_ac_answers.json"


def _doc_source_entry(rank: int, doc: Any) -> dict[str, Any]:
    meta = getattr(doc, "metadata", {}) or {}
    preview = (getattr(doc, "page_content", "") or "")[:500]
    return {
        "rank": rank,
        "chunk_id": str(meta.get("chunk_id") or ""),
        "graph_context": bool(meta.get("graph_context")),
        "graph_triplet": meta.get("graph_triplet"),
        "graph_score": meta.get("graph_score"),
        "text_preview": preview,
    }


async def _answer(llm: Any, context: str, question: str) -> str:
    system = (
        "Ты ассистент, который отвечает только на основе блока «Контекст из документов». "
        "Если в контексте нет ответа — одна фраза: «В приведённых фрагментах нет ответа на этот вопрос.»"
    )
    user = f"Контекст из документов:\n{context}\n\nВопрос: {question}\n\nОтвет (только по контексту выше):"
    out = await llm.ainvoke([SystemMessage(content=system), HumanMessage(content=user)])
    raw = getattr(out, "content", out)
    return str(raw).strip()


async def main() -> None:
    from kirana.api.lifespan import _create_llm
    from kirana.core.cache import close_cache, init_cache
    from kirana.rag.chain import build_numbered_context
    from autonomous_eval.run_lightrag_comparison_eval import _build_retriever, _close_retriever

    prev = json.loads(PREV.read_text(encoding="utf-8"))
    questions = prev["results"]

    await init_cache()
    llm = _create_llm()
    results: list[dict[str, Any]] = []

    try:
        for item in questions:
            qid = item["id"]
            question = item["question"]
            reference = item["reference"]
            row: dict[str, Any] = {
                "id": qid,
                "question": question,
                "reference": reference,
            }
            for mode_label, graph_expand in (("mode_a", False), ("mode_c", True)):
                retriever = await _build_retriever(graph_expand=graph_expand)
                t0 = time.monotonic()
                try:
                    docs = await retriever.aget_relevant_documents(
                        question,
                        filter_metadata={"source_id": SOURCE_ID},
                        top_k=TOP_K,
                        graph_expand=graph_expand,
                    )
                    context = build_numbered_context(list(docs))
                    answer = await _answer(llm, context, question)
                    elapsed = int((time.monotonic() - t0) * 1000)
                    row[mode_label] = {
                        "answer": answer,
                        "elapsed_ms": elapsed,
                        "context_has_graph_block": "Связи персонажей (граф документа)" in context,
                        "sources": [_doc_source_entry(i, d) for i, d in enumerate(docs, start=1)],
                    }
                finally:
                    await _close_retriever(retriever)
                print(f"{qid} {mode_label}: {elapsed}ms graph_block={row[mode_label]['context_has_graph_block']}")
            results.append(row)
    finally:
        await close_cache()

    payload = {
        "source_id": SOURCE_ID,
        "top_k": TOP_K,
        "graph_prompt_v2": True,
        "results": results,
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    asyncio.run(main())
