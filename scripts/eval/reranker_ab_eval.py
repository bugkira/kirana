from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kirana.core.cache import close_cache, init_cache
from kirana.database.elastic_search.client import ElasticsearchClient
from kirana.database.qdrant.client import VectorDBClient
from kirana.processing.vectorizers.vectorizer_factory import build_embedding_vectorizer
from kirana.rag.http_reranker import HttpOpenAiCompatibleReranker
from kirana.rag.retriever import HybridRetriever


@dataclass(frozen=True)
class GoldenCase:
    case_id: str
    source_id: str
    question: str
    must_have_quotes: list[str]


def _load_dotenv_if_present(env_path: Path) -> None:
    """Минимальный loader .env (без зависимостей), чтобы локальный запуск видел ключи/URL.

    Ничего не логирует и не перезаписывает уже заданные переменные.
    """
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


def _load_cases(path: Path) -> list[GoldenCase]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [
        GoldenCase(
            case_id=str(c["case_id"]),
            source_id=str(c["source_id"]),
            question=str(c["question"]),
            must_have_quotes=[str(x) for x in (c.get("must_have_quotes") or [])],
        )
        for c in raw
    ]


def _norm(s: str) -> str:
    return " ".join((s or "").split()).casefold()


def _docs_to_k20_payload(docs: list[Any]) -> dict[str, Any]:
    """Тот же формат, что у retrieval_outputs/*.k20.json для retrieval_ndcg_dashboard.py."""
    results: list[dict[str, Any]] = []
    for d in docs:
        md = getattr(d, "metadata", None)
        if not isinstance(md, dict):
            md = {}
        content = str(getattr(d, "page_content", "") or "")
        cid = str(md.get("chunk_id") or "")
        raw_score = md.get("score", md.get("relevance_score"))
        try:
            score_f = float(raw_score) if raw_score is not None else 0.0
        except (TypeError, ValueError):
            score_f = 0.0
        results.append(
            {
                "chunk_id": cid,
                "content": content,
                "score": score_f,
                "metadata": md,
            },
        )
    return {"results": results}


def _first_hit_rank(*, docs: list[Any], must_have_quotes: list[str]) -> int | None:
    quotes = [q for q in must_have_quotes if q and q.strip()]
    if not quotes:
        return None
    q_norm = [_norm(q) for q in quotes]
    for idx, d in enumerate(docs, start=1):
        content = _norm(str(getattr(d, "page_content", "") or ""))
        if any(q in content for q in q_norm):
            return idx
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["rerank_on", "rerank_off"], required=True)
    ap.add_argument("--out", required=True, help="Output CSV path (relative to autonomous_eval/)")
    ap.add_argument("--k", type=int, default=20, help="Evaluate @k (default: 20)")
    ap.add_argument(
        "--json-dir",
        type=str,
        default="",
        help="Сохранить выдачи для NDCG: каталог в autonomous_eval/ с файлами <case_id>.k20.json",
    )
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    _load_dotenv_if_present(repo_root / ".env")

    async def _amain() -> None:
        await init_cache()
        try:
            # Локальный запуск на хосте: сервисы доступны через проброшенные порты.
            es = ElasticsearchClient(hosts=["http://127.0.0.1:9200"])
            qdrant = VectorDBClient(
                host="127.0.0.1",
                port=6333,
                api_key=os.environ.get("QDRANT_API_KEY") or None,
            )
            embedding = build_embedding_vectorizer(
                model_name_or_path=os.environ.get("EMBEDDING_MODEL", "Qwen/Qwen3-Embedding-4B"),
                device=os.environ.get("EMBEDDING_DEVICE") or None,
                provider=os.environ.get("EMBEDDING_PROVIDER", "openai"),
                batch_size=int(os.environ.get("EMBEDDING_BATCH_SIZE", "32")),
                normalize_embeddings=str(os.environ.get("EMBEDDING_NORMALIZE", "true")).lower()
                in {"1", "true", "yes"},
                openai_base_url=os.environ.get("OPENAI_BASE_URL") or None,
                openai_api_key=os.environ.get("OPENAI_API_KEY") or None,
                vector_size_hint=int(os.environ["EMBEDDING_VECTOR_SIZE_HINT"])
                if os.environ.get("EMBEDDING_VECTOR_SIZE_HINT")
                else None,
            )

            reranker = None
            if args.mode == "rerank_on":
                base = os.environ.get("RAG_RERANKER_HTTP_BASE_URL") or os.environ.get("OPENAI_BASE_URL") or ""
                base = base.rstrip("/")
                if not base.endswith("/v1"):
                    base = f"{base}/v1"
                # base уже …/v1; endpoint собирает http_reranker.rerank_endpoint_from_base_url → …/v1/rerank
                reranker = HttpOpenAiCompatibleReranker(
                    base_url=base,
                    api_key=os.environ.get("OPENAI_API_KEY"),
                    model_name=os.environ.get("RAG_RERANKER_MODEL", "Qwen/Qwen3-Reranker-4B"),
                    timeout_sec=float(os.environ.get("RAG_RERANKER_HTTP_TIMEOUT_SEC", "120")),
                    max_documents=int(os.environ.get("RAG_RERANKER_HTTP_MAX_DOCUMENTS", "10000")),
                )

            retriever = HybridRetriever(
                vector_db_client=qdrant,
                es_client=es,
                embedding_vectorizer=embedding,
                qdrant_collection_name=os.environ.get("QDRANT_COLLECTION_NAME", "kirana_chunks_default"),
                top_k_vector=int(os.environ.get("RAG_TOP_K_VECTOR", "5")),
                top_k_text=int(os.environ.get("RAG_TOP_K_TEXT", "5")),
                top_k_candidates=int(os.environ.get("RAG_TOP_K_CANDIDATES", "20")),
                reranker=reranker,
            )

            cases = _load_cases(Path(__file__).resolve().parent / "golden_cases.json")
            k = int(args.k)
            out_path = Path(__file__).resolve().parent / args.out
            out_path.parent.mkdir(parents=True, exist_ok=True)

            json_dir: Path | None = None
            if (args.json_dir or "").strip():
                json_dir = Path(__file__).resolve().parent / args.json_dir.strip()
                json_dir.mkdir(parents=True, exist_ok=True)

            rows: list[dict[str, Any]] = []
            for case in cases:
                t0 = time.monotonic()
                docs = await retriever.aget_relevant_documents(
                    case.question,
                    filter_metadata={"source_id": case.source_id},
                    top_k=k,
                )
                elapsed_ms = int((time.monotonic() - t0) * 1000)
                if json_dir is not None:
                    payload = _docs_to_k20_payload(list(docs))
                    jp = json_dir / f"{case.case_id}.k20.json"
                    jp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                first_rank = _first_hit_rank(docs=docs, must_have_quotes=case.must_have_quotes)
                rows.append(
                    {
                        "case_id": case.case_id,
                        "source_id": case.source_id,
                        "k": k,
                        "elapsed_ms": elapsed_ms,
                        "hit_rate": 1 if first_rank is not None else 0,
                        "first_hit_rank": first_rank or "",
                        "mrr": round((1.0 / first_rank) if first_rank else 0.0, 6),
                    },
                )

            with out_path.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(
                    f,
                    fieldnames=[
                        "case_id",
                        "source_id",
                        "k",
                        "elapsed_ms",
                        "hit_rate",
                        "first_hit_rank",
                        "mrr",
                    ],
                )
                w.writeheader()
                for r in rows:
                    w.writerow(r)
        finally:
            await close_cache()

    asyncio.run(_amain())


if __name__ == "__main__":
    main()

