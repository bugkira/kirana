"""A/B/C comparison: hybrid RAG (A) vs LightRAG sidecar (B) vs graph-expanded RAG (C).

Mode A — standard hybrid RAG (Qdrant + Elasticsearch + RRF), same as run_search_ablation_eval.
Mode B — LightRAG sidecar (HTTP POST to the running container on port 18080).
Mode C — hybrid RAG + 1-hop entity_relations expansion (requires retriever-level
         implementation; currently NOT available — the ETL populates entity_relations
         but the retriever does not use them for expansion).

Metrics: HR@k, MRR@k for k in {1, 3, 5, 7, 10}.
Golden set: golden_cases.json with gold_chunk_id per case.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import UUID

import httpx

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))


K_VALUES = (1, 3, 5, 7, 10)
MODES = ("A_hybrid_rag", "B_lightrag", "C_graph_rag")


@dataclass(frozen=True)
class EvalCase:
    case_id: str
    source_id: str
    question: str
    gold_chunk_id: str


@dataclass
class CaseResult:
    mode: str
    case_id: str
    question: str
    gold_chunk_id: str
    gold_rank: int | None = None
    returned_chunk_ids: list[str] = field(default_factory=list)
    elapsed_ms: int = 0
    error: str | None = None


def _load_dotenv_if_present(path: Path) -> None:
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _load_cases(path: Path) -> list[EvalCase]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    cases: list[EvalCase] = []
    for row in raw:
        gold = str(row.get("gold_chunk_id") or "").strip()
        if not gold:
            continue
        cases.append(
            EvalCase(
                case_id=str(row["case_id"]),
                source_id=str(row["source_id"]),
                question=str(row["question"]),
                gold_chunk_id=gold,
            )
        )
    return cases


def _rank_of_gold(chunk_ids: list[str], gold: str) -> int | None:
    for idx, cid in enumerate(chunk_ids, start=1):
        if cid == gold:
            return idx
    return None


def _hr(ranks: list[int | None], k: int) -> float:
    if not ranks:
        return 0.0
    return sum(1 for r in ranks if r is not None and r <= k) / len(ranks)


def _mrr(ranks: list[int | None], k: int) -> float:
    if not ranks:
        return 0.0
    return sum((1.0 / r) if r is not None and r <= k else 0.0 for r in ranks) / len(ranks)


# ---------------------------------------------------------------------------
# Mode A: direct HybridRetriever (same approach as run_search_ablation_eval)
# ---------------------------------------------------------------------------

async def _build_retriever(*, graph_expand: bool = False) -> Any:
    """Build HybridRetriever (reranker=None, RRF only)."""
    from kirana.rag.retriever import HybridRetriever
    from kirana.rag.graph_context_retrieval import GraphContextSearcher

    from kirana.database.elastic_search.client import ElasticsearchClient
    from kirana.database.qdrant.client import VectorDBClient
    from kirana.processing.vectorizers.vectorizer_factory import build_embedding_vectorizer
    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

    es = ElasticsearchClient(hosts=[os.environ.get("ELASTICSEARCH_URL", "http://127.0.0.1:9200")])
    qdrant = VectorDBClient(
        host=os.environ.get("QDRANT_HOST", "127.0.0.1"),
        port=int(os.environ.get("QDRANT_PORT", "6333")),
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

    graph_searcher = None
    graph_session_factory = None
    if graph_expand:
        db_url = os.environ.get("DATABASE_URL") or os.environ.get("POSTGRES_URL")
        if db_url:
            engine = create_async_engine(db_url, echo=False)
            graph_session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
            graph_searcher = GraphContextSearcher(
                embedding_vectorizer=embedding,
                relation_score_threshold=float(os.environ.get("RAG_GRAPH_RELATION_SCORE_THRESHOLD", "0.25")),
                dense_entity_threshold=float(os.environ.get("RAG_GRAPH_DENSE_ENTITY_THRESHOLD", "0.75")),
            )

    graph_min_slots = int(os.environ.get("RAG_GRAPH_MIN_GUARANTEED_SLOTS", "3"))

    return HybridRetriever(
        vector_db_client=qdrant,
        es_client=es,
        embedding_vectorizer=embedding,
        qdrant_collection_name=os.environ.get("QDRANT_COLLECTION_NAME", "kirana_chunks_default"),
        top_k_vector=int(os.environ.get("RAG_TOP_K_VECTOR", "20")),
        top_k_text=int(os.environ.get("RAG_TOP_K_TEXT", "20")),
        top_k_candidates=int(os.environ.get("RAG_TOP_K_CANDIDATES", "40")),
        reranker=None,
        graph_context_searcher=graph_searcher,
        graph_session_factory=graph_session_factory,
        graph_min_guaranteed_slots=graph_min_slots if graph_expand else 0,
    )


async def _close_retriever(retriever: Any) -> None:
    for attr in ("_vector_db_client", "_es_client"):
        client = getattr(retriever, attr, None)
        close_fn = getattr(client, "close", None)
        if close_fn is not None:
            await close_fn()


def _extract_chunk_ids_from_docs(docs: list[Any]) -> list[str]:
    ids: list[str] = []
    for doc in docs:
        meta = getattr(doc, "metadata", {}) or {}
        cid = str(meta.get("chunk_id") or "")
        if cid:
            ids.append(cid)
    return ids


async def _run_mode_a(
    retriever: Any,
    case: EvalCase,
    top_k: int,
    *,
    graph_expand: bool = False,
) -> CaseResult:
    t0 = time.monotonic()
    mode = "C_graph_rag" if graph_expand else "A_hybrid_rag"
    try:
        docs = await retriever.aget_relevant_documents(
            case.question,
            filter_metadata={"source_id": case.source_id},
            top_k=top_k,
            graph_expand=graph_expand,
        )
        elapsed = int((time.monotonic() - t0) * 1000)
        chunk_ids = _extract_chunk_ids_from_docs(list(docs))
        rank = _rank_of_gold(chunk_ids, case.gold_chunk_id)
        return CaseResult(
            mode=mode,
            case_id=case.case_id,
            question=case.question,
            gold_chunk_id=case.gold_chunk_id,
            gold_rank=rank,
            returned_chunk_ids=chunk_ids,
            elapsed_ms=elapsed,
        )
    except Exception as exc:
        elapsed = int((time.monotonic() - t0) * 1000)
        return CaseResult(
            mode=mode,
            case_id=case.case_id,
            question=case.question,
            gold_chunk_id=case.gold_chunk_id,
            elapsed_ms=elapsed,
            error=repr(exc),
        )


# ---------------------------------------------------------------------------
# Mode B: LightRAG sidecar via HTTP
# ---------------------------------------------------------------------------

async def _run_mode_b(
    client: httpx.AsyncClient,
    case: EvalCase,
    top_k: int,
) -> CaseResult:
    """Query LightRAG sidecar.

    LightRAG returns ``response`` + ``references`` (file_path, no Kirana chunk_ids).
    Chunk-level HR/MRR against Kirana gold_chunk_ids is structurally impossible.
    We still record the response to document that the sidecar is reachable and generates answers.
    """
    t0 = time.monotonic()
    payload: dict[str, Any] = {"query": case.question, "top_k": top_k}
    try:
        resp = await client.post("/query", json=payload, timeout=60.0)
        elapsed = int((time.monotonic() - t0) * 1000)
        resp.raise_for_status()
        data = resp.json()
        answer_text = str(data.get("response") or "")
        refs = data.get("references") or []
        ref_files = [str(r.get("file_path") or "") for r in refs if isinstance(r, dict)]
        return CaseResult(
            mode="B_lightrag",
            case_id=case.case_id,
            question=case.question,
            gold_chunk_id=case.gold_chunk_id,
            gold_rank=None,
            returned_chunk_ids=ref_files,
            elapsed_ms=elapsed,
        )
    except Exception as exc:
        elapsed = int((time.monotonic() - t0) * 1000)
        return CaseResult(
            mode="B_lightrag",
            case_id=case.case_id,
            question=case.question,
            gold_chunk_id=case.gold_chunk_id,
            elapsed_ms=elapsed,
            error=repr(exc),
        )


# ---------------------------------------------------------------------------
# Summary and output
# ---------------------------------------------------------------------------

def _build_summary(results: list[CaseResult]) -> dict[str, Any]:
    by_mode: dict[str, list[int | None]] = defaultdict(list)
    for r in results:
        if r.error is None:
            by_mode[r.mode].append(r.gold_rank)

    summary: dict[str, Any] = {}
    for mode in sorted(by_mode):
        ranks = by_mode[mode]
        summary[mode] = {
            "n": len(ranks),
            **{f"hr_at_{k}": round(_hr(ranks, k), 4) for k in K_VALUES},
            **{f"mrr_at_{k}": round(_mrr(ranks, k), 4) for k in K_VALUES},
        }
    return summary


def _build_per_source_summary(
    results: list[CaseResult],
    cases: list[EvalCase],
) -> dict[str, dict[str, Any]]:
    """HR/MRR@k grouped by source_id (for A vs C per novel)."""
    case_source = {c.case_id: c.source_id for c in cases}
    by_mode_source: dict[tuple[str, str], list[int | None]] = defaultdict(list)
    for r in results:
        if r.error is not None:
            continue
        sid = case_source.get(r.case_id, "?")
        by_mode_source[(r.mode, sid)].append(r.gold_rank)

    out: dict[str, dict[str, Any]] = {}
    for (mode, sid), ranks in sorted(by_mode_source.items()):
        out.setdefault(sid, {})[mode] = {
            "n": len(ranks),
            **{f"hr_at_{k}": round(_hr(ranks, k), 4) for k in K_VALUES},
            **{f"mrr_at_{k}": round(_mrr(ranks, k), 4) for k in K_VALUES},
        }
    return out


def _print_table(summary: dict[str, Any]) -> None:
    header = f"{'Mode':<20}"
    for k in K_VALUES:
        header += f" HR@{k:<3} MRR@{k:<3}"
    header += "   n"
    print(header)
    print("-" * len(header))
    for mode, metrics in sorted(summary.items()):
        line = f"{mode:<20}"
        for k in K_VALUES:
            hr = metrics.get(f"hr_at_{k}", 0.0)
            mrr = metrics.get(f"mrr_at_{k}", 0.0)
            line += f" {hr:.3f}  {mrr:.3f} "
            if k < max(K_VALUES):
                line += " "
        line += f" {metrics['n']:>3}"
        print(line)


async def run(args: argparse.Namespace) -> None:
    _load_dotenv_if_present(_ROOT / ".env")
    _load_dotenv_if_present(Path(__file__).resolve().parent / ".env")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cases = _load_cases(Path(args.golden_cases))
    print(f"Loaded {len(cases)} golden cases")

    from kirana.core.cache import close_cache, init_cache
    await init_cache()

    results: list[CaseResult] = []
    retriever = None

    try:
        # --- Mode A ---
        if "A" in args.modes:
            print("\n=== Mode A: Hybrid RAG (Qdrant + ES + RRF) ===")
            try:
                retriever = await _build_retriever(graph_expand=False)
                for idx, case in enumerate(cases, 1):
                    print(f"  [A {idx}/{len(cases)}] {case.question[:80]}")
                    r = await _run_mode_a(retriever, case, top_k=args.top_k)
                    results.append(r)
                    if r.error:
                        print(f"    ERROR: {r.error}")
                    else:
                        print(f"    rank={r.gold_rank} chunks={len(r.returned_chunk_ids)} {r.elapsed_ms}ms")
            except Exception as exc:
                print(f"  Mode A init failed: {exc!r}")
            finally:
                if retriever:
                    await _close_retriever(retriever)

        # --- Mode B ---
        if "B" in args.modes:
            lightrag_url = args.lightrag_url
            print(f"\n=== Mode B: LightRAG sidecar ({lightrag_url}) ===")
            async with httpx.AsyncClient(base_url=lightrag_url) as client:
                try:
                    health = await client.get("/health", timeout=5.0)
                    print(f"  LightRAG health: {health.status_code}")
                except Exception as exc:
                    print(f"  LightRAG unreachable: {exc!r}")

                for idx, case in enumerate(cases, 1):
                    print(f"  [B {idx}/{len(cases)}] {case.question[:80]}")
                    r = await _run_mode_b(client, case, top_k=args.top_k)
                    results.append(r)
                    if r.error:
                        print(f"    ERROR: {r.error}")
                    else:
                        print(f"    rank={r.gold_rank} chunks={len(r.returned_chunk_ids)} {r.elapsed_ms}ms")

        # --- Mode C ---
        if "C" in args.modes:
            print("\n=== Mode C: Hybrid RAG + graph context (local + global entity_relations) ===")
            try:
                retriever = await _build_retriever(graph_expand=True)
                for idx, case in enumerate(cases, 1):
                    print(f"  [C {idx}/{len(cases)}] {case.question[:80]}")
                    r = await _run_mode_a(retriever, case, top_k=args.top_k, graph_expand=True)
                    results.append(r)
                    if r.error:
                        print(f"    ERROR: {r.error}")
                    else:
                        print(f"    rank={r.gold_rank} chunks={len(r.returned_chunk_ids)} {r.elapsed_ms}ms")
            except Exception as exc:
                print(f"  Mode C init failed: {exc!r}")
            finally:
                if retriever:
                    await _close_retriever(retriever)

    finally:
        await close_cache()

    summary = _build_summary(results)
    per_source = _build_per_source_summary(results, cases)

    print("\n" + "=" * 72)
    print("RESULTS")
    print("=" * 72)
    _print_table(summary)

    if per_source:
        print("\nPer source_id (HR@10 / MRR@10):")
        for sid, modes in per_source.items():
            parts = []
            for mode in sorted(modes):
                m = modes[mode]
                parts.append(f"{mode}: HR@10={m.get('hr_at_10', 0):.3f} MRR@10={m.get('mrr_at_10', 0):.3f} n={m['n']}")
            print(f"  {sid}: " + " | ".join(parts))

    errors = [
        {"mode": r.mode, "case_id": r.case_id, "error": r.error}
        for r in results
        if r.error
    ]
    if errors:
        print(f"\nErrors: {len(errors)}")
        for e in errors:
            print(f"  {e['mode']} / {e['case_id']}: {e['error']}")

    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "modes_requested": args.modes,
        "golden_cases_file": str(args.golden_cases),
        "top_k": args.top_k,
        "total_results": len(results),
        "total_errors": len(errors),
        "summary": summary,
        "per_source_summary": per_source,
        "results": [
            {
                "mode": r.mode,
                "case_id": r.case_id,
                "question": r.question,
                "gold_chunk_id": r.gold_chunk_id,
                "gold_rank": r.gold_rank,
                "returned_chunk_ids": r.returned_chunk_ids,
                "elapsed_ms": r.elapsed_ms,
                "error": r.error,
            }
            for r in results
        ],
        "errors": errors,
        "mode_c_note": (
            "Mode C: hybrid RRF + graph-context leg from entity_relations "
            "(local incident edges + global relation scoring, dense entity linking)."
        ),
    }

    out_path = out_dir / "lightrag_comparison_results.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nFull results: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="A/B/C RAG comparison eval")
    parser.add_argument(
        "--golden-cases",
        type=Path,
        default=Path(__file__).resolve().parent / "retrieval_eval_all_v3/cases.json",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("autonomous_eval/lightrag_comparison_v2"))
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument(
        "--modes",
        default="A,B,C",
        help="Comma-separated modes to run: A,B,C (default: A,B,C)",
    )
    parser.add_argument(
        "--lightrag-url",
        default="http://127.0.0.1:18080",
        help="LightRAG sidecar base URL",
    )
    args = parser.parse_args()
    args.modes = [m.strip().upper() for m in args.modes.split(",")]
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
