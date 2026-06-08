# src/kirana/rag/__init__.py
"""RAG: retriever, chain, reranker, постобработка."""

from kirana.rag.chain import RAGChain, create_rag_chain
from kirana.rag.retriever import HybridRetriever

__all__ = [
    "HybridRetriever",
    "QwenReranker",
    "RAGChain",
    "create_rag_chain",
]


def __getattr__(name: str):
    if name == "QwenReranker":
        from kirana.rag.reranker import QwenReranker

        return QwenReranker
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)
