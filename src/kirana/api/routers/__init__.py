# src/kirana/api/routers/__init__.py

from kirana.api.routers.documents import router as documents_router
from kirana.api.routers.entities import router as entities_router
from kirana.api.routers.fandom_wiki import router as fandom_wiki_router
from kirana.api.routers.rag import router as rag_router
from kirana.api.routers.research import router as research_router
from kirana.api.routers.root import router as root_router
from kirana.api.routers.search import router as search_router
from kirana.api.routers.structure import router as structure_router
from kirana.api.routers.summaries import router as summaries_router

__all__ = [
    "documents_router",
    "entities_router",
    "fandom_wiki_router",
    "rag_router",
    "research_router",
    "root_router",
    "search_router",
    "structure_router",
    "summaries_router",
]
