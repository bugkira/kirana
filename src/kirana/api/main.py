# src/kirana/api/main.py

from fastapi import APIRouter, FastAPI

# Re-export dependencies for backward compatibility (tests import from main)
from kirana.api.dependencies import (  # noqa: F401
    get_chunk_repo,
    get_db_session,
    get_es_client,
    get_ner_category_repo,
    get_ner_repo,
    get_processed_doc_repo,
    get_rag_chain,
    get_source_doc_repo,
    get_structural_unit_repo,
    get_vector_db_client,
)
from kirana.api.exception_handlers import register_exception_handlers
from kirana.api.health import router as health_router
from kirana.api.lifespan import lifespan
from kirana.api.metrics import router as metrics_router
from kirana.api.middleware import metrics_middleware
from kirana.api.routers import (
    documents_router,
    entities_router,
    fandom_wiki_router,
    rag_router,
    research_router,
    root_router,
    search_router,
    structure_router,
    summaries_router,
)
from kirana.config import settings
from kirana.tasks.document_processing import process_document_task  # noqa: F401 re-export for tests

# ==============================================================================
# FastAPI Application
# ==============================================================================


app = FastAPI(
    title=settings.api_title,
    description=settings.api_description,
    version=settings.api_version,
    lifespan=lifespan,
)

app.middleware("http")(metrics_middleware)
register_exception_handlers(app)

app.include_router(health_router)
app.include_router(metrics_router)

# ==============================================================================
# API v1 routers
# ==============================================================================

api_router = APIRouter(prefix="/api/v1", tags=["api"])
api_router.include_router(documents_router)
api_router.include_router(fandom_wiki_router)
api_router.include_router(search_router)
api_router.include_router(rag_router)
api_router.include_router(summaries_router)
api_router.include_router(structure_router)
api_router.include_router(entities_router)
api_router.include_router(research_router)

app.include_router(api_router)
app.include_router(root_router)
