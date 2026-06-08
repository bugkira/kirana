# src/kirana/api/routers/root.py

from fastapi import APIRouter
from fastapi.responses import HTMLResponse

from kirana.api.pages import get_documentation_html
from kirana.config import settings

router = APIRouter(tags=["root"])


@router.get("/")
async def root() -> dict[str, str]:
    """Корневой endpoint."""
    return {
        "name": settings.api_title,
        "version": settings.api_version,
        "description": settings.api_description,
        "docs_url": "/docs",
        "documentation_page": "/documentation",
        "health_url": "/api/v1/health",
    }


@router.get("/documentation", response_class=HTMLResponse)
async def documentation_page() -> HTMLResponse:
    """Страница с документацией и ссылками на Swagger и MkDocs."""
    html_content = get_documentation_html(
        mkdocs_url=settings.mkdocs_url,
        api_title=settings.api_title,
        api_version=settings.api_version,
    )
    return HTMLResponse(content=html_content.strip())
