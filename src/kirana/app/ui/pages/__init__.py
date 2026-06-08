"""Streamlit page components."""

from kirana.app.ui.pages.dashboard import page_dashboard
from kirana.app.ui.pages.data_journey import page_data_journey
from kirana.app.ui.pages.documentation import page_documentation
from kirana.app.ui.pages.documents_list import page_documents_list
from kirana.app.ui.pages.entities import page_entities
from kirana.app.ui.pages.monitoring import page_monitoring
from kirana.app.ui.pages.ner_categories import page_ner_categories
from kirana.app.ui.pages.process_document import page_process_document
from kirana.app.ui.pages.rag import page_rag
from kirana.app.ui.pages.search import page_search
from kirana.app.ui.pages.summaries import page_summaries
from kirana.app.ui.pages.wiki import page_wiki
from kirana.app.ui.pages.lightrag_ui import page_lightrag

__all__ = [
    "page_dashboard",
    "page_data_journey",
    "page_documentation",
    "page_documents_list",
    "page_entities",
    "page_monitoring",
    "page_ner_categories",
    "page_process_document",
    "page_rag",
    "page_search",
    "page_summaries",
    "page_wiki",
    "page_lightrag",
]
