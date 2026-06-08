#!/usr/bin/env python3
"""
Скрипт для тестирования реального запуска пайплайна обработки документа.

Этот скрипт предназначен для интеграционного тестирования пайплайна обработки
с реальными базами данных и сервисами. Для запуска требуется:
- Запущенный PostgreSQL
- Запущенный Elasticsearch
- Запущенный Qdrant
- Опционально: LLM сервер (Ollama или другой OpenAI-совместимый)

Запуск:
    python -m pytest tests/integration/scripts/test_pipeline.py
    или
    python tests/integration/scripts/test_pipeline.py
"""

import asyncio
import logging
import sys
from pathlib import Path

# Добавляем путь к проекту (tests/integration/scripts -> tests -> integration -> tests -> kirana -> src -> корень)
# Путь: test_pipeline.py -> scripts/ -> integration/ -> tests/ -> kirana/ -> src/ -> корень
PROJECT_ROOT = Path(__file__).parent.parent.parent.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

# Настройка логирования для видимости процесса
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    stream=sys.stdout,
    force=True,
)

from kirana.config import settings
from kirana.database.elastic_search.client import ElasticsearchClient
from kirana.database.postgres.repositories import (
    ChunkRepository,
    EntityRepository,
    NamedEntityMentionRepository,
    NerEntityCategoryRepository,
    ProcessedDocumentRepository,
    SourceDocumentRepository,
    StructuralUnitRepository,
)
from kirana.database.postgres.session import db_session_manager
from kirana.database.qdrant.client import VectorDBClient
from kirana.processing.container import PipelineDependencies
from kirana.processing.pipeline import ProcessingPipelineConfig, run_processing_pipeline


async def main() -> None:
    """Основная функция для тестирования пайплайна."""
    # Путь к тестовому файлу (теперь в library/raw/)
    # PROJECT_ROOT уже указывает на корень проекта (где pyproject.toml)
    test_file = PROJECT_ROOT / "src" / "kirana" / "library" / "raw" / "mvp_golden.fb2"

    if not test_file.exists():
        return

    # Инициализация БД (DSN из Settings, в т.ч. POSTGRES_URL из .env)
    postgres_url = settings.postgres_url
    db_session_manager.init(
        db_url=postgres_url,
        pool_size=settings.postgres_pool_size,
        max_overflow=settings.postgres_max_overflow,
        echo_sql=False,
    )

    # Инициализация клиентов
    es_client = ElasticsearchClient(hosts=settings.elasticsearch_hosts)
    vector_db_client = VectorDBClient(
        host=settings.qdrant_host,
        port=settings.qdrant_port,
        api_key=settings.qdrant_api_key,
        timeout=settings.qdrant_timeout,
    )

    # Тот же выбор провайдера, что в Celery (local / ollama / openai)
    try:
        from kirana.tasks.document_processing import _create_llm

        llm = _create_llm()
    except Exception:
        import traceback

        traceback.print_exc()
        llm = None

    # Конфигурация пайплайна
    embedding_model = settings.embedding_model

    pipeline_config = ProcessingPipelineConfig(
        qdrant_chunk_collection_name=settings.qdrant_collection_name,
        chunker_strategy=settings.chunker_strategy,
        chunk_size=500,  # Уменьшаем для теста
        chunk_overlap=50,  # Уменьшаем для теста
        vectorizer_model=embedding_model,
        process_only_chunks=False,  # Включаем полную обработку с RAPTOR
    )

    try:
        # Запуск пайплайна
        async with db_session_manager.get_session() as session:
            source_doc_repo = SourceDocumentRepository(session=session)
            processed_doc_repo = ProcessedDocumentRepository(session=session)
            structural_unit_repo = StructuralUnitRepository(session=session)
            chunk_repo = ChunkRepository(session=session)
            ner_repo = NamedEntityMentionRepository(session=session)
            entity_repo = EntityRepository(session=session)
            ner_category_repo = NerEntityCategoryRepository(session=session)

            dependencies = PipelineDependencies(
                source_doc_repo=source_doc_repo,
                processed_doc_repo=processed_doc_repo,
                structural_unit_repo=structural_unit_repo,
                chunk_pg_repo=chunk_repo,
                es_client=es_client,
                vector_db_client=vector_db_client,
                ner_repo=ner_repo,
                ner_category_repo=ner_category_repo,
                entity_repo=entity_repo,
            )

            import time

            start_time = time.time()
            try:
                source_id, status = await run_processing_pipeline(
                    filepath=str(test_file),
                    pipeline_config=pipeline_config,
                    dependencies=dependencies,
                    tokenizer_instance=None,
                    llm=llm,
                )
                time.time() - start_time
            except Exception:
                time.time() - start_time
                import traceback

                traceback.print_exc()
                raise

            # Проверяем резюме
            if llm:
                # Небольшая задержка для индексации Elasticsearch
                import asyncio

                await asyncio.sleep(0.5)
                # Получаем processed_doc_id
                processed_doc = await processed_doc_repo.get_by_source_id(source_id=source_id)
                if processed_doc:
                    # Ищем резюме чанков
                    chunks = await chunk_repo.list_by_document(
                        processed_doc_id=processed_doc.processed_doc_id
                    )
                    if chunks:
                        found_summaries = 0
                        for chunk in chunks:
                            summaries = await es_client.search_summaries(
                                summarized_object_id=chunk.chunk_id,
                                summarized_object_type="chunk",
                            )
                            if summaries:
                                found_summaries += 1
                                if found_summaries == 1:  # Показываем только первое
                                    pass
                        if found_summaries > 0:
                            pass
                        else:
                            # Показываем chunk_id из PostgreSQL для отладки
                            for chunk in chunks[:3]:
                                pass

                    # Ищем резюме юнитов
                    units = await structural_unit_repo.list_by_document(
                        processed_doc_id=processed_doc.processed_doc_id
                    )
                    if units:
                        summaries = await es_client.search_summaries(
                            summarized_object_id=units[0].unit_id,
                            summarized_object_type="unit",
                        )
                        if summaries:
                            pass
                        else:
                            pass

                    # Проверяем NER сущности
                    await asyncio.sleep(0.5)  # Задержка для индексации

                    # Проверяем сущности в PostgreSQL
                    all_mentions = await ner_repo.list_by_document(
                        processed_doc_id=processed_doc.processed_doc_id
                    )
                    if all_mentions:
                        # Показываем примеры
                        for _mention in all_mentions[:5]:
                            pass

                        # Проверяем индексацию в Elasticsearch
                        await ner_repo.get_distinct_entity_types()

                        # Проверяем агрегацию для единицы
                        if units:
                            unit_entities = await ner_repo.get_aggregated_entities_for_unit(
                                unit_id=units[0].unit_id
                            )
                            if unit_entities:
                                for _entity in unit_entities[:3]:
                                    pass
                    else:
                        pass

    except Exception:
        import traceback

        traceback.print_exc()

    finally:
        # Закрываем соединения
        await vector_db_client.close()
        await es_client.close()


if __name__ == "__main__":
    asyncio.run(main())
