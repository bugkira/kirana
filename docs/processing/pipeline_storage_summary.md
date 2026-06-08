# Пайплайн → хранилища (сводка)

Краткое описание того, **куда** попадают данные после обработки документа. Нормативный код: `src/kirana/processing/steps/storage_step.py`, `save_chunks_and_summaries_for_raptor`, пайплайн в `src/kirana/processing/pipeline.py`.

## Два этапа сохранения

1. **Перед RAPTOR** — `save_chunks_and_summaries_for_raptor()`  
   Чанки в PostgreSQL, резюме чанков в Elasticsearch (подготовка к иерархической суммаризации).

2. **После векторизации (и опционально NER/Coref)** — `save_processed_data()`  
   Полное сохранение: метаданные чанков в PG, тексты чанков в ES, векторы чанков в Qdrant, резюме в ES; при полном режиме пайплайна — сущности и упоминания (если в зависимости переданы репозитории).

## PostgreSQL (кратко)

- `source_documents`, `processed_documents`, `structural_units`, `chunks`
- При включённом пути NER/Coref и переданных репозиториях: `entities`, `named_entity_mentions`
- Модель `internal_links` в PostgreSQL может существовать в схеме; фактическое заполнение из пайплайна зависит от вызова `storage_step` и передачи `link_repo` — сверяйте с `src/kirana/processing/steps/storage_step.py`

## Elasticsearch

- Индекс **`chunks`** — полнотекст чанков (BM25 для гибридного поиска)
- Индекс **`summaries`** — резюме чанков и резюме структурных единиц (RAPTOR)

## Qdrant

- Одна коллекция (имя из конфига пайплайна) для **чанков** и при полном режиме — для **юнитов**:
  - чанки: вектор по тексту чанка;
  - юниты: вектор по **тексту RAPTOR-резюме** юнита (шаг 8.5 после RAPTOR);
  - в payload — дискриминатор `object_type` и поля для связи с документом/юнитом.

## Связанные документы

- Шаги пайплайна (включая RAPTOR и 8.5): [steps/README.md](steps/README.md)
- RAG retrieval (фильтр по `object_type=chunk`): [../rag/retrieval.md](../rag/retrieval.md)
- Модели БД: [../database/README.md](../database/README.md)
