# NER и кореференция

NER и coref запускаются в фазе векторизации (после чанкинга): NER заполняет `TextFragment.entities`, coref проставляет `canonical_name` и возвращает `DocumentEntityRegistry`. Запись в PostgreSQL — только в `storage_step.save_processed_data()` при переданных `ner_repo` и `entity_repo` в `PipelineDependencies`.

- **In-memory vs PG:** шаги работают в памяти; без `ner_repo` + `entity_repo` упоминания и `entities` в БД не появятся.
- **Celery:** в `process_document_task` передаются `ner_repo`, `entity_repo` и `ner_category_repo` — при успешном coref сущности и упоминания попадают в PG.
- **Retriever:** `HybridRetriever` фильтрует по `object_type=chunk` и `source_id`/`source_ids`; `entity_id`/`entity_ids` в поиске не используются.
- При **`coref_global_catalog_first_enabled`**: глобальный каталог → linking по чанкам; снимок в `document_global_entity_catalogs` (аудит, `_run_pipeline_phase_final()`).

Код: `src/kirana/processing/pipeline.py`, `ner_step`, `coreference_step`, `storage_step.py`, `GlobalEntityCatalogRepository`.

## LLM-merge дублей каталога (опционально)

После частотного `merge_overlapping_global_catalog_entries` можно включить один LLM-вызов по **топ-N** персонажам (`coref_llm_entity_merge_top_n`, по умолчанию 20): модель предлагает группы `canonical_name`, которые описывают одного персонажа; пайплайн склеивает их и переписывает `canonical_name` в чанках.

| Переменная | По умолчанию |
|------------|--------------|
| `COREF_LLM_ENTITY_MERGE_ENABLED` | `false` |
| `COREF_LLM_ENTITY_MERGE_TOP_N` | `20` |
| `COREF_LLM_ENTITY_MERGE_SCOPE` | `top_n` (`all` — весь каталог персонажей) |
| `COREF_LLM_ENTITY_MERGE_ENTITY_TYPES` | `персонаж`, `PERSON` |

Код: `src/kirana/processing/entity_catalog_llm_merge.py`, вызов из `coreference_step` (глобальный каталог, phase 1/2). Аудит — поле `llm_merge_audit` в `GlobalEntityCatalogSnapshot`.

**Dry-run по уже сохранённому документу** (БД не меняет):

```bash
PYTHONPATH=src poetry run python scripts/run_entity_catalog_llm_merge.py \
  --processed-doc-id <uuid> --top-n 20 --apply-preview

# все персонажи + сравнение с top_n
PYTHONPATH=src poetry run python scripts/run_entity_catalog_llm_merge.py \
  --processed-doc-id <uuid> --compare --save logs/entity_merge_compare.json
```

Для записи в PG нужен повторный прогон coref/storage с `COREF_LLM_ENTITY_MERGE_ENABLED=true`.

## Валидация canonical_name (кириллица, без `_1`)

После coref LLM иногда пишет в `canonical_name` латиницу (`Drake`) или технические id (`Граф_Василевский_1`) — **не из книги**; требуется постобработка или ручная валидация разметки.

- Код: `canonical_name_validation.py`, флаг `COREF_CANONICAL_NAME_VALIDATION_ENABLED` (default `true`).
- На пошаговом coref после реестра вызывается `merge_overlapping_global_catalog_entries`.
