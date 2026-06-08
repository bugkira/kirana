# Архитектура Kirana (submission)

Краткий обзор для внешнего читателя. Подробности API и модулей — в [`docs/README.md`](README.md). Установка и запуск — в [`README.md`](../README.md).

## Назначение

**Kirana** — RAG-система для анализа художественных книг в замкнутом корпусе: FB2 → пайплайн обработки → индексы (PostgreSQL, Elasticsearch, Qdrant) → гибридный поиск и генерация ответов с привязкой к фрагментам текста.

## Стек

| Слой | Технологии |
|------|------------|
| API / UI | FastAPI, Streamlit |
| Очереди | Celery, RabbitMQ, Redis |
| Хранилища | PostgreSQL, Elasticsearch, Qdrant |
| LLM / embeddings | OpenAI-совместимый API, HuggingFace embeddings, Qwen Reranker |
| NER | GLiNER |
| Инфра | Docker Compose (`src/kirana/infra/docker/`) |

## Поток данных: ingest

MVP принимает **только FB2** — см. [`FB2_INPUT_CONTRACT.md`](FB2_INPUT_CONTRACT.md). Эталон в git: `tests/fixtures/mvp_golden.fb2` (для worker/API — копия в `src/kirana/library/raw/`).

```mermaid
flowchart TB
  subgraph entry [Вход]
    F[Файл .fb2]
    FP[filepath в API или Celery]
  end
  subgraph phase1 [Фаза initial]
    I[initialization]
    P[preprocessing]
    PAR[Fb2Parser]
    DB1[структура в PG]
    CH[chunking]
  end
  subgraph phase2 [Фаза vectorization]
    V[embeddings]
    NER[GLiNER]
    CO[coreference LLM]
    EN[summaries LLM]
  end
  subgraph phase3 [Финал]
    ST[storage PG + ES + Qdrant]
    MC[completed]
  end
  F --> FP --> I --> P --> PAR --> DB1 --> CH
  CH --> V --> NER --> ST
  V --> CO --> ST
  V --> EN --> ST
  ST --> MC
```

## Поток данных: RAG-запрос

```mermaid
flowchart LR
  RQ[POST /rag/query]
  HY[HybridRetriever]
  QD[(Qdrant)]
  ES[(Elasticsearch)]
  RR[Reranker]
  LLM[ответ]
  RQ --> HY
  HY --> QD
  HY --> ES
  HY --> RR --> LLM
```

Объединение векторной и текстовой выдачи — **RRF**; опционально переранжировщик (Qwen). Ограничение корпуса: `filter_metadata.source_id` или `source_ids`.

## Классы данных

| Сущность | Роль |
|----------|------|
| `SourceDocument` | загрузка файла, статус обработки |
| `ProcessedDocument` | логический том после парсинга |
| `StructuralUnit` | иерархия оглавления |
| `Chunk` | единица поиска и цитирования (`chunk_id`) |
| Резюме чанка / RAPTOR | иерархический контекст (RAPTOR вне MVP по умолчанию) |

## Границы MVP

- Парсеры PDF/TXT — заглушки; DOCX/HTML не в реестре.
- RAPTOR выключен при `process_only_chunks=True`.
- NER/coref выполняются в пайплайне; сохранение сущностей в БД и entity-aware retrieval — частично.
- Deep Research — отдельный режим оркестрации (см. [`rag/deep_research.md`](rag/deep_research.md)).

## Eval

Опубликованные метрики — в PDF выпускной работы. Скрипты локального eval — `scripts/eval/`; выходные JSON/CSV в git не кладутся.
