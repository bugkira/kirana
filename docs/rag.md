# RAG модуль

Система Retrieval-Augmented Generation для поиска и генерации ответов.

## Обзор

RAG модуль объединяет:
- **Гибридный поиск** — векторный (Qdrant) + текстовый (Elasticsearch)
- **Сборку контекста** — нумерованный контекст, расширение соседними чанками, опционально иерархический Markdown-контекст
- **Генерацию + quality gate** — строгий формат ответа (ссылки `[k]`, цитаты `«…»`), валидация и self-refine

## Подробная документация (без кода)

Основные части RAG разнесены по отдельным документам:

- `docs/rag/retrieval.md` — как устроен поиск кандидатов (Qdrant/ES), их объединение (RRF), получение текста, reranking и кэширование
- `docs/rag/augmented.md` — очистка запроса, chit-chat ветка, расширение соседними чанками, иерархический контекст и инварианты нумерации фрагментов
- `docs/rag/generation.md` — вызов LLM, контракт формата, валидация (ссылки/цитаты/логика) и self-refine
- `docs/rag/deep_research.md` — многошаговый режим (оркестратор в `src/kirana/assistant/deep_research/`)

## Структура кода (для навигации)

```
src/kirana/rag/
├── retriever.py             # HybridRetriever (Qdrant + Elasticsearch + RRF)
├── reranker.py              # QwenReranker (cross-encoder)
├── chain.py                 # RAGChain (оркестрация)
├── context_expander.py      # соседние чанки и склейка окон
├── hierarchical_context.py  # иерархический Markdown-контекст + резюме
├── prompts.py               # системные промпты и контракт формата
├── postprocess.py           # валидация + self-refine + предупреждения
└── constants.py             # канонические фразы "нет ответа"
```

Многошаговый RAG (deep research): `src/kirana/assistant/deep_research/`; вход с API — `src/kirana/api/routers/rag.py`.
