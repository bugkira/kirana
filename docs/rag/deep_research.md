# Режим Deep Research (многошаговый RAG)

Режим **deep research** — это отдельный оркестратор поверх той же RAG-цепочки: планирование подзадач, retrieval по задачам, чтение evidence с **quote gate**, verifier, при необходимости replan, затем синтез ответа в том же контракте, что и линейный RAG.

## Код (точки входа)

| Компонент | Путь |
|-----------|------|
| HTTP-слой, сбор зависимостей, вызов оркестратора | `src/kirana/api/routers/rag.py` (`_invoke_deep_research`) |
| Оркестратор цикла | `src/kirana/assistant/deep_research/orchestrator.py` |
| Схемы состояния и опций | `src/kirana/assistant/deep_research/schemas.py` |
| Узлы (planner, reader, verifier, quote_gate, …) | `src/kirana/assistant/deep_research/nodes/` |

Retrieval внутри режима использует тот же обогащённый путь, что и линейный RAG (проекции запроса, expander, иерархический контекст — по флагам и переданным зависимостям).

## Запрос API

В теле `POST /api/v1/rag/query` задаётся переключение в deep research и опции (см. схему `RAGQueryRequest` в `src/kirana/api/schemas.py` и `DeepResearchModeOptions`).

## Отладка

При включённой отладке в ответ могут попадать расширенные поля трассировки состояния (см. поля ответа и дампы в `orchestrator.py` / схемах).

## См. также

- [generation.md](generation.md) — контракт ответа, валидация, `status`
- [augmented.md](augmented.md) — очистка запроса, расширение контекста
