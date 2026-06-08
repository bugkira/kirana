# kirana.evaluation

Библиотечный код для:

1. **Синтетический golden** — выборка чанков из Qdrant по `source_id`, LLM генерирует вопрос и цитаты строго из текста чанка, экспорт в формат `scripts/eval/golden_cases.json`.
2. **DeepEval-контур (опционально)** — вызов `POST /api/v1/rag/query`, метрики retrieval / NDCG / стандартные LLM-метрики DeepEval, сохранение JSON и MLflow.

CLI-обёртки лежат в `scripts/eval/` (`generate_golden_synthetic.py`, `run_kirana_deepeval.py`, `offline_rerank_search_json.py`), чтобы не дублировать пути к `golden_cases.json` и артефактам.

Установка метрик и MLflow:

```bash
poetry install --with evaluation
```

Идеи частично перенесены из внутреннего проекта assist3 (OpenWebUI pipeline eval); промпты и схемы данных — под художественный текст и API Kirana.

Экспорт в формат golden-наборов и CLI: `scripts/eval/`. JSON-прогоны в публичный git не кладутся.
