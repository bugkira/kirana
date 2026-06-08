# Демо чат-бота по тексту

Скрипт `chatbot_demo.py` загружает короткий рассказ, отправляет его на обработку и задаёт RAG-вопросы, чтобы проверить работу чат-бота.

## Что нужно перед запуском

1. **Сервисы** (локально или в Docker):
   - PostgreSQL, Elasticsearch, Qdrant, Redis (или RabbitMQ для Celery)
   - API: `cd src/kirana && uvicorn kirana.api.main:app --host 0.0.0.0 --port 8000`
   - Celery worker: `cd src/kirana && celery -A kirana.tasks.app worker -l info`

2. **LLM для ответов** — в `.env` в `src/kirana/` задайте, например:
   ```bash
   LLM_PROVIDER=local
   OPENAI_BASE_URL=http://192.168.1.151:1234
   LLM_MODEL_NAME=qwen/qwen3-1.7b
   ```
   (URL без `/v1` — он добавится автоматически.)

## Запуск демо

```bash
cd src/kirana
python scripts/chatbot_demo.py
```

Если API доступен по другому адресу:
```bash
KIRANA_API_URL=http://localhost:8000 python scripts/chatbot_demo.py
```

После успешного прогона можно задавать свои вопросы через:
- **Streamlit**: страница «RAG запросы»
- **API**: `POST /api/v1/rag/query` с телом `{"query": "Ваш вопрос"}`
