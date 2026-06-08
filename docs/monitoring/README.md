# Мониторинг Kirana

## Что доступно при стандартном запуске

После `docker-compose up -d` в `src/kirana/infra/docker` доступны:

| Интерфейс | URL | Описание |
|-----------|-----|----------|
| Streamlit | http://localhost:8501 | Веб-интерфейс: Dashboard, обработка документов, страница «Мониторинг» со ссылками на сервисы и парсингом метрик с API |
| Flower | http://localhost:5555 | Мониторинг Celery (задачи, воркеры) |
| RabbitMQ | http://localhost:15672 | Управление очередями |
| Qdrant | http://localhost:6333/dashboard | Веб-интерфейс векторной БД |
| API Docs | http://localhost:8000/docs | Swagger UI |

**Метрики приложения:** API отдаёт метрики в формате Prometheus на эндпоинте `GET /metrics/` и на отдельном порту `metrics_port` (по умолчанию 8001). Streamlit на странице «Мониторинг» может запрашивать `{API_URL}/metrics/` и отображать часть метрик. Для сбора и дашбордов (Prometheus, Grafana) в стандартный compose сервисы не входят.

## Запуск

```bash
cd src/kirana/infra/docker
docker-compose up -d
```

Streamlit и API стартуют в контейнерах; при необходимости запуск только приложения — см. [README инфраструктуры](../../src/kirana/infra/docker/README.md).

## Планы и опциональный стек

Описание опционального стека (Prometheus, Grafana, Loki, Jaeger) и чеклист внедрения: [optional_stack.md](optional_stack.md).
