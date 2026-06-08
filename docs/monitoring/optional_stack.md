# Опциональный стек наблюдаемости (не в стандартном Compose)

Основной `docker-compose` в `src/kirana/infra/docker/` поднимает приложение и зависимости (PostgreSQL, Elasticsearch, Qdrant, RabbitMQ, Redis, API, Celery, Flower, Streamlit). **Prometheus, Grafana, Loki, Jaeger, Promtail** в этот compose по умолчанию **не входят** — чтобы не раздувать стек для повседневной разработки.

## Что уже есть в репозитории

| Компонент | Где |
|-----------|-----|
| Метрики приложения (формат Prometheus) | Эндпоинт `/metrics/`, отдельный порт `metrics_port` в настройках; `src/kirana/core/metrics.py`, метрики Celery в `src/kirana/tasks/app.py` |
| OpenTelemetry → Jaeger | Инициализация в `src/kirana/api/main.py`, экспорт на `http://jaeger:4317` (при отсутствии Jaeger — предупреждение в логе, приложение работает) |
| Flower | Сервис в основном compose (очереди Celery) |
| Готовые конфиги | `src/kirana/infra/monitoring/`: Prometheus (`prometheus.yml`, `alerts.yml`), Grafana (provisioning, дашборды), Promtail для Loki |

## Чеклист при подключении полного стека

1. Добавить сервис **Prometheus**, смонтировать `src/kirana/infra/monitoring/prometheus/prometheus.yml`.
2. Добавить **Grafana** с provisioning из `src/kirana/infra/monitoring/grafana/`.
3. Добавить **Loki** и **Promtail** (конфиг `src/kirana/infra/monitoring/promtail/promtail-config.yml`).
4. Добавить **Jaeger** с OTLP gRPC на порту 4317 (как ожидает код API).
5. При необходимости — экспортеры БД и отдельный `docker-compose` или профиль только для мониторинга.

В `environments/production/docker-compose.prod.yml` могут быть намёки на прод-ограничения (например, restart для Prometheus); сами сервисы нужно объявить в используемом compose-файле.

## См. также

- [monitoring/README.md](README.md) — обзор мониторинга в проекте
