# Инфраструктура Kirana

Полная инфраструктура для запуска проекта Kirana с использованием Docker Compose.

## 📋 Содержание

- [Быстрый старт](#быстрый-старт)
- [Структура](#структура)
- [Сервисы](#сервисы)
- [Переменные окружения](#переменные-окружения)
- [Управление](#управление)
- [Мониторинг](#мониторинг)
- [Окружения](#окружения)
- [Troubleshooting](#troubleshooting)

## 🚀 Быстрый старт

### 1. Первоначальная настройка

```bash
# Из корня проекта
make -C src/kirana/infra setup
# или
./src/kirana/infra/scripts/setup.sh
```

Это создаст файл `.env` из шаблона `src/kirana/infra/env.example`.

### 2. Настройка переменных окружения

Отредактируйте файл `.env` в корне проекта и заполните необходимые переменные:

```bash
# Обязательные переменные
POSTGRES_PASSWORD=your_secure_password
OPENAI_API_KEY=your_openai_api_key

# Опциональные (если используете)
ELASTICSEARCH_API_KEY=...
QDRANT_API_KEY=...
```

### 3. Запуск инфраструктуры

```bash
# Из корня проекта
make -C src/kirana/infra start
# или
./src/kirana/infra/scripts/start.sh
```

### 4. Применение миграций

```bash
make -C src/kirana/infra migrate
# или
./src/kirana/infra/scripts/migrate.sh
```

### 5. Проверка работоспособности

```bash
make -C src/kirana/infra health-check
# или
./src/kirana/infra/scripts/health-check.sh
```

### Снимки стенда (PostgreSQL, опционально ES)

`scripts/stand_snapshot.py save --label <имя>` — дамп PG в `stand-backups/<имя>/`; `--export-es` добавляет индексы Elasticsearch.  
`restore --label <имя> --yes` — восстановление; `--import-es` заливает ES из снимка. Qdrant — отдельно (`--trigger-qdrant-snapshot` при save).

### Опционально: локальная MediaWiki (четвёртая ось «википедии»)

Поднимается отдельным профилем Compose (`wiki`), не мешает обычному `make start`. Подробности: [mediawiki_local.md](mediawiki_local.md).

```bash
make -C src/kirana/infra wiki-up
```

Используется тот же `.env`, что и для инфры (`src/kirana/.env` после `make setup`). Образец переменных — блок MediaWiki в `src/kirana/infra/env.example`. Первичная настройка вики выполняется контейнером `mediawiki-install` (`php maintenance/run.php install`), веб-мастер не обязателен.

## 📁 Структура

```
src/kirana/infra/
├── docker/
│   ├── Dockerfile.api          # Dockerfile для FastAPI
│   ├── Dockerfile.worker       # Dockerfile для Celery worker
│   └── docker-compose.yml      # Основной compose файл
│
├── environments/
│   ├── development/            # Development окружение
│   ├── staging/                # Staging окружение
│   ├── production/             # Production окружение
│   └── testing/                # Testing окружение
│
├── monitoring/
│   └── prometheus/
│       └── prometheus.yml      # Конфигурация Prometheus
│
├── scripts/
│   ├── start.sh                # Запуск всех сервисов
│   ├── stop.sh                 # Остановка
│   ├── restart.sh              # Перезапуск
│   ├── logs.sh                 # Просмотр логов
│   ├── migrate.sh              # Миграции Alembic
│   ├── setup.sh                # Первичная настройка
│   └── health-check.sh         # Проверка здоровья
│
├── env.example                  # Шаблон переменных окружения
├── Makefile                     # Удобные команды
└── README.md                    # Эта документация
```

## 🐳 Сервисы

Инфраструктура включает следующие сервисы:

### Инфраструктура

- **postgres** — PostgreSQL 15 (основная БД)
- **elasticsearch** — Elasticsearch 8.11.1 (полнотекстовый поиск)
- **qdrant** — Qdrant v1.8.1 (векторная БД)
- **rabbitmq** — RabbitMQ 3.12-management (брокер сообщений для Celery)
- **redis** — Redis 7.2 (кэш и Celery backend)

### Приложение

- **api** — FastAPI приложение
- **celery-worker** — Celery worker для асинхронной обработки
- **flower** — Мониторинг Celery (веб-интерфейс)

### Мониторинг

- **prometheus** — Prometheus сервер для сбора метрик
- **postgres-exporter** — Экспортер метрик PostgreSQL
- **redis-exporter** — Экспортер метрик Redis
- **elasticsearch-exporter** — Экспортер метрик Elasticsearch

**Итого: 13 сервисов**

## 🔧 Переменные окружения

Все настройки вынесены в переменные окружения. Основные переменные:

### Порты

```bash
API_PORT=8000              # Порт FastAPI
METRICS_PORT=8001          # Порт для Prometheus метрик
POSTGRES_PORT=5432         # Порт PostgreSQL
ELASTICSEARCH_PORT=9200    # Порт Elasticsearch
QDRANT_REST_PORT=6333      # Проброс REST API Qdrant на хост (контейнер :6333)
QDRANT_GRPC_PORT=6334      # Проброс gRPC Qdrant на хост (контейнер :6334)
REDIS_PORT=6379            # Порт Redis
RABBITMQ_AMQP_PORT=5672    # Порт RabbitMQ AMQP
RABBITMQ_MGMT_PORT=15672   # Порт RabbitMQ Management
FLOWER_PORT=5555           # Порт Flower
PROMETHEUS_PORT=9090       # Порт Prometheus
```

### Базы данных

```bash
POSTGRES_USER=admin
POSTGRES_PASSWORD=admin
POSTGRES_DB=db
```

### API ключи

```bash
OPENAI_API_KEY=your_key_here
ELASTICSEARCH_API_KEY=...
QDRANT_API_KEY=...
```

Полный список переменных см. в `src/kirana/infra/env.example`.

## 🎮 Управление

### Makefile команды

```bash
# Из корня проекта
make -C src/kirana/infra help          # Показать справку
make -C src/kirana/infra setup         # Первоначальная настройка
make -C src/kirana/infra start         # Запустить все сервисы
make -C src/kirana/infra stop          # Остановить все сервисы
make -C src/kirana/infra restart       # Перезапустить все сервисы
make -C src/kirana/infra logs          # Просмотр логов всех сервисов
make -C src/kirana/infra logs SERVICE=api  # Просмотр логов конкретного сервиса
make -C src/kirana/infra migrate       # Применить миграции
make -C src/kirana/infra health-check  # Проверить здоровье сервисов
make -C src/kirana/infra build         # Пересобрать Docker образы
make -C src/kirana/infra clean         # Остановить и удалить все (включая volumes)
make -C src/kirana/infra ps            # Показать статус сервисов
```

### Прямые скрипты

```bash
./src/kirana/infra/scripts/start.sh
./src/kirana/infra/scripts/stop.sh
./src/kirana/infra/scripts/restart.sh
./src/kirana/infra/scripts/logs.sh [SERVICE]
./src/kirana/infra/scripts/migrate.sh
./src/kirana/infra/scripts/setup.sh
./src/kirana/infra/scripts/health-check.sh
```

### Docker Compose напрямую

```bash
cd src/kirana/infra/docker
docker-compose --env-file ../../../../.env up -d
docker-compose --env-file ../../../../.env down
docker-compose --env-file ../../../../.env logs -f [SERVICE]
```

## 📊 Мониторинг

### Доступные интерфейсы

После запуска инфраструктуры доступны следующие интерфейсы:

- **API**: http://localhost:8000
- **API Docs**: http://localhost:8000/docs
- **API Metrics**: http://localhost:8001/metrics
- **Flower**: http://localhost:5555
- **Prometheus**: http://localhost:9090
- **RabbitMQ Management**: http://localhost:15672 (guest/guest)

### Prometheus метрики

Prometheus собирает метрики из:

- **FastAPI** — метрики приложения (запросы, длительность, ошибки)
- **PostgreSQL** — метрики БД (соединения, запросы, размер БД)
- **Redis** — метрики кэша (использование памяти, операции)
- **Elasticsearch** — метрики поиска (кластер, индексы, шарды)

### Запросы к Prometheus

Примеры запросов:

```promql
# Количество запросов к API
rate(kirana_api_requests_total[5m])

# Длительность обработки документов
histogram_quantile(0.95, kirana_processing_duration_seconds_bucket)

# Использование памяти Redis
redis_memory_used_bytes
```

## 🌍 Окружения

Инфраструктура поддерживает разные окружения:

- **development** — для локальной разработки
- **staging** — для тестирования перед production
- **production** — для production окружения
- **testing** — для интеграционных тестов

Каждое окружение имеет свой `docker-compose.override.yml` и `.env` файл.

### Использование окружений

```bash
# Development (по умолчанию)
make -C src/kirana/infra start

# Staging
cd src/kirana/infra/environments/staging
docker-compose -f ../../docker/docker-compose.yml -f docker-compose.staging.yml up -d

# Production
cd src/kirana/infra/environments/production
docker-compose -f ../../docker/docker-compose.yml -f docker-compose.prod.yml up -d
```

## 🔍 Troubleshooting

### Проблема: Порты заняты

**Решение**: Измените порты в `.env` файле:

```bash
API_PORT=8001
POSTGRES_PORT=5433
# и т.д.
```

### Проблема: Сервис не запускается

**Решение**: Проверьте логи:

```bash
make -C src/kirana/infra logs SERVICE=api
# или
./src/kirana/infra/scripts/logs.sh api
```

### Проблема: Миграции не применяются

**Решение**: Убедитесь, что PostgreSQL запущен и доступен:

```bash
make -C src/kirana/infra health-check
```

### Проблема: Prometheus не собирает метрики

**Решение**: Проверьте конфигурацию Prometheus:

```bash
# Проверка конфигурации
docker exec kirana-prometheus promtool check config /etc/prometheus/prometheus.yml

# Просмотр логов
make -C src/kirana/infra logs SERVICE=prometheus
```

### Проблема: Celery worker не обрабатывает задачи

**Решение**: Проверьте подключение к RabbitMQ и Redis:

```bash
# Проверка RabbitMQ
curl http://localhost:15672/api/overview

# Проверка Redis
docker exec kirana-redis redis-cli ping

# Просмотр логов worker
make -C src/kirana/infra logs SERVICE=celery-worker
```

## 📝 Дополнительная информация

- [План инфраструктуры](PLAN.md)
- [Безопасность и управление секретами](SECURITY.md)
- [Документация проекта](../README.md)
- [Документация API](../api.md)
- [Документация Tasks](../tasks.md)
