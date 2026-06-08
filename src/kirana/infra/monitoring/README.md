# 📊 Мониторинг Kirana

Эта директория содержит конфигурацию для системы мониторинга Kirana.

## 📁 Структура

```
monitoring/
├── grafana/
│   ├── dashboards/              # Grafana дашборды (JSON)
│   │   ├── kirana-overview.json      # Обзор системы
│   │   └── kirana-documents.json     # Обработка документов
│   └── provisioning/            # Конфигурация provisioning
│       ├── dashboards/
│       │   └── dashboards.yml        # Настройка провайдера дашбордов
│       └── datasources/
│           └── prometheus.yml        # Настройка datasource Prometheus
└── prometheus/
    └── prometheus.yml           # Конфигурация Prometheus
```

## 🎯 Компоненты

### Prometheus

**Файл:** `prometheus/prometheus.yml`

**Назначение:** Конфигурация для сбора метрик из различных источников

**Targets (цели сбора метрик):**
- `kirana-api:8001` - метрики API приложения
- `postgres-exporter:9187` - метрики PostgreSQL
- `redis-exporter:9121` - метрики Redis
- `elasticsearch-exporter:9114` - метрики Elasticsearch
- `localhost:9090` - метрики самого Prometheus

**Параметры:**
- `scrape_interval: 15s` - интервал сбора метрик
- `evaluation_interval: 15s` - интервал оценки правил

### Grafana

#### Datasources

**Файл:** `grafana/provisioning/datasources/prometheus.yml`

**Назначение:** Автоматическая настройка источника данных Prometheus

**Параметры:**
- Имя: `Prometheus`
- Тип: `prometheus`
- URL: `http://prometheus:9090`
- По умолчанию: `true`
- Интервал обновления: `15s`

#### Dashboards Provider

**Файл:** `grafana/provisioning/dashboards/dashboards.yml`

**Назначение:** Автоматическая загрузка дашбордов из файлов

**Параметры:**
- Путь: `/etc/grafana/provisioning/dashboards`
- Интервал обновления: `10s`
- Разрешено изменение через UI: `true`

#### Дашборды

##### 1. Kirana - System Overview

**Файл:** `grafana/dashboards/kirana-overview.json`

**UID:** `kirana-overview`

**Описание:** Общий обзор системы Kirana

**Панели:**

1. **API Status** (Stat)
   - Метрика: `up{job="kirana-api"}`
   - Показывает: доступность API

2. **Request Rate** (Stat)
   - Метрика: `rate(http_requests_total{job="kirana-api"}[5m])`
   - Единица: запросов в секунду
   - Показывает: интенсивность запросов

3. **Response Time (p95)** (Stat)
   - Метрика: `histogram_quantile(0.95, rate(http_request_duration_seconds_bucket{job="kirana-api"}[5m]))`
   - Единица: секунды
   - Показывает: 95-й перцентиль времени ответа

4. **Total Documents Processed** (Stat)
   - Метрика: `sum(document_processing_total{job="kirana-api"})`
   - Показывает: количество обработанных документов

5. **API Request Rate by Endpoint** (Time Series)
   - Метрика: `rate(http_requests_total{job="kirana-api"}[5m])`
   - Группировка: по методу и endpoint
   - График: интенсивность запросов по времени

6. **API Response Time** (Time Series)
   - Метрики: p95 и p50
   - График: время ответа по времени

7. **PostgreSQL Connections** (Time Series)
   - Метрика: `pg_stat_database_numbackends{datname="kirana"}`
   - График: активные подключения

8. **Redis Connections** (Time Series)
   - Метрика: `redis_connected_clients`
   - График: подключенные клиенты

9. **Elasticsearch Health** (Time Series)
   - Метрика: `elasticsearch_cluster_health_status{cluster="kirana"}`
   - График: статус кластера

**Интервал обновления:** 10 секунд

##### 2. Kirana - Document Processing

**Файл:** `grafana/dashboards/kirana-documents.json`

**UID:** `kirana-documents`

**Описание:** Мониторинг процесса обработки документов

**Панели:**

1. **Documents Processed** (Stat)
   - Метрика: `sum(document_processing_total{status="completed"})`
   - Цвет: синий

2. **Documents Processing** (Stat)
   - Метрика: `sum(document_processing_total{status="processing"})`
   - Цвет: желтый

3. **Documents Failed** (Stat)
   - Метрика: `sum(document_processing_total{status="failed"})`
   - Цвет: красный

4. **Avg Processing Time** (Stat)
   - Метрика: `avg(document_processing_duration_seconds)`
   - Единица: секунды

5. **Documents by Status** (Time Series)
   - Метрика: `sum by(status) (document_processing_total)`
   - График: stacked area
   - Группировка: по статусу

6. **Processing Duration** (Time Series)
   - Метрики: p95 и p50
   - График: время обработки

7. **Chunks Created** (Time Series)
   - Метрика: `sum(chunks_created_total)`
   - График: общее количество чанков

8. **Celery Task Rate** (Time Series)
   - Метрика: `rate(celery_tasks_total{job="kirana-api"}[5m])`
   - Группировка: по имени задачи

**Интервал обновления:** 10 секунд

## 🚀 Использование

### Запуск

Все сервисы мониторинга запускаются автоматически при запуске docker-compose:

```bash
cd src/kirana/infra/docker
docker-compose up -d
```

### Доступ к интерфейсам

- **Prometheus:** http://localhost:9090
- **Grafana:** http://localhost:3000 (admin/admin)

### Просмотр дашбордов

1. Откройте Grafana: http://localhost:3000
2. Войдите (admin/admin)
3. Перейдите в раздел "Dashboards"
4. Выберите:
   - "Kirana - System Overview" для общего обзора
   - "Kirana - Document Processing" для обработки документов

Или напрямую:
- System Overview: http://localhost:3000/d/kirana-overview
- Document Processing: http://localhost:3000/d/kirana-documents

## 🔧 Настройка

### Изменение интервала сбора метрик

Отредактируйте `prometheus/prometheus.yml`:

```yaml
global:
  scrape_interval: 30s  # вместо 15s
```

Перезапустите Prometheus:

```bash
docker-compose restart prometheus
```

### Добавление нового дашборда

1. Создайте JSON файл в `grafana/dashboards/`
2. Используйте существующие дашборды как шаблон
3. Перезапустите Grafana:
   ```bash
   docker-compose restart grafana
   ```

### Добавление нового datasource

1. Создайте YAML файл в `grafana/provisioning/datasources/`
2. Следуйте формату `prometheus.yml`
3. Перезапустите Grafana

### Добавление нового target в Prometheus

Отредактируйте `prometheus/prometheus.yml`:

```yaml
scrape_configs:
  - job_name: 'my-new-service'
    static_configs:
      - targets: ['my-service:9090']
        labels:
          service: 'my-service'
          component: 'custom'
```

## 📊 Метрики

### API метрики (kirana-api)

- `http_requests_total` - всего HTTP запросов (counter)
- `http_request_duration_seconds` - длительность запросов (histogram)
- `document_processing_total` - всего обработано документов (counter)
- `document_processing_duration_seconds` - время обработки (histogram)
- `chunks_created_total` - создано чанков (counter)
- `celery_tasks_total` - выполнено Celery задач (counter)

### PostgreSQL метрики (postgres-exporter)

- `pg_stat_database_numbackends` - активные подключения
- `pg_stat_database_xact_commit` - коммиты транзакций
- `pg_stat_database_blks_read` - прочитано блоков

### Redis метрики (redis-exporter)

- `redis_connected_clients` - подключенные клиенты
- `redis_memory_used_bytes` - использовано памяти
- `redis_commands_processed_total` - обработано команд

### Elasticsearch метрики (elasticsearch-exporter)

- `elasticsearch_cluster_health_status` - статус кластера
- `elasticsearch_indices_docs` - количество документов
- `elasticsearch_indices_store_size_bytes` - размер индексов

## 🔍 Полезные запросы Prometheus

### API метрики

```promql
# Request rate (запросов в секунду)
rate(http_requests_total[5m])

# Response time p95
histogram_quantile(0.95, rate(http_request_duration_seconds_bucket[5m]))

# Error rate (ошибки в секунду)
rate(http_requests_total{status=~"5.."}[5m])
```

### Обработка документов

```promql
# Всего обработано
sum(document_processing_total{status="completed"})

# В обработке сейчас
sum(document_processing_total{status="processing"})

# Среднее время обработки
avg(document_processing_duration_seconds)
```

### База данных

```promql
# PostgreSQL connections
pg_stat_database_numbackends{datname="kirana"}

# Redis memory usage
redis_memory_used_bytes

# Elasticsearch docs count
elasticsearch_indices_docs{index="kirana_chunks"}
```

## 🐛 Устранение проблем

### Grafana не показывает данные

**Проблема:** Панели пустые

**Решение:**
1. Проверьте Prometheus: http://localhost:9090/targets
2. Убедитесь, что все targets "UP"
3. Проверьте datasource в Grafana: Configuration → Data Sources
4. Проверьте метрики API: http://localhost:8001/metrics

### Prometheus не собирает метрики

**Проблема:** Targets показывают "DOWN"

**Решение:**
1. Проверьте логи Prometheus:
   ```bash
   docker-compose logs prometheus
   ```
2. Проверьте, что сервисы запущены:
   ```bash
   docker-compose ps
   ```
3. Проверьте конфигурацию:
   ```bash
   # Валидация конфигурации
   docker-compose exec prometheus promtool check config /etc/prometheus/prometheus.yml
   ```

### Дашборды не загружаются

**Проблема:** Дашборды отсутствуют в Grafana

**Решение:**
1. Проверьте логи Grafana:
   ```bash
   docker-compose logs grafana
   ```
2. Проверьте volumes:
   ```bash
   docker-compose exec grafana ls -la /etc/grafana/provisioning/dashboards
   ```
3. Перезапустите Grafana:
   ```bash
   docker-compose restart grafana
   ```

## 📚 Дополнительные ресурсы

- [Prometheus Query Language](https://prometheus.io/docs/prometheus/latest/querying/basics/)
- [Grafana Dashboard Best Practices](https://grafana.com/docs/grafana/latest/best-practices/best-practices-for-creating-dashboards/)
- [Docker Compose Monitoring](https://docs.docker.com/config/containers/resource_constraints/)

## 🔐 Безопасность

### Изменение пароля Grafana

В `.env` файле:

```env
GRAFANA_ADMIN_USER=admin
GRAFANA_ADMIN_PASSWORD=your_secure_password
```

Или через UI после первого входа.

### Аутентификация Prometheus

Для production рекомендуется добавить базовую аутентификацию или использовать reverse proxy (nginx).

---

**Версия:** 1.0  
**Последнее обновление:** 2024-12-23













