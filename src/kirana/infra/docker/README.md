# Kirana Docker Infrastructure

Инфраструктура для развертывания системы Kirana с использованием Docker Compose.

## Автоматическая настройка учетных записей

При первом запуске инфраструктуры автоматически создаются необходимые учетные записи с дефолтными данными:

### RabbitMQ

- **Дефолтный пользователь**: `guest:guest` (создается автоматически RabbitMQ)
- **Admin пользователь**: `admin:admin` (создается автоматически через `definitions.json` при первом запуске)

Admin пользователь создается автоматически при первом запуске RabbitMQ через файл `definitions.json`, который загружается RabbitMQ при инициализации. Для изменения учетных данных отредактируйте файл `rabbitmq-definitions.json` и пересоздайте volume.

### PostgreSQL

- **Пользователь**: `admin:admin` (настраивается через переменные окружения)
- **База данных**: `db`

### Переменные окружения

Все учетные данные можно настроить через переменные окружения в файле `.env`:

```bash
# RabbitMQ
RABBITMQ_USER=guest
RABBITMQ_PASSWORD=guest
RABBITMQ_ADMIN_USER=admin
RABBITMQ_ADMIN_PASSWORD=admin

# PostgreSQL
POSTGRES_USER=admin
POSTGRES_PASSWORD=admin
POSTGRES_DB=db
```

## Быстрый старт

1. Скопируйте пример файла окружения:
   ```bash
   cd src/kirana/infra
   cp env.example .env
   ```

2. При необходимости отредактируйте `.env` файл

3. Запустите инфраструктуру:
   ```bash
   cd docker
   docker compose up -d
   ```

4. Проверьте статус сервисов:
   ```bash
   docker compose ps
   ```

5. Проверьте health check API:
   ```bash
   curl http://localhost:8000/api/v1/health/ready
   ```

## Структура сервисов

- **API**: `http://localhost:8000` - FastAPI приложение
- **Streamlit**: `http://localhost:8501` - Веб-интерфейс
- **PostgreSQL**: `localhost:5433` - База данных
- **RabbitMQ Management**: `http://localhost:15672` - Веб-интерфейс RabbitMQ
- **Flower**: `http://localhost:5555` - Мониторинг Celery
- **Grafana**: `http://localhost:3000` - Визуализация метрик
- **Prometheus**: `http://localhost:9090` - Сбор метрик

## Примечания

- `definitions.json` для RabbitMQ загружается только при первом запуске (если volume пустой)
- Если нужно пересоздать пользователей, удалите volume `rabbitmq_data`:
  ```bash
  docker compose down -v
  docker compose up -d
  ```
- Для изменения учетных данных admin пользователя отредактируйте `rabbitmq-definitions.json` и пересоздайте volume
- Все сервисы используют единые учетные данные из переменных окружения

