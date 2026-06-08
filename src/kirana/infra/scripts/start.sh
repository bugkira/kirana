#!/bin/bash
# Скрипт для запуска всей инфраструктуры Kirana

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=_repo_root.sh
source "$SCRIPT_DIR/_repo_root.sh"
COMPOSE_FILE="$SCRIPT_DIR/../docker/docker-compose.yml"

echo "🚀 Запуск инфраструктуры Kirana..."

# Проверка наличия .env файла
if [ ! -f "$ENV_FILE" ]; then
    echo "⚠️  Файл .env не найден!"
    echo "📋 Создайте .env в корне репозитория:"
    echo "   cp mvp.env.example .env"
    exit 1
fi

# Загрузка переменных окружения
set -a
source "$ENV_FILE" 2>/dev/null || true
set +a

# Переход в директорию с docker compose
cd "$SCRIPT_DIR/../docker"

if ! docker compose version &> /dev/null; then
    echo "❌ Docker Compose не найден!"
    exit 1
fi

# Сначала запускаем только PostgreSQL и ждем его готовности
echo "📦 Запуск PostgreSQL..."
docker compose --env-file "$ENV_FILE" up -d postgres

echo "⏳ Ожидание готовности PostgreSQL..."
max_attempts=30
attempt=0
while [ $attempt -lt $max_attempts ]; do
    if docker compose --env-file "$ENV_FILE" exec -T postgres pg_isready -U ${POSTGRES_USER:-admin} -d ${POSTGRES_DB:-db} > /dev/null 2>&1; then
        echo "✅ PostgreSQL готов"
        break
    fi
    attempt=$((attempt + 1))
    sleep 1
done

if [ $attempt -eq $max_attempts ]; then
    echo "❌ PostgreSQL не готов после $max_attempts попыток"
    exit 1
fi

# Применяем миграции
echo "🔄 Применение миграций базы данных..."
if docker compose --env-file "$ENV_FILE" up migrations; then
    migration_exit_code=$?
    if [ $migration_exit_code -eq 0 ]; then
        echo "✅ Миграции успешно применены"
    else
        echo "❌ Ошибка при применении миграций (код выхода: $migration_exit_code)"
        echo "📋 Просмотр логов миграций:"
        docker compose --env-file "$ENV_FILE" logs migrations
        exit 1
    fi
else
    echo "❌ Ошибка при запуске миграций"
    exit 1
fi

# Теперь запускаем остальные сервисы
echo "🚀 Запуск остальных сервисов..."
docker compose --env-file "$ENV_FILE" up -d

echo "✅ Инфраструктура запущена!"
echo ""
echo "📊 Доступные сервисы:"
echo "   - API: http://localhost:${API_PORT:-8000}"
echo "   - API Docs: http://localhost:${API_PORT:-8000}/docs"
echo "   - Streamlit UI: http://localhost:${STREAMLIT_PORT:-8501}"
echo "   - Flower (Celery): http://localhost:${FLOWER_PORT:-5555}"
echo "   - RabbitMQ Management: http://localhost:${RABBITMQ_MGMT_PORT:-15672}"
echo "   - Qdrant UI: http://localhost:${QDRANT_REST_PORT:-6333}/dashboard"
echo "   - Elasticsearch: http://localhost:${ELASTICSEARCH_PORT:-9200}"
echo ""
echo "📝 Для просмотра логов: make logs или ./scripts/logs.sh"
echo "🛑 Для остановки: make stop или ./scripts/stop.sh"
echo ""
echo "💡 Все сервисы запущены в Docker контейнерах"

