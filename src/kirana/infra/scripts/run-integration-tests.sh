#!/bin/bash
# Скрипт для запуска интеграционных тестов с поднятием инфраструктуры

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DOCKER_DIR="${SCRIPT_DIR}/../docker"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../../../.." && pwd)"

echo "=========================================="
echo "Запуск интеграционных тестов Kirana"
echo "=========================================="
echo ""

# Переходим в директорию docker-compose
cd "${DOCKER_DIR}"

# Проверяем, запущены ли контейнеры
echo "Проверка состояния инфраструктуры..."
if ! docker-compose ps | grep -q "Up"; then
    echo "Поднимаем инфраструктуру..."
    docker-compose up -d
    
    echo "Ожидание готовности сервисов..."
    sleep 10
    
    # Проверяем здоровье сервисов
    echo "Проверка PostgreSQL..."
    until docker-compose exec -T postgres pg_isready -U admin > /dev/null 2>&1; do
        echo "  Ожидание PostgreSQL..."
        sleep 2
    done
    echo "  ✓ PostgreSQL готов"
    
    echo "Проверка Elasticsearch..."
    until curl -s http://localhost:9200/_cluster/health > /dev/null 2>&1; do
        echo "  Ожидание Elasticsearch..."
        sleep 2
    done
    echo "  ✓ Elasticsearch готов"
    
    echo "Проверка Qdrant..."
    until curl -s http://localhost:6333/health > /dev/null 2>&1; do
        echo "  Ожидание Qdrant..."
        sleep 2
    done
    echo "  ✓ Qdrant готов"
    
    echo "Проверка Redis..."
    until docker-compose exec -T redis redis-cli ping > /dev/null 2>&1; do
        echo "  Ожидание Redis..."
        sleep 2
    done
    echo "  ✓ Redis готов"
    
    echo ""
    echo "✓ Все сервисы готовы"
else
    echo "✓ Инфраструктура уже запущена"
fi

echo ""
echo "Применение миграций Alembic..."
cd "${PROJECT_ROOT}"
export POSTGRES_URL="postgresql+asyncpg://admin:admin@localhost:5433/db"
python -m alembic upgrade head

echo ""
echo "Настройка переменных окружения для тестов..."
export POSTGRES_URL="postgresql+asyncpg://admin:admin@localhost:5433/db"
export ELASTICSEARCH_HOSTS="http://localhost:9200"
export QDRANT_HOST="localhost"
export QDRANT_PORT="6333"
export REDIS_URL="redis://localhost:6379/0"
export LLM_PROVIDER="ollama"
export OLLAMA_BASE_URL="http://192.168.1.151:1234"
export OLLAMA_MODEL="qwen/qwen3-4b"

echo ""
echo "Запуск интеграционных тестов..."
echo ""

# Запускаем интеграционный тест
python "${PROJECT_ROOT}/src/kirana/tests/integration/scripts/test_pipeline.py"

TEST_EXIT_CODE=$?

if [ $TEST_EXIT_CODE -eq 0 ]; then
    echo ""
    echo "=========================================="
    echo "✓ Интеграционные тесты пройдены успешно"
    echo "=========================================="
else
    echo ""
    echo "=========================================="
    echo "✗ Интеграционные тесты завершились с ошибкой"
    echo "=========================================="
fi

# Опционально: останавливаем инфраструктуру после тестов
# Раскомментируйте следующую строку, если нужно останавливать контейнеры после тестов
# docker-compose down

exit $TEST_EXIT_CODE







