#!/bin/bash
# Скрипт для проверки здоровья всех сервисов

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=_repo_root.sh
source "$SCRIPT_DIR/_repo_root.sh"
COMPOSE_FILE="$SCRIPT_DIR/../docker/docker-compose.yml"

echo "🏥 Проверка здоровья сервисов..."
echo ""

# Переход в директорию с docker compose
cd "$SCRIPT_DIR/../docker"

# Загрузка переменных окружения
set -a
source "$ENV_FILE" 2>/dev/null || true
set +a

# Функция проверки HTTP endpoint
check_http() {
    local name=$1
    local url=$2
    
    if curl -sf "$url" > /dev/null 2>&1; then
        echo "✅ $name: OK"
        return 0
    else
        echo "❌ $name: FAILED"
        return 1
    fi
}

# Проверка сервисов
FAILED=0

echo "📊 Проверка сервисов:"
echo ""

# API
check_http "API" "http://localhost:${API_PORT:-8000}/api/v1/health/" || FAILED=$((FAILED + 1))

# API Metrics (метрики доступны на основном порту API, не на отдельном)
check_http "API Metrics" "http://localhost:${API_PORT:-8000}/metrics/" || FAILED=$((FAILED + 1))

# Flower
check_http "Flower" "http://localhost:${FLOWER_PORT:-5555}" || FAILED=$((FAILED + 1))

# Streamlit
check_http "Streamlit" "http://localhost:${STREAMLIT_PORT:-8501}" || FAILED=$((FAILED + 1))

# RabbitMQ Management
check_http "RabbitMQ Management" "http://localhost:${RABBITMQ_MGMT_PORT:-15672}" || FAILED=$((FAILED + 1))

# Elasticsearch
check_http "Elasticsearch" "http://localhost:${ELASTICSEARCH_PORT:-9200}/_cluster/health" || FAILED=$((FAILED + 1))

# Qdrant REST (порт контейнера 6333; на хосте — QDRANT_REST_PORT)
check_http "Qdrant" "http://localhost:${QDRANT_REST_PORT:-6333}/collections" || FAILED=$((FAILED + 1))

echo ""
if [ $FAILED -eq 0 ]; then
    echo "✅ Все сервисы работают!"
    exit 0
else
    echo "⚠️  Некоторые сервисы недоступны ($FAILED failed)"
    exit 1
fi

