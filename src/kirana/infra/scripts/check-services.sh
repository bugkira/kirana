#!/bin/bash
# Скрипт для проверки доступности сервисов Kirana

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=_repo_root.sh
source "$SCRIPT_DIR/_repo_root.sh"

echo "🔍 Проверка доступности сервисов Kirana..."
echo ""

# Загрузка переменных окружения
set -a
source "$ENV_FILE" 2>/dev/null || true
set +a

# Функция проверки HTTP endpoint
check_http() {
    local name=$1
    local url=$2
    local timeout=${3:-2}
    
    if timeout "$timeout" curl -sf "$url" > /dev/null 2>&1; then
        echo "✅ $name: OK ($url)"
        return 0
    else
        echo "❌ $name: FAILED ($url)"
        return 1
    fi
}

# Функция проверки порта
check_port() {
    local name=$1
    local port=$2
    
    if timeout 1 bash -c "echo > /dev/tcp/localhost/$port" 2>/dev/null; then
        echo "✅ $name (порт $port): открыт"
        return 0
    else
        echo "❌ $name (порт $port): закрыт"
        return 1
    fi
}

# Функция проверки Docker контейнера
check_container() {
    local name=$1
    
    if docker ps --format "{{.Names}}" | grep -q "^${name}$"; then
        local status=$(docker ps --filter "name=^${name}$" --format "{{.Status}}")
        echo "✅ Контейнер $name: запущен ($status)"
        return 0
    elif docker ps -a --format "{{.Names}}" | grep -q "^${name}$"; then
        local status=$(docker ps -a --filter "name=^${name}$" --format "{{.Status}}")
        echo "⚠️  Контейнер $name: остановлен ($status)"
        return 1
    else
        echo "❌ Контейнер $name: не найден"
        return 1
    fi
}

FAILED=0
CONTAINERS_FAILED=0
PORTS_FAILED=0
HTTP_FAILED=0

echo "📦 Проверка Docker контейнеров:"
echo ""

check_container "kirana-api" || CONTAINERS_FAILED=$((CONTAINERS_FAILED + 1))
check_container "kirana-celery-worker" || CONTAINERS_FAILED=$((CONTAINERS_FAILED + 1))
check_container "kirana-postgres" || CONTAINERS_FAILED=$((CONTAINERS_FAILED + 1))
check_container "kirana-elasticsearch" || CONTAINERS_FAILED=$((CONTAINERS_FAILED + 1))
check_container "kirana-qdrant" || CONTAINERS_FAILED=$((CONTAINERS_FAILED + 1))
check_container "kirana-redis" || CONTAINERS_FAILED=$((CONTAINERS_FAILED + 1))
check_container "kirana-rabbitmq" || CONTAINERS_FAILED=$((CONTAINERS_FAILED + 1))
check_container "kirana-flower" || CONTAINERS_FAILED=$((CONTAINERS_FAILED + 1))
check_container "kirana-streamlit" || CONTAINERS_FAILED=$((CONTAINERS_FAILED + 1))

echo ""
echo "🔌 Проверка портов:"
echo ""

check_port "API" "${API_PORT:-8000}" || PORTS_FAILED=$((PORTS_FAILED + 1))
check_port "API Metrics" "${METRICS_PORT:-8001}" || PORTS_FAILED=$((PORTS_FAILED + 1))
check_port "PostgreSQL" "${POSTGRES_PORT:-5432}" || PORTS_FAILED=$((PORTS_FAILED + 1))
check_port "Elasticsearch" "${ELASTICSEARCH_PORT:-9200}" || PORTS_FAILED=$((PORTS_FAILED + 1))
check_port "Qdrant REST" "${QDRANT_REST_PORT:-6333}" || PORTS_FAILED=$((PORTS_FAILED + 1))
check_port "Qdrant gRPC" "${QDRANT_GRPC_PORT:-6334}" || PORTS_FAILED=$((PORTS_FAILED + 1))
check_port "Redis" "${REDIS_PORT:-6379}" || PORTS_FAILED=$((PORTS_FAILED + 1))
check_port "RabbitMQ AMQP" "${RABBITMQ_AMQP_PORT:-5672}" || PORTS_FAILED=$((PORTS_FAILED + 1))
check_port "RabbitMQ Management" "${RABBITMQ_MGMT_PORT:-15672}" || PORTS_FAILED=$((PORTS_FAILED + 1))
check_port "Flower" "${FLOWER_PORT:-5555}" || PORTS_FAILED=$((PORTS_FAILED + 1))
check_port "Streamlit" "${STREAMLIT_PORT:-8501}" || PORTS_FAILED=$((PORTS_FAILED + 1))

echo ""
echo "🌐 Проверка HTTP endpoints (только для запущенных сервисов):"
echo ""

# Проверяем только если порты открыты
if timeout 1 bash -c "echo > /dev/tcp/localhost/${API_PORT:-8000}" 2>/dev/null; then
    check_http "API Health" "http://localhost:${API_PORT:-8000}/health" || HTTP_FAILED=$((HTTP_FAILED + 1))
    check_http "API Docs" "http://localhost:${API_PORT:-8000}/docs" || HTTP_FAILED=$((HTTP_FAILED + 1))
fi

if timeout 1 bash -c "echo > /dev/tcp/localhost/${METRICS_PORT:-8001}" 2>/dev/null; then
    check_http "API Metrics" "http://localhost:${METRICS_PORT:-8001}/metrics" || HTTP_FAILED=$((HTTP_FAILED + 1))
fi

if timeout 1 bash -c "echo > /dev/tcp/localhost/${FLOWER_PORT:-5555}" 2>/dev/null; then
    check_http "Flower" "http://localhost:${FLOWER_PORT:-5555}" || HTTP_FAILED=$((HTTP_FAILED + 1))
fi

if timeout 1 bash -c "echo > /dev/tcp/localhost/${STREAMLIT_PORT:-8501}" 2>/dev/null; then
    check_http "Streamlit" "http://localhost:${STREAMLIT_PORT:-8501}" || HTTP_FAILED=$((HTTP_FAILED + 1))
fi

if timeout 1 bash -c "echo > /dev/tcp/localhost/${RABBITMQ_MGMT_PORT:-15672}" 2>/dev/null; then
    check_http "RabbitMQ Management" "http://localhost:${RABBITMQ_MGMT_PORT:-15672}" || HTTP_FAILED=$((HTTP_FAILED + 1))
fi

if timeout 1 bash -c "echo > /dev/tcp/localhost/${ELASTICSEARCH_PORT:-9200}" 2>/dev/null; then
    check_http "Elasticsearch" "http://localhost:${ELASTICSEARCH_PORT:-9200}/_cluster/health" || HTTP_FAILED=$((HTTP_FAILED + 1))
fi

if timeout 1 bash -c "echo > /dev/tcp/localhost/${QDRANT_REST_PORT:-6333}" 2>/dev/null; then
    check_http "Qdrant" "http://localhost:${QDRANT_REST_PORT:-6333}/collections" || HTTP_FAILED=$((HTTP_FAILED + 1))
fi

echo ""
echo "📊 Итоги:"
echo "   Контейнеры: $CONTAINERS_FAILED не запущены"
echo "   Порты: $PORTS_FAILED закрыты"
echo "   HTTP endpoints: $HTTP_FAILED недоступны"
echo ""

TOTAL_FAILED=$((CONTAINERS_FAILED + PORTS_FAILED + HTTP_FAILED))

if [ $TOTAL_FAILED -eq 0 ]; then
    echo "✅ Все сервисы работают и доступны!"
    exit 0
else
    echo "⚠️  Некоторые сервисы недоступны"
    echo ""
    echo "💡 Для запуска инфраструктуры выполните:"
    echo "   make -C infra start"
    echo "   или"
    echo "   ./infra/scripts/start.sh"
    exit 1
fi








