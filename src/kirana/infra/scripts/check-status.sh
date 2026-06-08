#!/bin/bash
# Скрипт для проверки статуса системы Kirana

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

echo "🔍 Проверка статуса системы Kirana..."
echo ""

# Проверка API
echo "📡 API сервер:"
if curl -s http://localhost:8000/api/v1/health/ > /dev/null 2>&1; then
    echo "   ✅ API доступен"
    READY=$(curl -s http://localhost:8000/api/v1/health/ready | python3 -c "import sys, json; d=json.load(sys.stdin); print('✅' if d.get('status')=='ready' else '⚠️'); [print(f\"   - {k}: {'✅' if v else '❌'}\") for k,v in d.get('checks', {}).items()]")
else
    echo "   ❌ API недоступен"
fi

echo ""
echo "⚙️  Celery Worker:"
if docker ps | grep -q kirana-celery-worker; then
    echo "   ✅ Celery worker контейнер запущен"
    WORKER_STATUS=$(docker ps --filter "name=kirana-celery-worker" --format "{{.Status}}")
    echo "   Статус: $WORKER_STATUS"
else
    echo "   ❌ Celery worker контейнер НЕ запущен"
    echo "   💡 Запустите: make start или docker compose up -d"
fi

echo ""
echo "🐰 RabbitMQ:"
if docker ps | grep -q kirana-rabbitmq; then
    echo "   ✅ RabbitMQ контейнер запущен"
else
    echo "   ❌ RabbitMQ контейнер не запущен"
fi

echo ""
echo "📊 Проверка очереди задач:"
if command -v rabbitmqctl > /dev/null 2>&1; then
    QUEUES=$(rabbitmqctl list_queues name messages 2>/dev/null | grep -v "Listing queues" | grep -v "^$" | head -5)
    if [ ! -z "$QUEUES" ]; then
        echo "$QUEUES" | while read line; do
            echo "   $line"
        done
    else
        echo "   (Очереди пусты или RabbitMQ недоступен)"
    fi
else
    echo "   (rabbitmqctl не доступен)"
fi

echo ""
echo "📄 Последние документы:"
DOCS=$(curl -s "http://localhost:8000/api/v1/documents?limit=3" 2>/dev/null | python3 -c "
import sys, json
try:
    data = json.load(sys.stdin)
    for doc in data.get('documents', [])[:3]:
        print(f\"   - {doc.get('original_filename', 'N/A')}: {doc.get('status', 'N/A')}\")
except:
    print('   (Не удалось получить список документов)')
" 2>/dev/null)
echo "$DOCS"

echo ""
echo "💡 Для запуска всех сервисов: make start (Docker контейнеры)"

