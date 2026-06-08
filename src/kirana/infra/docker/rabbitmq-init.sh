#!/bin/sh
set -e

# Скрипт для создания admin пользователя в RabbitMQ через HTTP API
# Используется в отдельном init-контейнере

RABBITMQ_ADMIN_USER="${RABBITMQ_ADMIN_USER:-admin}"
RABBITMQ_ADMIN_PASSWORD="${RABBITMQ_ADMIN_PASSWORD:-admin}"
RABBITMQ_DEFAULT_USER="${RABBITMQ_DEFAULT_USER:-guest}"
RABBITMQ_DEFAULT_PASS="${RABBITMQ_DEFAULT_PASS:-guest}"
RABBITMQ_HOST="${RABBITMQ_HOST:-rabbitmq}"
RABBITMQ_MGMT_PORT="${RABBITMQ_MGMT_PORT:-15672}"

echo "Waiting for RabbitMQ Management API to be ready..."
# Ждем, пока RabbitMQ Management API станет доступным
until curl -s -f -u "${RABBITMQ_DEFAULT_USER}:${RABBITMQ_DEFAULT_PASS}" "http://${RABBITMQ_HOST}:${RABBITMQ_MGMT_PORT}/api/overview" > /dev/null 2>&1; do
  echo "Waiting for RabbitMQ Management API..."
  sleep 2
done

echo "RabbitMQ Management API is ready. Checking for admin user..."

# Проверяем, существует ли admin пользователь через HTTP API
if curl -s -f -u "${RABBITMQ_DEFAULT_USER}:${RABBITMQ_DEFAULT_PASS}" "http://${RABBITMQ_HOST}:${RABBITMQ_MGMT_PORT}/api/users/${RABBITMQ_ADMIN_USER}" > /dev/null 2>&1; then
  echo "Admin user '${RABBITMQ_ADMIN_USER}' already exists. Skipping creation."
else
  echo "Creating admin user '${RABBITMQ_ADMIN_USER}'..."
  
  # Создаем пользователя через HTTP API
  curl -s -u "${RABBITMQ_DEFAULT_USER}:${RABBITMQ_DEFAULT_PASS}" \
    -X PUT \
    -H "Content-Type: application/json" \
    -d "{\"password\":\"${RABBITMQ_ADMIN_PASSWORD}\",\"tags\":\"administrator\"}" \
    "http://${RABBITMQ_HOST}:${RABBITMQ_MGMT_PORT}/api/users/${RABBITMQ_ADMIN_USER}" || {
    echo "Failed to create user '${RABBITMQ_ADMIN_USER}'. It may already exist."
  }
  
  # Устанавливаем права доступа
  curl -s -u "${RABBITMQ_DEFAULT_USER}:${RABBITMQ_DEFAULT_PASS}" \
    -X PUT \
    -H "Content-Type: application/json" \
    -d '{"configure":".*","write":".*","read":".*"}' \
    "http://${RABBITMQ_HOST}:${RABBITMQ_MGMT_PORT}/api/permissions/%2F/${RABBITMQ_ADMIN_USER}" || {
    echo "Failed to set permissions for '${RABBITMQ_ADMIN_USER}'."
  }
  
  echo "Admin user '${RABBITMQ_ADMIN_USER}' created successfully."
fi

echo "RabbitMQ initialization completed."

