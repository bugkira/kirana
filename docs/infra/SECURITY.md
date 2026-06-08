# 🔐 Безопасность и управление секретами

## Управление секретами

### Текущая реализация

Проект использует `.env` файлы для хранения секретов и конфигурации.

### ✅ Что уже сделано правильно:

1. **`.env` файл в `.gitignore`** - секреты не попадают в git
2. **`env.example`** - шаблон без реальных значений
3. **Переменные окружения в docker-compose.yml** - использование `${VARIABLE:-default}`

### 📋 Рекомендации по безопасности

#### Для Development:

1. **Создайте `.env` файл:**
   ```bash
   cp src/kirana/infra/env.example .env
   # Или
   cp src/kirana/infra/env.example src/kirana/infra/.env
   ```

2. **Установите правильные права:**
   ```bash
   chmod 600 .env  # Только владелец может читать/писать
   ```

3. **Не коммитьте `.env` файлы:**
   - Проверьте, что `.env` в `.gitignore`
   - Используйте `env.example` как шаблон

#### Для Production:

1. **Используйте Docker Secrets** (для Docker Swarm):
   ```yaml
   secrets:
     postgres_password:
       external: true

   services:
     postgres:
       secrets:
         - postgres_password
   ```

2. **Или используйте внешний Vault:**
   - HashiCorp Vault
   - AWS Secrets Manager
   - Azure Key Vault
   - Google Secret Manager

3. **Или переменные окружения на хосте:**
   ```bash
   export POSTGRES_PASSWORD="secure_password"  # pragma: allowlist secret
   docker-compose up
   ```

### 🔒 Критичные секреты в проекте

Следующие переменные содержат секреты и должны быть защищены:

- `POSTGRES_PASSWORD` - пароль базы данных
- `RABBITMQ_PASSWORD` - пароль RabbitMQ
- `OPENAI_API_KEY` - API ключ OpenAI
- `ELASTICSEARCH_PASSWORD` - пароль Elasticsearch (если используется)
- `QDRANT_API_KEY` - API ключ Qdrant (если используется)
- `GRAFANA_ADMIN_PASSWORD` - пароль Grafana

### ✅ Проверка безопасности

1. **Проверьте `.gitignore`:**
   ```bash
   grep -E "\.env|secrets" .gitignore
   ```

2. **Проверьте, что `.env` не в git:**
   ```bash
   git ls-files | grep -E "\.env$"
   # Должно быть пусто
   ```

3. **Проверьте права на `.env`:**
   ```bash
   ls -la .env
   # Должно быть: -rw------- (600)
   ```

### 📝 Пример безопасной конфигурации

```bash
# .env (НЕ коммитить в git!)
POSTGRES_PASSWORD=your_secure_password_here
RABBITMQ_PASSWORD=another_secure_password
OPENAI_API_KEY=sk-...

# env.example (можно коммитить)
POSTGRES_PASSWORD=admin
RABBITMQ_PASSWORD=guest
OPENAI_API_KEY=
```

### 🚨 Что НЕ делать:

❌ НЕ коммитить `.env` файлы в git
❌ НЕ использовать слабые пароли в production
❌ НЕ передавать секреты через командную строку (видны в истории)
❌ НЕ хранить секреты в коде
❌ НЕ использовать один пароль для всех сервисов

### ✅ Что делать:

✅ Использовать `.env` файлы с правильными правами
✅ Использовать сильные пароли (минимум 16 символов)
✅ Ротация паролей периодически
✅ Использовать разные пароли для разных сервисов
✅ Использовать Docker Secrets или Vault для production
