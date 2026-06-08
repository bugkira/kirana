# Тесты core

Тесты для модулей `core` (retry, logging, cache, metrics и т.д.).

## Запуск тестов

Из-за конфликтов с session-scoped фикстурами в корневом `conftest.py`, тесты core нужно запускать с флагом `--noconftest`:

```bash
# Все тесты core
pytest tests/core/ --noconftest

# Конкретный тест
pytest tests/core/test_retry.py::test_retry_elasticsearch_success --noconftest

# Только unit тесты (без интеграционных)
pytest tests/core/test_retry.py -m "not integration" --noconftest
```

Тесты core имеют свой `conftest.py` с session-scoped `event_loop`, который изолирует их от других тестов.

