# Enrichment Step

Модуль для обогащения данных - генерация резюме для чанков.

## ✅ Реализовано

### Суммаризация чанков

Функция `generate_chunk_summaries()` генерирует резюме для каждого чанка через LLM.

**Особенности:**
- Поддержка OpenAI и Ollama
- Асинхронная генерация резюме
- Сохранение резюме в поле `summary` объекта `TextFragment`
- Обработка ошибок без прерывания пайплайна
- Поддержка ChatOpenAI (возвращает AIMessage с content)

**Использование:**
```python
from src.kirana.processing.steps.enrichment_step import generate_chunk_summaries

await generate_chunk_summaries(
    fragments=text_fragments,
    llm=llm,
    max_length=100
)
```

**Интеграция в пайплайн:**
- Вызывается после векторизации
- Резюме сохраняются в `TextFragment.summary`
- Затем сохраняются в Elasticsearch через `save_chunks_and_summaries_for_raptor()`

## 📋 Планы на будущее

- NER (именованные сущности) - извлечение именованных сущностей из текста
- Внутренние ссылки между чанками - обнаружение и сохранение связей между чанками

## Структура модуля

```
processing/steps/enrichment_step.py
```

**Функции:**
- `generate_chunk_summaries()` — генерация резюме для чанков ✅

## Тестирование

Тесты находятся в `tests/processing/steps/test_enrichment_step.py`:
- ✅ Тесты суммаризации с моками LLM
- ✅ Тесты обработки ошибок
- ✅ Тесты для разных типов LLM (async/sync)
