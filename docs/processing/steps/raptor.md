# RAPTOR Step

Иерархическая суммаризация структурных единиц документа (RAPTOR).

## ✅ Реализовано

### RAPTOR (Recursive Abstractive Processing for Tree-Organized Retrieval)

Функция `generate_raptor_summaries()` генерирует иерархические резюме для всех структурных единиц документа.

**Алгоритм:**
1. Получает все структурные единицы документа
2. Строит дерево иерархии
3. Находит листовые узлы (без дочерних)
4. Для листовых узлов: собирает резюме их чанков из Elasticsearch → генерирует резюме узла
5. Рекурсивно вверх: для каждого родителя собирает резюме дочерних → генерирует резюме родителя
6. Сохраняет все резюме в Elasticsearch

**Особенности:**
- Обход дерева снизу вверх (BFS)
- Использует резюме чанков из Elasticsearch
- Генерирует резюме для каждого уровня иерархии
- Сохраняет резюме в Elasticsearch для последующего доступа
- Поддержка ChatOpenAI (возвращает AIMessage с content)

**Использование:**
```python
from src.kirana.processing.steps.raptor_step import generate_raptor_summaries

unit_summaries = await generate_raptor_summaries(
    processed_doc_id=processed_doc_id,
    structural_unit_repo=structural_unit_repo,
    chunk_repo=chunk_repo,
    es_client=es_client,
    llm=llm,
    max_length=200
)
```

**Важно:** Перед вызовом RAPTOR необходимо сохранить chunks и их резюме в БД. Это делается автоматически через функцию `save_chunks_and_summaries_for_raptor()` в `storage_step.py`.

## Структура модуля

```
processing/steps/raptor_step.py
```

**Функции:**
- `_build_hierarchy_tree()` — построение дерева иерархии ✅
- `_get_chunk_summaries_for_unit()` — получение резюме чанков из ES ✅
- `_generate_unit_summary()` — генерация резюме для юнита ✅
- `generate_raptor_summaries()` — главная функция RAPTOR ✅

## Тестирование

Тесты находятся в `tests/processing/steps/test_raptor_step.py`:
- ✅ Тесты построения дерева иерархии
- ✅ Тесты генерации резюме с моками LLM
- ✅ Тесты получения резюме чанков из ES
- ✅ Интеграционные тесты с реальной иерархией

## Ссылки

- [RAPTOR Paper](https://arxiv.org/abs/2401.18059) — оригинальная статья
- [LangChain RAPTOR](https://python.langchain.com/docs/use_cases/question_answering/raptor) — реализация в LangChain
