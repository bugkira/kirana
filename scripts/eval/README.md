# Скрипты оценки (eval)

Каталог `scripts/eval/` — воспроизводимые прогоны метрик для выпускной работы. Код библиотеки метрик и раннеров лежит в `src/kirana/evaluation/`; сами JSON/CSV, MLflow-раны и тяжёлые дампы в git **не** коммитятся (см. корневой `.gitignore`).

Опубликованные таблицы и графики — в PDF ВКР; здесь только исходники скриптов и шаблон окружения `scripts/eval/.env.evaluation.example`.

## Что внутри

Retrieval (`run_kirana_retrieval_eval.py`, `run_search_ablation_eval.py`), RAG/DeepEval (`run_kirana_deepeval.py`, `run_dr_vs_rag_comparison.py`), evidence/faithfulness (`run_evidence_validation_eval.py`), NER/кореференция (`run_ner_gliner_eval.py`, `coref_*`), LightRAG-сравнения и вспомогательные агрегаторы (`merge_retrieval_and_deepeval_results.py`, `generate_report_artifacts.py`). Имена выходных каталогов зависят от скрипта; типичный префикс — `eval_output/` или `eval_runs/` рядом с репозиторием.

## Локальный прогон

Нужен поднятый стенд Kirana (PostgreSQL, Elasticsearch, Qdrant, Redis, RabbitMQ, API + Celery worker) и **рабочий LLM** с теми же переменными, что у воркера (`mvp.env.example` → `.env` в корне). Корпус книг — в `src/kirana/library/` (локально). Для eval часто копируют `scripts/eval/.env.evaluation.example` в `.env.evaluation` и задают пути к golden-наборам и API.

Группа зависимостей Poetry: `poetry install --with evaluation` (DeepEval, MLflow, bert-score и др.). Без GPU часть скриптов (эмбеддинги, reranker) будет медленной или потребует облегчённых моделей в `.env`.

## Артефакты

Результаты прогонов остаются на машине исследователя. В submission-репозитории — только код и документация; при клонировании метрики из ВКР **не** восстанавливаются автоматически — их нужно пересчитать скриптами при наличии стенда, LLM и данных.

## Связь с кодом продукта

Скрипты вызывают HTTP API и/или импортируют модули `kirana.*`; контракт цитирования в рантайме — `src/kirana/rag/postprocess.py`, отдельная оценка evidence — `run_evidence_validation_eval.py`.
