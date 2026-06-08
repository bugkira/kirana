# src/kirana/api/lifespan.py

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import structlog
from fastapi import FastAPI
from langchain_openai import ChatOpenAI
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from pydantic import SecretStr

from kirana.config import settings
from kirana.core.cache import close_cache, init_cache
from kirana.core.logging_config import configure_logging
from kirana.core.metrics import start_metrics_server, stop_metrics_server
from kirana.database.elastic_search.client import ElasticsearchClient
from kirana.database.postgres.session import db_session_manager
from kirana.database.qdrant.client import VectorDBClient
from kirana.integrations.lightrag.client import LightRAGClient
from kirana.processing.vectorizers.redis_caching_embedding_vectorizer import (
    RedisCachingEmbeddingVectorizer,
)
from kirana.processing.vectorizers.vectorizer_factory import build_embedding_vectorizer
from kirana.rag.chain import create_rag_chain
from kirana.rag.http_reranker import HttpOpenAiCompatibleReranker
from kirana.rag.postprocess import make_postprocess_config
from kirana.rag.reranker import QwenReranker

logger = structlog.get_logger(__name__)


def _normalize_llm_base_url(url: str) -> str:
    """Приводит base_url к виду .../v1/ для LM Studio и прочих OpenAI-
    совместимых API."""
    base = url.strip().rstrip("/")
    if not base.endswith("/v1"):
        base = f"{base}/v1"
    if not base.endswith("/"):
        base = f"{base}/"
    return base


def _init_logging() -> None:
    """Настройка логирования из settings."""
    configure_logging(
        log_level=settings.log_level,
        json_logs=settings.json_logs,
        log_file=settings.log_file,
        log_dir=settings.log_dir,
    )


def _init_telemetry(app: FastAPI) -> None:
    """Инициализация OpenTelemetry (Jaeger OTLP).

    При ошибке только логируем.
    """
    if not getattr(settings, "otel_enabled", False):
        logger.info("OpenTelemetry выключен (otel_enabled=false)")
        return
    try:
        resource = Resource.create(
            {
                "service.name": "kirana-api",
                "service.version": settings.api_version,
            },
        )
        endpoint = getattr(settings, "otel_otlp_endpoint", None) or "http://jaeger:4317"
        otlp_exporter = OTLPSpanExporter(
            endpoint=str(endpoint),
            insecure=bool(getattr(settings, "otel_exporter_insecure", True)),
        )
        tracer_provider = TracerProvider(resource=resource)
        trace.set_tracer_provider(tracer_provider)
        tracer_provider.add_span_processor(BatchSpanProcessor(otlp_exporter))
        FastAPIInstrumentor.instrument_app(app)
        logger.info(
            "OpenTelemetry (OTLP) инициализирован",
            otlp_endpoint=str(endpoint),
        )
    except ImportError as e:
        logger.warning("OpenTelemetry не установлен, distributed tracing отключен: %s", e)
    except (OSError, ValueError, TypeError) as e:
        logger.warning("Не удалось инициализировать OpenTelemetry: %s", e)


def _init_db() -> None:
    """Инициализация пула соединений PostgreSQL."""
    db_session_manager.init(
        db_url=settings.postgres_url,
        pool_size=settings.postgres_pool_size,
        max_overflow=settings.postgres_max_overflow,
        echo_sql=settings.postgres_echo_sql,
    )


async def _init_cache() -> None:
    """Инициализация кэша (Redis)."""
    await init_cache()


async def _init_llm_response_cache(app: FastAPI) -> None:
    """Глобальный кэш ответов LLM (LangChain) в Redis для повторных промптов.

    Включение: ``llm_response_cache_enabled=true``. Использует отдельный
    ``redis.asyncio.Redis`` (тот же ``REDIS_URL``), ключи — md5-хэши LangChain,
    не префикс ``kirana:``. Для изоляции можно указать в URL другой DB (``/1``).
    """
    app.state.llm_cache_redis = None
    try:
        from langchain_community.cache import AsyncRedisCache
        from langchain_core.globals import set_llm_cache
        from redis.asyncio import Redis
    except ImportError as e:
        logger.warning("LLM response cache: зависимости недоступны: %s", e)
        return

    if not getattr(settings, "llm_response_cache_enabled", False):
        set_llm_cache(None)
        logger.info("LLM response cache выключен (llm_response_cache_enabled=false)")
        return

    try:
        redis_client = Redis.from_url(
            settings.redis_url,
            decode_responses=False,
        )
        await redis_client.ping()
        ttl = int(getattr(settings, "llm_response_cache_ttl_sec", 604800) or 0)
        ttl_kw: dict[str, int] = {}
        if ttl > 0:
            ttl_kw["ttl"] = ttl
        set_llm_cache(AsyncRedisCache(redis_client, **ttl_kw))
        app.state.llm_cache_redis = redis_client
        logger.info(
            "LLM response cache включён (AsyncRedis, ttl=%s)",
            ttl if ttl > 0 else "без TTL",
        )
    except (OSError, ConnectionError, TimeoutError, ValueError, TypeError) as e:
        logger.warning("LLM response cache не удалось включить: %s", e)


async def _close_llm_response_cache(app: FastAPI) -> None:
    """Отключает LangChain LLM cache и закрывает Redis-клиент кэша."""
    try:
        from langchain_core.globals import set_llm_cache

        set_llm_cache(None)
    except ImportError:
        pass
    redis_client = getattr(app.state, "llm_cache_redis", None)
    if redis_client is not None:
        try:
            await redis_client.aclose()
        except (OSError, ConnectionError, TimeoutError, RuntimeError):
            logger.exception("Ошибка при закрытии Redis клиента LLM cache")
        app.state.llm_cache_redis = None


def _init_es(app: FastAPI) -> None:
    """Инициализация клиента Elasticsearch в app.state."""
    app.state.es_client = ElasticsearchClient(hosts=settings.elasticsearch_hosts)


async def _init_es_ping(app: FastAPI) -> None:
    """Проверка доступности Elasticsearch после _init_es."""
    if await app.state.es_client.ping():
        return
    logger.warning("Elasticsearch недоступен при старте")


def _init_qdrant(app: FastAPI) -> None:
    """Инициализация клиента Qdrant в app.state."""
    app.state.vector_db_client = VectorDBClient(
        host=settings.qdrant_host,
        port=settings.qdrant_port,
        api_key=settings.qdrant_api_key,
        timeout=settings.qdrant_timeout,
    )


async def _init_qdrant_ping(app: FastAPI) -> None:
    """Проверка доступности Qdrant после _init_qdrant."""
    if await app.state.vector_db_client.ping():
        return
    logger.warning("Qdrant недоступен при старте")


def _init_lightrag(app: FastAPI) -> None:
    """Инициализация LightRAG клиента в app.state (fail-soft)."""
    app.state.lightrag_client = None
    if not getattr(settings, "lightrag_enabled", False):
        return
    if not settings.lightrag_base_url or not str(settings.lightrag_base_url).strip():
        logger.warning("LightRAG включён, но lightrag_base_url не задан")
        return
    app.state.lightrag_client = LightRAGClient(
        base_url=str(settings.lightrag_base_url).strip(),
        timeout_sec=float(settings.lightrag_timeout_sec),
        api_key=settings.lightrag_api_key,
    )


async def _init_lightrag_ping(app: FastAPI) -> None:
    """Проверка доступности LightRAG после _init_lightrag (fail-soft)."""
    client = getattr(app.state, "lightrag_client", None)
    if client is None:
        return
    try:
        ok = await client.ping()
    except Exception:  # pylint: disable=broad-exception-caught
        logger.exception("LightRAG ping failed (non-fatal)")
        ok = False
    if ok:
        return
    logger.warning("LightRAG недоступен при старте, интеграция будет выключена")
    try:
        await client.aclose()
    except Exception:  # pylint: disable=broad-exception-caught
        logger.exception("LightRAG close after failed ping (non-fatal)")
    app.state.lightrag_client = None


def _init_embedding(app: FastAPI) -> None:
    """Инициализация векторизатора в app.state."""
    app.state.embedding_vectorizer = build_embedding_vectorizer(
        model_name_or_path=settings.embedding_model,
        device=settings.embedding_device,
        provider=settings.embedding_provider,
        batch_size=settings.embedding_batch_size,
        normalize_embeddings=settings.embedding_normalize,
        openai_base_url=settings.openai_base_url,
        openai_api_key=settings.openai_api_key,
        vector_size_hint=settings.embedding_vector_size_hint,
    )


async def _init_embedding_vector_cache(app: FastAPI) -> None:
    """Оборачивает ``embedding_vectorizer`` в Redis-кэш при ``embedding_vector_cache_enabled``."""
    app.state.embedding_cache_redis = None
    if not settings.embedding_vector_cache_enabled:
        return

    from redis.asyncio import Redis

    redis_client = Redis.from_url(settings.redis_url, decode_responses=True)
    try:
        await redis_client.ping()
    except (OSError, ConnectionError, TimeoutError, TypeError, ValueError) as e:
        try:
            await redis_client.aclose()
        except (OSError, ConnectionError, TimeoutError, RuntimeError):
            logger.exception("Ошибка при закрытии Redis после неудачного ping (embedding cache)")
        logger.warning("Embedding vector cache: Redis недоступен, кэш не включён: %s", e)
        return

    inner = app.state.embedding_vectorizer
    ttl = int(settings.embedding_vector_cache_ttl_sec or 0)
    app.state.embedding_vectorizer = RedisCachingEmbeddingVectorizer(
        inner=inner,
        redis=redis_client,
        ttl_sec=ttl,
        normalize_embeddings=settings.embedding_normalize,
    )
    app.state.embedding_cache_redis = redis_client
    logger.info(
        "Embedding vector cache включён (Redis, ttl=%s)",
        ttl if ttl > 0 else "без TTL",
    )


async def _close_embedding_vector_cache(app: FastAPI) -> None:
    """Закрывает Redis-клиент кэша эмбеддингов (если был создан)."""
    redis_client = getattr(app.state, "embedding_cache_redis", None)
    if redis_client is None:
        return
    try:
        await redis_client.aclose()
    except (OSError, ConnectionError, TimeoutError, RuntimeError):
        logger.exception("Ошибка при закрытии Redis клиента embedding vector cache")
    app.state.embedding_cache_redis = None


def _create_llm_openai() -> Any:
    """Создание LLM для провайдера openai."""
    from kirana.llm.http_client import make_openai_compatible_httpx_clients

    llm_kwargs: dict[str, Any] = {"model": settings.llm_model_name, "temperature": settings.llm_temperature}
    if settings.openai_base_url:
        openai_base = _normalize_llm_base_url(settings.openai_base_url)
        llm_kwargs["base_url"] = openai_base
        llm_kwargs["api_key"] = (
            SecretStr(settings.openai_api_key)
            if settings.openai_api_key
            else SecretStr("not-needed")
        )
        logger.info(
            "LLM инициализирован: OpenAI-совместимый API на %s (модель: %s)",
            openai_base,
            settings.llm_model_name,
        )
    elif settings.openai_api_key:
        llm_kwargs["api_key"] = SecretStr(settings.openai_api_key)
        logger.info("LLM инициализирован: OpenAI %s", settings.llm_model_name)
    else:
        logger.warning("OpenAI API key не установлен и base_url не указан, RAG будет недоступен")
        return None
    if settings.llm_max_tokens:
        llm_kwargs["model_kwargs"] = {"max_tokens": settings.llm_max_tokens}

    # Some OpenAI-compatible gateways (e.g. Qwen reasoning deployments) support a separate
    # "thinking/reasoning" channel gated by extra_body flags.
    if bool(getattr(settings, "llm_enable_thinking", False)):
        llm_kwargs["extra_body"] = {
            "chat_template_kwargs": {"enable_thinking": True},
            "enable_thinking": True,
        }

    http_client, http_async_client = make_openai_compatible_httpx_clients(
        provider="openai",
        model=settings.llm_model_name,
    )
    if http_client is not None:
        llm_kwargs["http_client"] = http_client
    if http_async_client is not None:
        llm_kwargs["http_async_client"] = http_async_client
    return ChatOpenAI(**llm_kwargs)


def _create_llm_openai_for_model(*, model_name: str, enable_thinking: bool | None) -> Any:
    """ChatOpenAI для OpenAI-compatible с конкретной моделью.

    Используется для overrides (deep research roles, fan-out и т.п.).
    """
    from kirana.llm.http_client import make_openai_compatible_httpx_clients

    llm_kwargs: dict[str, Any] = {
        "model": model_name,
        "temperature": settings.llm_temperature,
    }
    if settings.openai_base_url:
        openai_base = _normalize_llm_base_url(settings.openai_base_url)
        llm_kwargs["base_url"] = openai_base
        llm_kwargs["api_key"] = (
            SecretStr(settings.openai_api_key) if settings.openai_api_key else SecretStr("not-needed")
        )
    elif settings.openai_api_key:
        llm_kwargs["api_key"] = SecretStr(settings.openai_api_key)
    else:
        return None
    if settings.llm_max_tokens:
        llm_kwargs["model_kwargs"] = {"max_tokens": settings.llm_max_tokens}

    use_thinking = enable_thinking if enable_thinking is not None else bool(getattr(settings, "llm_enable_thinking", False))
    if use_thinking:
        llm_kwargs["extra_body"] = {
            "chat_template_kwargs": {"enable_thinking": True},
            "enable_thinking": True,
        }

    http_client, http_async_client = make_openai_compatible_httpx_clients(provider="openai", model=model_name)
    if http_client is not None:
        llm_kwargs["http_client"] = http_client
    if http_async_client is not None:
        llm_kwargs["http_async_client"] = http_async_client
    return ChatOpenAI(**llm_kwargs)


def _patch_langchain_openai_reasoning_field() -> None:
    """Preserve gateway `message.reasoning*` fields in LangChain messages.

    OpenAI-compatible gateways (vLLM reasoning outputs) may return extra fields like:
    - choices[0].message.reasoning
    - choices[0].message.reasoning_content

    langchain_openai drops unknown keys in `_convert_dict_to_message`. We patch it
    to keep these fields in `AIMessage.additional_kwargs` so our audit logger can
    persist them.
    """
    try:
        from langchain_openai.chat_models import base as lc_openai_base
    except (ImportError, OSError, RuntimeError, ValueError):
        return

    if getattr(lc_openai_base, "_kirana_reasoning_patch_applied", False):
        return

    orig = getattr(lc_openai_base, "_convert_dict_to_message", None)
    if orig is None:
        return

    def _convert_dict_to_message_patched(_dict: Any) -> Any:
        msg = orig(_dict)
        try:
            if not isinstance(_dict, dict):
                return msg
            if _dict.get("role") != "assistant":
                return msg
            ak = getattr(msg, "additional_kwargs", None)
            if ak is None or not isinstance(ak, dict):
                ak = {}
                msg.additional_kwargs = ak
            for k in ("reasoning", "reasoning_content", "thinking", "thinking_content"):
                v = _dict.get(k)
                if isinstance(v, str) and v.strip():
                    ak.setdefault(k, v)
        except Exception:
            return msg
        return msg

    lc_openai_base._convert_dict_to_message = _convert_dict_to_message_patched
    lc_openai_base._kirana_reasoning_patch_applied = True  # type: ignore[attr-defined]


def _create_llm_ollama() -> Any:
    """Создание LLM для провайдера ollama."""
    ollama_base = _normalize_llm_base_url(settings.ollama_base_url or "http://localhost:11434")
    llm = ChatOpenAI(
        model=settings.ollama_model,
        base_url=ollama_base,
        api_key=SecretStr("not-needed"),
        temperature=settings.llm_temperature,
        timeout=60,
    )
    logger.info(
        "LLM инициализирован: OpenAI-совместимый %s на %s",
        settings.ollama_model,
        ollama_base,
    )
    return llm


def _create_llm_local() -> Any:
    """Создание LLM для провайдера local."""
    local_base_url = _normalize_llm_base_url(settings.openai_base_url or "http://localhost:1234")
    local_model = settings.llm_model_name or settings.ollama_model
    llm = ChatOpenAI(
        model=local_model,
        base_url=local_base_url,
        api_key=SecretStr("not-needed"),
        temperature=settings.llm_temperature,
        timeout=60,
    )
    logger.info(
        "LLM инициализирован: Локальный сервер на %s (модель: %s)",
        local_base_url,
        local_model,
    )
    return llm


def _create_llm() -> Any:
    """Создание LLM по settings.llm_provider."""
    match settings.llm_provider:
        case "openai":
            return _create_llm_openai()
        case "ollama":
            return _create_llm_ollama()
        case "local":
            return _create_llm_local()
        case _:
            logger.warning("Неизвестный провайдер LLM: %s", settings.llm_provider)
            return None


def _create_fanout_llm() -> Any:
    """Создание LLM для fan-out генерации проекций (парафразы/HyDE).

    По умолчанию наследует провайдера/модель из основного LLM, но с
    отдельными temperature/max_tokens.
    """
    if not getattr(settings, "rag_fanout_use_separate_llm", False):
        return None
    provider = (settings.rag_fanout_llm_provider or settings.llm_provider or "").strip().lower()
    temperature = (
        settings.rag_fanout_llm_temperature
        if settings.rag_fanout_llm_temperature is not None
        else settings.llm_temperature
    )
    max_tokens = (
        settings.rag_fanout_llm_max_tokens
        if settings.rag_fanout_llm_max_tokens is not None
        else settings.llm_max_tokens
    )
    model_name = settings.rag_fanout_llm_model_name
    if model_name is None:
        model_name = settings.ollama_model if provider == "ollama" else settings.llm_model_name

    # Для fan-out мы используем тот же класс ChatOpenAI (OpenAI-совместимые API).
    # Важно: base_url/api_key наследуем по тем же правилам, что и основной LLM.
    match provider:
        case "openai":
            from kirana.llm.http_client import make_openai_compatible_httpx_clients

            llm_kwargs: dict[str, Any] = {"model": model_name, "temperature": temperature}
            if settings.openai_base_url:
                openai_base = _normalize_llm_base_url(settings.openai_base_url)
                llm_kwargs["base_url"] = openai_base
                llm_kwargs["api_key"] = (
                    SecretStr(settings.openai_api_key)
                    if settings.openai_api_key
                    else SecretStr("not-needed")
                )
            elif settings.openai_api_key:
                llm_kwargs["api_key"] = SecretStr(settings.openai_api_key)
            else:
                logger.warning("Fan-out LLM: OpenAI API key не установлен и base_url не указан")
                return None
            if max_tokens:
                llm_kwargs["model_kwargs"] = {"max_tokens": max_tokens}
            if bool(getattr(settings, "llm_enable_thinking", False)):
                llm_kwargs["extra_body"] = {
                    "chat_template_kwargs": {"enable_thinking": True},
                    "enable_thinking": True,
                }

            http_client, http_async_client = make_openai_compatible_httpx_clients(
                provider="openai",
                model=model_name,
            )
            if http_client is not None:
                llm_kwargs["http_client"] = http_client
            if http_async_client is not None:
                llm_kwargs["http_async_client"] = http_async_client
            return ChatOpenAI(**llm_kwargs)
        case "ollama":
            base = _normalize_llm_base_url(settings.ollama_base_url or "http://localhost:11434")
            llm = ChatOpenAI(
                model=model_name,
                base_url=base,
                api_key=SecretStr("not-needed"),
                temperature=temperature,
                timeout=60,
            )
            return llm
        case "local":
            base = _normalize_llm_base_url(settings.openai_base_url or "http://localhost:1234")
            llm = ChatOpenAI(
                model=model_name,
                base_url=base,
                api_key=SecretStr("not-needed"),
                temperature=temperature,
                timeout=60,
            )
            return llm
        case _:
            logger.warning("Fan-out LLM: неизвестный провайдер %s", provider)
            return None


def _create_reranker() -> Any:
    """Создание reranker при возможности.

    При ошибке возвращает None.
    """
    if not getattr(settings, "rag_enable_reranker", True):
        logger.info("Reranker отключен настройкой rag_enable_reranker=false")
        return None
    provider = getattr(settings, "rag_reranker_provider", "local")
    if provider == "http":
        base_raw = settings.rag_reranker_http_base_url or settings.openai_base_url
        if not base_raw or not str(base_raw).strip():
            logger.warning(
                "HTTP reranker: не задан openai_base_url (или rag_reranker_http_base_url). "
                "RAG без reranker.",
            )
            return None
        http_rr = HttpOpenAiCompatibleReranker(
            base_url=str(base_raw).strip(),
            api_key=settings.openai_api_key,
            model_name=settings.rag_reranker_model,
            timeout_sec=float(settings.rag_reranker_http_timeout_sec),
            max_documents=int(settings.rag_reranker_http_max_documents),
        )
        logger.info(
            "HTTP reranker: модель=%s endpoint=%s",
            settings.rag_reranker_model,
            http_rr.endpoint,
        )
        return http_rr
    try:
        local_rr = QwenReranker(
            model_name=settings.rag_reranker_model,
            device=settings.rag_reranker_device,
            batch_size=settings.rag_reranker_batch_size,
        )
        logger.info(
            "Reranker инициализирован: модель=%s, device=%s",
            settings.rag_reranker_model,
            local_rr.device,
        )
    except (ImportError, OSError, ValueError, TypeError) as e:
        logger.warning(
            "Reranker не загружен (%s). RAG будет работать без reranker.",
            e,
        )
        return None
    else:
        return local_rr


def _init_llm_and_rag(app: FastAPI) -> None:
    """Инициализация LLM и RAG цепочки в app.state; при отсутствии LLM не
    трогает rag_chain."""
    llm = _create_llm()
    if llm is None:
        return
    fanout_llm = _create_fanout_llm()
    reranker = _create_reranker()
    postprocess_config = settings
    if getattr(settings, "rag_validate_consistency", False):
        postprocess_config = make_postprocess_config(settings, llm)
    app.state.rag_chain = create_rag_chain(
        vector_db_client=app.state.vector_db_client,
        es_client=app.state.es_client,
        embedding_vectorizer=app.state.embedding_vectorizer,
        llm=llm,
        qdrant_collection_name=settings.qdrant_collection_name,
        top_k_vector=settings.rag_top_k_vector,
        top_k_text=settings.rag_top_k_text,
        reranker=reranker,
        top_k_candidates=settings.rag_top_k_candidates,
        chain_type=settings.rag_chain_type,
        postprocess_config=postprocess_config,
        query_fanout_llm=fanout_llm,
    )
    # Deep Research LLM overrides (planner/reader/synthesis). Stored on rag_chain for router use.
    try:
        dr_llms: dict[str, Any] = {}
        if settings.llm_provider == "openai":
            planner_model = settings.deep_research_planner_model_name
            reader_model = settings.deep_research_reader_model_name
            synthesis_model = settings.deep_research_synthesis_model_name
            if planner_model:
                dr_llms["planner"] = _create_llm_openai_for_model(
                    model_name=str(planner_model).strip(),
                    enable_thinking=settings.deep_research_planner_enable_thinking,
                )
            if reader_model:
                dr_llms["reader"] = _create_llm_openai_for_model(
                    model_name=str(reader_model).strip(),
                    enable_thinking=settings.deep_research_reader_enable_thinking,
                )
            if synthesis_model:
                dr_llms["synthesis"] = _create_llm_openai_for_model(
                    model_name=str(synthesis_model).strip(),
                    enable_thinking=settings.deep_research_synthesis_enable_thinking,
                )
        # If a role LLM failed to create (None), drop it.
        dr_llms = {k: v for k, v in dr_llms.items() if v is not None}
        app.state.rag_chain._deep_research_llms = dr_llms
        if dr_llms:
            logger.info(
                "DeepResearch LLM overrides активны",
                roles=sorted(dr_llms.keys()),
            )
    except Exception:
        logger.exception("DeepResearch LLM overrides: failed to init (non-fatal)")
    logger.info("RAG цепочка успешно инициализирована")


def _start_metrics_if_no_llm(app: FastAPI) -> None:
    """Запуск сервера метрик, когда RAG не инициализирован (вызывать после
    _init_llm_and_rag)."""
    if getattr(app.state, "rag_chain", None) is not None:
        return
    metrics_port = getattr(settings, "metrics_port", 8001)
    start_metrics_server(port=metrics_port)


def _shutdown_flag(app: FastAPI) -> None:
    """Установка флага shutting_down в app.state."""
    app.state.shutting_down = True
    logger.info("Прием новых запросов остановлен")


async def _wait_active_requests() -> None:
    """Короткая пауза для завершения активных запросов."""
    try:
        await asyncio.sleep(2)
        logger.info("Ожидание завершения активных запросов...")
    except asyncio.CancelledError:
        logger.warning("Ожидание завершения запросов отменено")


async def _close_db() -> None:
    """Закрытие пула PostgreSQL."""
    try:
        logger.info("Закрытие соединений с PostgreSQL...")
        await asyncio.wait_for(db_session_manager.close(), timeout=10)
        logger.info("Соединения с PostgreSQL закрыты")
    except TimeoutError:
        logger.warning("Таймаут при закрытии PostgreSQL соединений")
    except OSError:
        logger.exception("Ошибка при закрытии PostgreSQL")


async def _close_es(app: FastAPI) -> None:
    """Закрытие клиента Elasticsearch."""
    es_client = getattr(app.state, "es_client", None)
    if not es_client:
        return
    try:
        logger.info("Закрытие соединения с Elasticsearch...")
        if hasattr(es_client, "close"):
            await asyncio.wait_for(es_client.close(), timeout=5)
        logger.info("Соединение с Elasticsearch закрыто")
    except TimeoutError:
        logger.warning("Таймаут при закрытии Elasticsearch")
    except OSError:
        logger.exception("Ошибка при закрытии Elasticsearch")


async def _close_qdrant(app: FastAPI) -> None:
    """Закрытие клиента Qdrant."""
    vector_db_client = getattr(app.state, "vector_db_client", None)
    if not vector_db_client:
        return
    try:
        logger.info("Закрытие соединения с Qdrant...")
        await asyncio.wait_for(vector_db_client.close(), timeout=5)
        logger.info("Соединение с Qdrant закрыто")
    except TimeoutError:
        logger.warning("Таймаут при закрытии Qdrant")
    except OSError:
        logger.exception("Ошибка при закрытии Qdrant")


async def _close_lightrag(app: FastAPI) -> None:
    """Закрытие HTTP клиента LightRAG (если был создан)."""
    client = getattr(app.state, "lightrag_client", None)
    if client is None:
        return
    try:
        await asyncio.wait_for(client.aclose(), timeout=5)
    except TimeoutError:
        logger.warning("Таймаут при закрытии LightRAG клиента")
    except (OSError, ConnectionError, TimeoutError, RuntimeError):
        logger.exception("Ошибка при закрытии LightRAG клиента")
    app.state.lightrag_client = None

async def _close_reranker(app: FastAPI) -> None:
    """Закрывает HTTP-клиент reranker (если он HTTP и поддерживает aclose)."""
    rag = getattr(app.state, "rag_chain", None)
    if rag is None:
        return
    retriever = getattr(rag, "retriever", None)
    if retriever is None:
        return
    rr = getattr(retriever, "_reranker", None)
    if rr is None:
        return
    close = getattr(rr, "aclose", None)
    if close is None:
        return
    try:
        await close()
    except (OSError, ConnectionError, TimeoutError, RuntimeError):
        logger.exception("Ошибка при закрытии HTTP reranker")


async def _close_cache() -> None:
    """Закрытие кэша (Redis)."""
    try:
        logger.info("Закрытие соединения с Redis...")
        await asyncio.wait_for(close_cache(), timeout=5)
        logger.info("Соединение с Redis закрыто")
    except TimeoutError:
        logger.warning("Таймаут при закрытии Redis")
    except OSError:
        logger.exception("Ошибка при закрытии Redis")


def _shutdown_telemetry() -> None:
    """Закрытие OpenTelemetry tracer."""
    try:
        from opentelemetry import trace
        from opentelemetry.sdk.trace import TracerProvider as SDKTracerProvider

        provider: trace.TracerProvider = trace.get_tracer_provider()
        if isinstance(provider, SDKTracerProvider):
            logger.info("Закрытие OpenTelemetry tracer...")
            provider.shutdown()
            logger.info("OpenTelemetry tracer закрыт")
    except (ImportError, OSError, ValueError) as e:
        logger.warning("Ошибка при закрытии OpenTelemetry: %s", e)


def _stop_metrics() -> None:
    """Остановка сервера метрик."""
    try:
        logger.info("Остановка сервера метрик...")
        stop_metrics_server()
        logger.info("Сервер метрик остановлен")
    except (ImportError, OSError) as e:
        logger.warning("Ошибка при остановке сервера метрик: %s", e)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Управление жизненным циклом приложения."""
    _init_logging()
    _patch_langchain_openai_reasoning_field()
    _init_telemetry(app)
    logger.info("Инициализация приложения Kirana...")
    _init_db()
    await _init_cache()
    await _init_llm_response_cache(app)
    _init_es(app)
    await _init_es_ping(app)
    _init_qdrant(app)
    await _init_qdrant_ping(app)
    _init_lightrag(app)
    await _init_lightrag_ping(app)
    _init_embedding(app)
    await _init_embedding_vector_cache(app)
    _init_llm_and_rag(app)
    _start_metrics_if_no_llm(app)
    logger.info("Приложение Kirana инициализировано")

    yield

    logger.info("Начало graceful shutdown приложения Kirana...")
    _shutdown_flag(app)
    await _wait_active_requests()
    await _close_db()
    await _close_es(app)
    await _close_qdrant(app)
    await _close_lightrag(app)
    await _close_reranker(app)
    await _close_embedding_vector_cache(app)
    await _close_llm_response_cache(app)
    await _close_cache()
    _shutdown_telemetry()
    _stop_metrics()
    logger.info("Graceful shutdown приложения Kirana завершен")
