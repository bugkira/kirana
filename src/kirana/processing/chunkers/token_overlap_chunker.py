# src/kirana/processing/chunkers/token_overlap_chunker.py

import logging
import re
from typing import Any, no_type_check

from transformers import AutoTokenizer

from kirana.processing.chunkers.validation import ChunkerParams
from kirana.processing.common.models import StructuredUnitInternal
from kirana.processing.exceptions import ChunkingError

from .base import BaseChunker

logger = logging.getLogger(__name__)


class TokenOverlapChunker(BaseChunker):
    def __init__(
        self,
        tokenizer_name_or_path: str,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        *,
        normalize_whitespace: bool = True,
    ):
        # Валидация через Pydantic
        params = ChunkerParams(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

        self.chunk_size = params.chunk_size
        self.chunk_overlap = params.chunk_overlap
        self.normalize_whitespace = normalize_whitespace
        self.tokenizer_name_or_path = tokenizer_name_or_path

        # Инициализация токенизатора (потенциально проблемная операция)
        try:
            self.tokenizer = _load_hf_tokenizer(tokenizer_name_or_path)
        except ImportError:
            logger.exception(
                "Библиотека transformers не установлена. "
                "Пожалуйста, установите ее: pip install transformers",
            )
            msg = "Transformers library not found. Cannot initialize tokenizer."
            raise ChunkingError(msg) from None
        except Exception as e:
            logger.exception("Не удалось загрузить токенизатор: %s", tokenizer_name_or_path)
            msg = f"Failed to load tokenizer '{tokenizer_name_or_path}'"
            raise ChunkingError(msg) from e

        # Логирование вне try-блока (безопасная операция)
        logger.info("Токенизатор '%s' успешно загружен.", tokenizer_name_or_path)

    def _prepare_for_chunking(self, unit: StructuredUnitInternal) -> tuple[list[int], str] | None:
        """Подготовка текста и токенов; None если текста нет или токены пусты
        (логирует и возвращает None)."""
        if not unit.text_content or not unit.text_content.strip():
            logger.debug(
                "Юнит '%s' не содержит текста, чанкинг пропущен.",
                unit.title or unit.internal_id,
            )
            return None
        text_to_chunk = unit.text_content
        if self.normalize_whitespace:
            text_to_chunk = re.sub(r"\s+", " ", text_to_chunk).strip()
        if not text_to_chunk:
            return None
        try:
            token_ids = self.tokenizer.encode(text_to_chunk, add_special_tokens=False)
        except Exception as e:
            logger.exception("Ошибка токенизации текста для юнита %s", unit.internal_id)
            msg = f"Tokenization error for unit {unit.internal_id}"
            raise ChunkingError(msg) from e
        if not token_ids:
            logger.warning(
                "Текст для юнита %s ('%s...') дал пустой список токенов.",
                unit.internal_id,
                text_to_chunk[:100],
            )
            return None
        return (token_ids, text_to_chunk)

    def chunk(self, *, unit: StructuredUnitInternal, language: str | None = None) -> list[str]:  # noqa: ARG002 (base signature)
        data = self._prepare_for_chunking(unit)
        if data is None:
            return []
        token_ids, _ = data
        total_tokens = len(token_ids)
        text_chunks: list[str] = []

        # step всегда будет > 0 из-за проверок в __init__
        step = self.chunk_size - self.chunk_overlap
        # Блок if step <= 0 удален как избыточный

        start_token_idx = 0
        while True:
            end_token_idx = start_token_idx + self.chunk_size
            current_token_window = token_ids[start_token_idx:end_token_idx]

            if not current_token_window:
                break

            chunk_text = self.tokenizer.decode(
                current_token_window,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True,  # Полезная опция для большинства токенизаторов
            ).strip()

            if chunk_text:
                text_chunks.append(chunk_text)
            else:
                logger.debug(
                    "Пустой чанк после декодирования окна токенов: %s для юнита %s",
                    current_token_window,
                    unit.internal_id,
                )

            if end_token_idx >= total_tokens:
                break

            start_token_idx += step

        logger.debug(
            "Юнит '%s' разбит на %s чанков.",
            unit.title or unit.internal_id,
            len(text_chunks),
        )
        return text_chunks


@no_type_check
def _load_hf_tokenizer(tokenizer_name_or_path: str) -> Any:
    """Вынос динамической загрузки токенизатора в отдельную no_type_check-
    функцию.

    Это убирает предупреждение mypy о вызове нетипизированной функции `from_pretrained`
    в типизированном контексте, при этом не меняя поведение кода.
    """
    return AutoTokenizer.from_pretrained(tokenizer_name_or_path, local_files_only=False)
