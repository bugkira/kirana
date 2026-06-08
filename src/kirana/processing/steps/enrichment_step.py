# src/kirana/processing/steps/enrichment_step.py

import logging
from typing import Any

from langchain_core.prompts import PromptTemplate

from kirana.processing.common.llm_utils import LLM, invoke_llm
from kirana.processing.common.models import TextFragment
from kirana.processing.exceptions import EnrichmentError

logger = logging.getLogger(__name__)

# Промпт для суммаризации чанков
CHUNK_SUMMARY_PROMPT_TEMPLATE = """Создай краткое резюме следующего текста.

Текст:
{text}
{entities_block}
Резюме должно быть кратким (до {max_length} слов) и отражать основное содержание текста.{entity_instruction}

Резюме:"""


def _format_entities_block(entities: list[dict[str, Any]]) -> str:
    """Формирует блок канонических имён для промпта суммаризации."""
    lines: list[str] = []
    seen: set[tuple[str, str]] = set()
    for ent in entities:
        canonical = str(ent.get("canonical_name") or "").strip()
        surface = str(ent.get("entity_text") or "").strip()
        entity_type = str(ent.get("entity_type") or "").strip()
        label = canonical or surface
        if not label:
            continue
        key = (label, entity_type)
        if key in seen:
            continue
        seen.add(key)
        suffix = f" ({entity_type})" if entity_type else ""
        lines.append(f"- {label}{suffix}")
    if not lines:
        return ""
    return "\n\nИзвестные сущности фрагмента:\n" + "\n".join(lines) + "\n"


async def generate_chunk_summaries(
    *,
    fragments: list[TextFragment],
    llm: LLM | None,
    max_length: int = 100,
    use_entity_canonical_names: bool = False,
) -> None:
    """Генерирует резюме для каждого чанка через LLM.

    Модифицирует объекты TextFragment, записывая резюме в поле summary.

    Args:
        fragments: Список TextFragment для генерации резюме
        llm: Языковая модель для генерации резюме
        max_length: Максимальная длина резюме в словах
        use_entity_canonical_names: Добавлять в промпт канонические имена из fragment.entities

    Raises:
        EnrichmentError: При ошибках генерации резюме
    """
    if llm is None:
        return

    logger.info("Начинаем генерацию резюме для %s чанков...", len(fragments))

    prompt = PromptTemplate(
        template=CHUNK_SUMMARY_PROMPT_TEMPLATE,
        input_variables=["text", "max_length", "entities_block", "entity_instruction"],
    )

    successful_count = 0
    failed_count = 0

    for i, fragment in enumerate(fragments):
        if not (fragment.text or "").strip():
            continue
        try:
            entities_block = ""
            entity_instruction = ""
            if use_entity_canonical_names and fragment.entities:
                entities_block = _format_entities_block(fragment.entities)
                if entities_block:
                    entity_instruction = (
                        " При упоминании персонажей и локаций используй канонические "
                        "имена из списка выше, где это уместно."
                    )

            formatted_prompt = prompt.format(
                text=fragment.text,
                max_length=max_length,
                entities_block=entities_block,
                entity_instruction=entity_instruction,
            )

            summary_text = await invoke_llm(llm, formatted_prompt, stage="processing.chunk_summary")

            fragment.summary = summary_text
            successful_count += 1

            if (i + 1) % 10 == 0:
                logger.debug(
                    "Обработано %s/%s чанков для генерации резюме...",
                    i + 1,
                    len(fragments),
                )

        except Exception:
            failed_count += 1
            logger.exception("Ошибка генерации резюме для чанка (индекс %s)", i)

    logger.info(
        "Генерация резюме завершена: успешно %s, ошибок %s из %s чанков.",
        successful_count,
        failed_count,
        len(fragments),
    )

    if failed_count > 0 and successful_count == 0:
        msg = f"Не удалось сгенерировать резюме ни для одного из {len(fragments)} чанков."
        raise EnrichmentError(msg)
