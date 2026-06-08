# src/kirana/processing/steps/coreference_step.py

from __future__ import annotations

import json
import logging
import re
import time
from typing import TYPE_CHECKING, Any, Literal, cast
from uuid import UUID

from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field

from kirana.config.settings import settings
from kirana.core.metrics import inc_llm_request
from kirana.processing.common.llm_utils import invoke_llm
from kirana.processing.exceptions import EnrichmentError

if TYPE_CHECKING:
    from langchain_core.language_models import BaseLanguageModel

    from kirana.processing.common.models import TextFragment

logger = logging.getLogger(__name__)


# ==============================================================================
# Pydantic-модели для Structured Output от LLM
# ==============================================================================


class EntityResolution(BaseModel):
    """Разрешение одного упоминания сущности."""

    mention_text: str = Field(description="Текст упоминания из NER")
    mention_type: str = Field(description="Тип сущности (PERSON, LOC, ORG и т.д.)")
    canonical_name: str | None = Field(
        None,
        description="Каноническое имя сущности, если определено. null если не удалось связать с контекстом.",
    )
    confidence: Literal["high", "medium", "low"] = Field(
        description="Уверенность в правильности разрешения",
    )


class NewEntity(BaseModel):
    """Новая каноническая сущность."""

    canonical_name: str = Field(description="Каноническое имя сущности")
    entity_type: str = Field(description="Тип сущности (PERSON, LOC, ORG и т.д.)")
    aliases: list[str] = Field(
        default_factory=list,
        description="Альтернативные имена, включая первое упоминание",
    )
    first_mention_text: str = Field(
        description="Текст первого упоминания (может отличаться от canonical_name)",
    )


class CoreferenceResolutionResponse(BaseModel):
    """Ответ LLM на запрос разрешения кореференций."""

    resolutions: list[EntityResolution] = Field(
        description="Список разрешений упоминаний в текущем чанке",
    )
    new_entities: list[NewEntity] = Field(
        default_factory=list,
        description="Новые канонические сущности, созданные для текущего чанка",
    )


class GlobalEntityCatalogEntry(BaseModel):
    """Единица глобального каталога сущностей для coref."""

    canonical_name: str = Field(
        description="Инвариантная форма имени сущности (желательно: лемма/именительный падеж).",
    )
    entity_type: str = Field(description="Тип сущности (PERSON, LOC, ORG и т.д.)")
    aliases: list[str] = Field(
        default_factory=list,
        description="Альтернативные формы/поверхности, включая первое упоминание и падежные варианты.",
    )
    first_mention_text: str = Field(
        description="Текст первого упоминания сущности в документе (как он выглядит в NER).",
    )


class GlobalEntityCatalogResponse(BaseModel):
    """Ответ LLM: извлеченный единый каталог сущностей для всего документа."""

    entities: list[GlobalEntityCatalogEntry] = Field(
        description="Список канонических сущностей, извлеченных из всех NER-упоминаний документа.",
    )


GLOBAL_ENTITY_CATALOG_SNAPSHOT_SCHEMA_VERSION = "1"


class GlobalEntityCatalogSnapshot(BaseModel):
    """Три слоя снимка глобального каталога (аудит / ручной разбор).

    Содержимое не проходит prune к реестру по фактическим упоминаниям —
    это состояние после извлечения и merge пересечений внутри каталога.
    """

    schema_version: str = GLOBAL_ENTITY_CATALOG_SNAPSHOT_SCHEMA_VERSION
    model_id: str | None = None
    raw_ner_stats: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Детерминированный агрегат NER (как вход каталога).",
    )
    llm_catalog_response: dict[str, Any] = Field(
        default_factory=dict,
        description="Сырой structured-ответ LLM до merge_overlapping_global_catalog_entries.",
    )
    pre_merge_entities: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Сериализация реестра после заполнения chunk_idx, до merge.",
    )
    merged_entities: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Реестр после merge (то, что идёт в linking / alias mining).",
    )
    llm_merge_audit: dict[str, Any] | None = Field(
        default=None,
        description="Аудит optional LLM merge дублей каталога (coref_llm_entity_merge).",
    )


class CoreferenceChunkLinkingResponse(BaseModel):
    """Ответ LLM для связывания упоминаний строго с глобальным каталогом.

    В этом режиме LLM не должна создавать новые сущности.
    """

    resolutions: list[EntityResolution] = Field(
        description="Список разрешений упоминаний в текущем чанке.",
    )


class AliasMiningMarkupResponse(BaseModel):
    """Ответ LLM для alias mining.

    ВАЖНО: LLM не должна пытаться возвращать числовые оффсеты.
    Вместо этого она возвращает `marked_chunk` — `current_chunk` с тегами `<alias ...>...</alias>`.
    Оффсеты извлекаются детерминированным парсером по сравнению с исходным `current_chunk`.
    """

    marked_chunk: str = Field(
        description=(
            "Текущий чанк с размеченными алиасами. Должен быть равен `current_chunk` "
            "после удаления тегов `<alias ...>` и `</alias>` (без иных правок текста)."
        ),
    )


# ==============================================================================
# Промпт для LLM
# ==============================================================================

COREFERENCE_PROMPT_TEMPLATE = """Ты специалист по разрешению кореферентности в русском языке.

Задача: Связать упоминания сущностей в текущем чанке с каноническими именами из контекста или создать новые канонические сущности.

Контекст (два предыдущих чанка):
{context_chunks}

Известные канонические сущности из контекста:
{known_entities}

Текущий чанк для анализа:
{current_chunk}

Упоминания сущностей в текущем чанке (из NER):
{entity_mentions}

Инструкции:
1. Если упоминание относится к известной сущности из контекста - используй её canonical_name
2. Если упоминание - новое (первое появление полного имени персонажа) - создай новую каноническую сущность в new_entities
3. Местоимения (он, она, они, ему, ей, их) и короткие упоминания должны быть связаны с контекстом
4. Если не можешь определить связь - установи canonical_name в null
5. **canonical_name** — только формы из русского текста (как в NER): кириллица, пробелы между словами. **Запрещены** латиница (Drake, Pykh), подчёркивания (Граф_Василевский_1) и суффиксы _1/_2.

Верни структурированный ответ согласно заданной схеме Pydantic.
"""

COREFERENCE_PHASE2_PROMPT_TEMPLATE = """Ты специалист по разрешению кореферентности в русском языке.

Это **второй проход** по документу: у тебя уже есть **полный черновой каталог** канонических сущностей после первого прохода и черновые связи упоминаний. Нужно **уточнить** разрешения с учётом глобального списка имён (намёки, интриги, дальние анафоры).

Глобальный каталог канонических сущностей (фиксирован для всего документа):
{global_entity_catalog}

Локальный контекст (несколько предыдущих чанков):
{context_chunks}

Текущий чанк:
{current_chunk}

Упоминания в текущем чанке (тип и текст NER; в скобках — черновое canonical_name с первого прохода, если было):
{entity_mentions}

Правила:
1. По возможности используй **только** canonical_name из глобального каталога; не придумывай новые варианты написания уже известной сущности.
2. Если упоминание однозначно относится к сущности из каталога — выставь её canonical_name; иначе null.
3. Если это действительно **новая** сущность, отсутствующая в каталоге — добавь её в new_entities (редкий случай пропуска в первом проходе).
4. Черновое имя из первого прохода может быть ошибочным; исправляй, опираясь на каталог и контекст.

Верни структурированный ответ согласно заданной схеме Pydantic.
"""


GLOBAL_ENTITY_CATALOG_PROMPT_TEMPLATE = """Ты специалист по извлечению сущностей из художественного текста.

Задача: построить единый каталог канонических сущностей на основе NER-упоминаний из документа.

Входные данные (NER):
{entity_mentions}

Инструкции:
1. Объедини упоминания, которые относятся к одной и той же сущности. **Одна личность = одна запись в списке** — не создавай две записи для одного человека под разными именами.
2. Для людей (PERSON): если в тексте одного и того же персонажа называют **титулом/ролью** (например, «графиня», «генерал») и **личным именем с отчеством/фамилией**, это **одна сущность**. Выбери `canonical_name` как **полное имя** (имя и отчество/фамилия), если оно явно есть в NER; иначе — основной устойчивый идентификатор персонажа. **Титул и все варианты имени обязательно перечисли в `aliases`.**
3. Для каждой сущности верни `canonical_name` в инвариантной форме (лемма/именительный падеж, как имя в справочнике).
4. Поле `aliases` заполни всеми наблюдаемыми поверхностями из входа, включая падежные/вариантные формы, титулы и обращения, относящиеся к этой же сущности.
5. `first_mention_text` — как выглядит первое упоминание этой сущности в исходном списке (текст NER).
6. **canonical_name** — строка из входных NER-упоминаний (кириллица), не транслит и не технический id: без латиницы, без `_`, без суффиксов `_1`.

Верни структурированный ответ согласно заданной схеме Pydantic.
"""


COREFERENCE_GLOBAL_CATALOG_LINKING_PROMPT_TEMPLATE = """Ты специалист по разрешению кореферентности в русском языке.

Это связывание упоминаний строго с готовым глобальным каталогом: **новые сущности создавать нельзя**.

Глобальный каталог сущностей (выбирай только `canonical_name` из него):
{global_entity_catalog}

Контекст (несколько предыдущих чанков по тексту):
{context_chunks}

Текущий чанк:
{current_chunk}

Упоминания сущностей в текущем чанке (из NER):
{entity_mentions}

Правила:
1. Для каждого упоминания подставь `canonical_name` из глобального каталога, если это та же сущность.
2. Если не уверен — поставь `canonical_name = null`.
3. `mention_text` и `mention_type` в ответе должны **точно** повторять входные значения из соответствующей строки NER.

Верни структурированный ответ согласно заданной схеме Pydantic.
"""


ALIAS_MINING_PROMPT_TEMPLATE = """Ты специалист по анализу художественного текста на русском языке.

Задача: в текущем чанке найти **прозвища/титулы/обращения/описательные упоминания персонажей**
(например: «очкарик», «старик», «граф», «профессор», «капитан», «рыжий», «детектив») и,
если возможно, привязать каждое к **одному** `canonical_name` из глобального каталога.

Глобальный каталог сущностей (каноны + уже известные aliases):
{global_entity_catalog}

Контекст (несколько предыдущих чанков по тексту):
{context_chunks}

Текущий чанк:
{current_chunk}

NER-упоминания в текущем чанке (если есть):
{ner_mentions}

Жёсткие правила:
1. Ты НЕ ДОЛЖЕН(ДОЛЖНА) возвращать числовые индексы (start/end). Это запрещено.
2. Вместо индексов верни `marked_chunk`: это **точно** `current_chunk`, но алиасы оберни тегами:
   `<alias entity_type="PERSON" canonical_name="..." confidence="high">Рыжий</alias>`
   - `canonical_name` может быть пустым или `null` (если не уверен).
   - `entity_type` обычно "PERSON".
   - `confidence`: "high" | "medium" | "low".
3. После удаления всех тегов `<alias ...>` и `</alias>` текст должен стать **буквально** равным `current_chunk`
   (нельзя менять регистр, пробелы, пунктуацию, кавычки, буквы).
4. Не размечай общие слова без референции («человек», «кто-то», «он», «она») — только явные обращения/титулы/прозвища.
5. Если не уверен в привязке — ставь `canonical_name=""` (пустая строка).

Верни структурированный ответ согласно заданной схеме Pydantic (поле `marked_chunk`).
"""


# ==============================================================================
# Классы для управления контекстом и реестра сущностей
# ==============================================================================


class EntityMetadata:
    """Метаданные канонической сущности в памяти."""

    def __init__(
        self,
        canonical_name: str,
        entity_type: str,
        first_mention_text: str,
        aliases: list[str],
        titles: list[str] | None = None,
        first_mention_chunk_idx: int | None = None,
    ):
        self.canonical_name = canonical_name
        self.entity_type = entity_type
        self.first_mention_text = first_mention_text
        self.aliases = aliases
        self.titles = titles or []
        self.first_mention_chunk_idx = first_mention_chunk_idx


class DocumentEntityRegistry:
    """Реестр канонических сущностей документа в памяти."""

    def __init__(self) -> None:
        # Маппинг: canonical_name -> метаданные сущности
        self._entities: dict[str, EntityMetadata] = {}

    def register_entity(
        self,
        canonical_name: str,
        entity_type: str,
        first_mention_text: str,
        aliases: list[str],
        titles: list[str] | None = None,
        first_mention_chunk_idx: int | None = None,
    ) -> None:
        """Регистрирует новую каноническую сущность."""
        from kirana.config import settings
        from kirana.processing.canonical_name_validation import sanitize_entity_canonical_fields

        canon, fm, al = sanitize_entity_canonical_fields(
            canonical_name,
            first_mention_text,
            aliases,
            enabled=settings.coref_canonical_name_validation_enabled,
        )
        if canon not in self._entities:
            self._entities[canon] = EntityMetadata(
                canonical_name=canon,
                entity_type=entity_type,
                first_mention_text=fm,
                aliases=al,
                titles=titles,
                first_mention_chunk_idx=first_mention_chunk_idx,
            )

    def get_entity_metadata(self, canonical_name: str) -> EntityMetadata | None:
        """Получает метаданные сущности по каноническому имени."""
        return self._entities.get(canonical_name)

    def list_all_canonical_names(self) -> list[str]:
        """Возвращает список всех канонических имён."""
        return list(self._entities.keys())

    def get_entities_for_context(self) -> list[str]:
        """Возвращает список канонических имён для контекста LLM."""
        return sorted(self._entities.keys())

    def clone(self) -> DocumentEntityRegistry:
        """Копия реестра (метаданные дублируются по значению)."""
        new_reg = DocumentEntityRegistry()
        for meta in self._entities.values():
            new_reg.register_entity(
                canonical_name=meta.canonical_name,
                entity_type=meta.entity_type,
                first_mention_text=meta.first_mention_text,
                aliases=list(meta.aliases),
                titles=list(getattr(meta, "titles", []) or []),
                first_mention_chunk_idx=meta.first_mention_chunk_idx,
            )
        return new_reg


def document_entity_registry_to_serializable_list(
    registry: DocumentEntityRegistry,
) -> list[dict[str, Any]]:
    """Экспорт реестра в JSON-совместимый список (для снимков каталога)."""
    out: list[dict[str, Any]] = []
    for name in sorted(registry.list_all_canonical_names()):
        meta = registry.get_entity_metadata(name)
        if not meta:
            continue
        out.append(
            {
                "canonical_name": meta.canonical_name,
                "entity_type": meta.entity_type,
                "first_mention_text": meta.first_mention_text,
                "aliases": list(meta.aliases),
                "titles": list(getattr(meta, "titles", []) or []),
                "first_mention_chunk_idx": meta.first_mention_chunk_idx,
            },
        )
    return out


def _add_alias_to_registry(
    *,
    registry: DocumentEntityRegistry,
    canonical_name: str,
    alias_text: str,
) -> bool:
    """Добавляет alias к сущности, если она существует в реестре."""
    meta = registry.get_entity_metadata(canonical_name)
    if meta is None:
        return False
    a = alias_text.strip()
    if not a:
        return False
    existing = {x.casefold().strip() for x in (meta.aliases or []) if str(x).strip()}
    if a.casefold() in existing:
        return False
    meta.aliases.append(a)
    return True


def _format_global_entity_catalog(registry: DocumentEntityRegistry) -> str:
    """Текстовый каталог сущностей для промпта phase 2."""
    lines: list[str] = []
    for name in sorted(registry.list_all_canonical_names()):
        meta = registry.get_entity_metadata(name)
        if not meta:
            continue
        al = ", ".join(meta.aliases) if meta.aliases else "—"
        tl = ", ".join(getattr(meta, "titles", []) or []) if getattr(meta, "titles", None) else "—"
        lines.append(
            f"- {meta.canonical_name} (тип: {meta.entity_type}; "
            f"первое упоминание: {meta.first_mention_text}; алиасы: {al}; титулы: {tl})",
        )
    return "\n".join(lines) if lines else "(каталог пуст)"


def _prune_registry_to_fragment_mentions(
    registry: DocumentEntityRegistry,
    fragments: list[TextFragment],
) -> DocumentEntityRegistry:
    """Оставляет в реестре только сущности, на которые есть хотя бы одно mention с canonical_name."""
    used: set[str] = set()
    for fragment in fragments:
        for entity_dict in fragment.entities:
            cn = entity_dict.get("canonical_name")
            if isinstance(cn, str) and cn.strip():
                used.add(cn.strip())
    pruned = DocumentEntityRegistry()
    for name in sorted(used):
        meta = registry.get_entity_metadata(name)
        if meta:
            pruned.register_entity(
                canonical_name=meta.canonical_name,
                entity_type=meta.entity_type,
                first_mention_text=meta.first_mention_text,
                aliases=list(meta.aliases),
                first_mention_chunk_idx=meta.first_mention_chunk_idx,
            )
    return pruned


def _sorted_document_fragments(fragments: list[TextFragment]) -> list[TextFragment]:
    return sorted(
        fragments,
        key=lambda f: (
            f.parent_unit_db_id or UUID(int=0),
            f.sequence_order_in_unit,
        ),
    )


def ner_mention_stats_for_global_catalog(
    fragments: list[TextFragment],
) -> list[dict[str, Any]]:
    """Уникальные пары (entity_text, entity_type) с частотой и индексом первого фрагмента.

    Совпадает с логикой ``extract_global_entity_catalog`` — единственный сырой вход LLM
    для глобального каталога (без полного текста документа).
    """
    sorted_fragments = _sorted_document_fragments(fragments)
    mention_stats: dict[tuple[str, str], dict[str, Any]] = {}
    for frag_idx, fragment in enumerate(sorted_fragments):
        for entity_dict in fragment.entities:
            et = entity_dict.get("entity_text")
            typ = entity_dict.get("entity_type")
            if not isinstance(et, str) or not isinstance(typ, str):
                continue
            key = (et, typ)
            if key not in mention_stats:
                mention_stats[key] = {
                    "text": et,
                    "type": typ,
                    "count": 0,
                    "first_idx": frag_idx,
                }
            mention_stats[key]["count"] += 1
    return sorted(mention_stats.values(), key=lambda x: x["first_idx"])


def format_global_catalog_ner_block(mention_items: list[dict[str, Any]]) -> str:
    """Текст блока NER для ``GLOBAL_ENTITY_CATALOG_PROMPT_TEMPLATE``."""
    if not mention_items:
        return ""
    return "\n".join(
        f"- {item['text']} ({item['type']}) [count: {item['count']}]"
        for item in mention_items
    )


class CoreferenceContext:
    """Хранит контекст для разрешения кореференций."""

    def __init__(self, max_chunks: int | None = None) -> None:
        self.resolved_chunks: list[tuple[str, list[str]]] = []
        # (text, canonical_entities) - текст чанка и список канонических имен сущностей
        self._max_chunks = max_chunks if max_chunks is not None else settings.coref_context_chunks

    def add_resolved_chunk(self, text: str, canonical_entities: list[str]) -> None:
        """Добавить разрешённый чанк в контекст."""
        self.resolved_chunks.append((text, canonical_entities))
        # Оставить только последние N чанков для контекста промпта (из конфига)
        if len(self.resolved_chunks) > self._max_chunks:
            self.resolved_chunks.pop(0)

    def get_context_text(self) -> str:
        """Получить текст двух предыдущих чанков для промпта."""
        if not self.resolved_chunks:
            return ""
        return "\n\n".join([text for text, _ in self.resolved_chunks])

    def get_known_entities_list(self) -> str:
        """Получить список известных канонических сущностей для промпта."""
        all_entities: set[str] = set()
        for _, entities in self.resolved_chunks:
            all_entities.update(entities)
        return ", ".join(sorted(all_entities))


def _normalized_alias_candidates(
    *,
    canonical_name: str,
    aliases: list[str],
    first_mention_text: str,
) -> list[str]:
    """Нормализует кандидатов алиасов в набор поисковых строк."""
    out = [
        str(s).strip()
        for s in (first_mention_text, canonical_name, *aliases)
        if s and str(s).strip()
    ]
    # Убираем дубликаты при сохранении порядка
    seen: set[str] = set()
    uniq: list[str] = []
    for s in out:
        sc = s.casefold()
        if sc not in seen:
            seen.add(sc)
            uniq.append(s)
    return uniq


def _find_first_mention_chunk_idx(
    *,
    sorted_fragments: list[TextFragment],
    entity_type: str,
    candidate_texts: list[str],
) -> int | None:
    """Ищет индекс первого чанка, где встречается одна из кандидатных форм."""
    if not candidate_texts:
        return None
    candidates_cf = {c.casefold().strip() for c in candidate_texts if c.strip()}
    if not candidates_cf:
        return None
    for idx, frag in enumerate(sorted_fragments):
        for ent in frag.entities:
            et = ent.get("entity_text")
            typ = ent.get("entity_type")
            if not isinstance(et, str) or not isinstance(typ, str):
                continue
            if typ.strip() != entity_type.strip():
                continue
            if et.casefold().strip() in candidates_cf:
                return idx
    return None


def _coerce_document_canonical_name(suggested: str, mention_text: str = "") -> str:
    """Приводит canonical_name к форме из текста документа (см. canonical_name_validation)."""
    from kirana.config import settings
    from kirana.processing.canonical_name_validation import sanitize_entity_canonical_fields

    canon, _, _ = sanitize_entity_canonical_fields(
        suggested,
        mention_text or suggested,
        [],
        enabled=settings.coref_canonical_name_validation_enabled,
    )
    return canon


def _surface_strings_for_merge(meta: EntityMetadata) -> set[str]:
    """Нормализованные строки для сравнения пересечений (одна сущность — пересекающиеся имена)."""
    out: set[str] = set()
    for s in (
        meta.canonical_name,
        meta.first_mention_text,
        *(meta.aliases or []),
    ):
        if isinstance(s, str):
            t = s.casefold().strip()
            if t:
                out.add(t)
    return out


def _pick_preferred_canonical_name(candidates: list[str]) -> str:
    """Предпочитает полное имя (несколько слов) и более информативную строку."""
    uniq: list[str] = []
    seen: set[str] = set()
    for c in candidates:
        x = (c or "").strip()
        if not x:
            continue
        k = x.casefold()
        if k not in seen:
            seen.add(k)
            uniq.append(x)
    if not uniq:
        return ""
    scored: list[tuple[tuple[int, int], str]] = []
    for c in uniq:
        parts = c.split()
        # больше токенов и длина — чаще «Фамилия Имя» / «Имя Отчество»
        scored.append(((len(parts), len(c)), c))
    scored.sort(key=lambda t: t[0], reverse=True)
    return scored[0][1]


def merge_overlapping_global_catalog_entries(  # noqa: C901, PLR0912, PLR0915
    registry: DocumentEntityRegistry,
) -> DocumentEntityRegistry:
    """Сливает записи глобального каталога с непустым пересечением имён/алиасов.

    Закрывает случаи, когда LLM всё же вернул две строки на одного человека, но положил
    пересекающиеся формы в ``aliases`` / ``canonical_name``. Если пересечения нет
    (например, только «графиня» vs только «Анна Федотовна» без общих строк), слияние не делается.
    """
    names = registry.list_all_canonical_names()
    metas = [registry.get_entity_metadata(n) for n in names]
    metas = [m for m in metas if m is not None]
    n = len(metas)
    if n <= 1:
        return registry

    surfaces = [_surface_strings_for_merge(m) for m in metas]
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj

    for i in range(n):
        for j in range(i + 1, n):
            if metas[i].entity_type != metas[j].entity_type:
                continue
            if surfaces[i] & surfaces[j]:
                union(i, j)

    groups: dict[int, list[int]] = {}
    for i in range(n):
        r = find(i)
        groups.setdefault(r, []).append(i)

    out = DocumentEntityRegistry()
    for idxs in groups.values():
        if len(idxs) == 1:
            m = metas[idxs[0]]
            out.register_entity(
                canonical_name=m.canonical_name,
                entity_type=m.entity_type,
                first_mention_text=m.first_mention_text,
                aliases=list(m.aliases),
                titles=list(getattr(m, "titles", []) or []),
                first_mention_chunk_idx=m.first_mention_chunk_idx,
            )
            continue
        group_metas = [metas[i] for i in idxs]
        all_surfaces: list[str] = []
        for m in group_metas:
            all_surfaces.append(m.canonical_name)
            all_surfaces.append(m.first_mention_text)
            all_surfaces.extend(m.aliases or [])
        survivor = _pick_preferred_canonical_name(all_surfaces)
        if not survivor:
            survivor = group_metas[0].canonical_name
        alias_set: set[str] = set()
        for s in all_surfaces:
            t = (s or "").strip()
            if t and t.casefold() != survivor.casefold():
                alias_set.add(t)
        merged_aliases = sorted(alias_set, key=lambda x: str(x).casefold())
        chunk_idxs = [m.first_mention_chunk_idx for m in group_metas if m.first_mention_chunk_idx is not None]
        first_idx = min(chunk_idxs) if chunk_idxs else None
        first_mention = group_metas[0].first_mention_text
        for m in sorted(group_metas, key=lambda x: (x.first_mention_chunk_idx is None, x.first_mention_chunk_idx or 10**9)):
            if m.first_mention_chunk_idx == first_idx:
                first_mention = m.first_mention_text
                break
        et = group_metas[0].entity_type
        titles_out: list[str] = []
        for m in group_metas:
            titles_out.extend(list(getattr(m, "titles", []) or []))
        out.register_entity(
            canonical_name=survivor,
            entity_type=et,
            first_mention_text=first_mention.strip() if isinstance(first_mention, str) else survivor,
            aliases=merged_aliases,
            titles=titles_out,
            first_mention_chunk_idx=first_idx,
        )
    return out


async def extract_global_entity_catalog(  # noqa: C901, PLR0911, PLR0912
    *,
    fragments: list[TextFragment],
    context: Any,  # ProcessedDocContext
    llm: BaseLanguageModel[Any] | None,
    model_id: str | None = None,
) -> tuple[DocumentEntityRegistry | None, GlobalEntityCatalogSnapshot | None]:
    """Извлекает глобальный каталог сущностей по всему документу (1 LLM-вызов).

    Возвращает реестр после merge пересечений и снимок слоёв (NER / LLM raw / pre-merge / merged).
    """
    if not fragments:
        return None, None
    if llm is None:
        return None, None
    if getattr(context, "processed_doc_id", None) is None:
        return None, None

    mention_items = ner_mention_stats_for_global_catalog(fragments)
    entity_mentions_lines = format_global_catalog_ner_block(mention_items)
    if not entity_mentions_lines:
        return None, None

    prompt = GLOBAL_ENTITY_CATALOG_PROMPT_TEMPLATE.format(
        entity_mentions=entity_mentions_lines,
    )

    logger.info(
        "Global entity catalog extraction: %s unique mentions...",
        len(mention_items),
    )
    logger.info(
        "Global entity catalog: invoking LLM (prompt_chars=%s structured=%s)",
        len(prompt),
        hasattr(llm, "with_structured_output"),
    )

    # structured LLM с поддержкой Pydantic-модели
    try:
        if hasattr(llm, "with_structured_output"):
            structured_llm = llm.with_structured_output(GlobalEntityCatalogResponse)
            use_structured_output = True
        else:
            structured_llm = llm
            use_structured_output = False
            logger.warning(
                "LLM не поддерживает with_structured_output, используется обычный вызов.",
            )
    except Exception as e:  # noqa: BLE001
        logger.warning("Не удалось создать structured LLM: %s", e)
        structured_llm = llm
        use_structured_output = False

    try:
        t_llm = time.monotonic()
        if use_structured_output:
            raw_response = await structured_llm.ainvoke([HumanMessage(content=prompt)])
            response = cast("GlobalEntityCatalogResponse", raw_response)
        else:
            result_text = await invoke_llm(llm, prompt, stage="processing.coref_global_catalog_fallback")
            response_dict = json.loads(result_text)
            response = GlobalEntityCatalogResponse(**response_dict)
        logger.info(
            "Global entity catalog: LLM returned %s canonical rows in %.2fs",
            len(response.entities),
            time.monotonic() - t_llm,
        )
    except Exception:
        logger.exception(
            "Global entity catalog extraction failed after %.2fs",
            time.monotonic() - t_llm,
        )
        return None, None

    sorted_fragments = _sorted_document_fragments(fragments)
    entity_registry = DocumentEntityRegistry()
    # Заполним first_mention_chunk_idx, чтобы storage_step мог поставить first_mention_chunk_id.
    for entry in response.entities:
        canonical = entry.canonical_name.strip() if isinstance(entry.canonical_name, str) else ""
        if not canonical:
            continue
        aliases = [a.strip() for a in entry.aliases if isinstance(a, str) and a.strip()]
        first_text = (
            entry.first_mention_text.strip()
            if isinstance(entry.first_mention_text, str) and entry.first_mention_text.strip()
            else (aliases[0] if aliases else canonical)
        )

        candidate_texts = _normalized_alias_candidates(
            canonical_name=canonical,
            aliases=aliases,
            first_mention_text=first_text,
        )

        first_mention_chunk_idx = _find_first_mention_chunk_idx(
            sorted_fragments=sorted_fragments,
            entity_type=entry.entity_type,
            candidate_texts=candidate_texts,
        )

        entity_registry.register_entity(
            canonical_name=canonical,
            entity_type=entry.entity_type,
            first_mention_text=first_text,
            aliases=aliases,
            first_mention_chunk_idx=first_mention_chunk_idx,
        )

    merged = merge_overlapping_global_catalog_entries(entity_registry)
    if len(merged.list_all_canonical_names()) != len(entity_registry.list_all_canonical_names()):
        logger.info(
            "Global entity catalog: merged overlapping entries (before=%s, after=%s)",
            len(entity_registry.list_all_canonical_names()),
            len(merged.list_all_canonical_names()),
        )

    from kirana.processing.entity_catalog_llm_merge import apply_optional_llm_entity_catalog_merge

    llm_merge_audit: dict[str, Any] | None = None
    merged, llm_merge_audit = await apply_optional_llm_entity_catalog_merge(
        registry=merged,
        fragments=fragments,
        llm=llm,
    )

    effective_model_id = model_id if model_id is not None else settings.llm_model_name
    snapshot = GlobalEntityCatalogSnapshot(
        model_id=effective_model_id,
        raw_ner_stats=[dict(x) for x in mention_items],
        llm_catalog_response=response.model_dump(),
        pre_merge_entities=document_entity_registry_to_serializable_list(entity_registry),
        merged_entities=document_entity_registry_to_serializable_list(merged),
        llm_merge_audit=llm_merge_audit,
    )
    return merged, snapshot


async def resolve_coreferences_global_catalog_first(  # noqa: C901, PLR0911, PLR0912, PLR0915
    *,
    fragments: list[TextFragment],
    context: Any,  # ProcessedDocContext
    llm: BaseLanguageModel[Any] | None,
    model_id: str | None = None,
    skip_linking: bool = False,
    stats: dict[str, int] | None = None,
) -> tuple[DocumentEntityRegistry | None, GlobalEntityCatalogSnapshot | None]:
    """Resolve coref via LLM using a global catalog first.

    Алгоритм:
    1) 1 LLM-вызов: извлечь глобальный каталог сущностей по всему документу.
    2) Alias mining: по 1 LLM-вызову на чанк.
    3) (опционально) Для каждого чанка: связать упоминания **строго** с `canonical_name`
       из каталога — отключается ``skip_linking=True`` (eval alias mining без per-chunk linking).

    ``stats`` — опциональный счётчик ``{"llm_calls": N}`` для бенчмарков eval.

    Возвращает реестр после prune по фактическим упоминаниям и снимок каталога
    (без prune — для аудита).
    """
    if not fragments:
        return None, None
    if llm is None:
        return None, None
    if getattr(context, "processed_doc_id", None) is None:
        return None, None

    logger.info(
        "Coref (global_catalog_first): start for %s fragments doc %s...",
        len(fragments),
        context.processed_doc_id,
    )

    sorted_fragments = _sorted_document_fragments(fragments)

    global_registry, catalog_snapshot = await extract_global_entity_catalog(
        fragments=fragments,
        context=context,
        llm=llm,
        model_id=model_id,
    )
    if stats is not None:
        stats["llm_calls"] = stats.get("llm_calls", 0) + 1
    if global_registry is None or not global_registry.list_all_canonical_names():
        logger.warning("Coref (global_catalog_first): empty global catalog.")
        return None, None

    logger.info(
        "Coref (global_catalog_first): global catalog OK, canonical_names=%s",
        len(global_registry.list_all_canonical_names()),
    )

    # Alias mining: пополняем aliases в глобальном каталоге (и собираем mentions для storage).
    # Сохранение в PG делается на этапе storage_step; здесь только подготовка и обновление registry.
    logger.info(
        "Coref (global_catalog_first): starting alias_mining for %s sorted fragments…",
        len(sorted_fragments),
    )
    t_alias = time.monotonic()
    mined_alias_mentions_by_fragment = await run_alias_mining(
        fragments=fragments,
        context=context,
        llm=llm,
        global_registry=global_registry,
    )
    if stats is not None:
        stats["llm_calls"] = stats.get("llm_calls", 0) + len(sorted_fragments)
    logger.info(
        "Coref (global_catalog_first): alias_mining finished in %.2fs",
        time.monotonic() - t_alias,
    )
    for frag, mined in zip(sorted_fragments, mined_alias_mentions_by_fragment, strict=False):
        if not mined:
            continue
        frag.entities.extend(mined)

    allowed_canonical_names = set(global_registry.list_all_canonical_names())
    global_catalog_text = _format_global_entity_catalog(global_registry)

    if skip_linking:
        logger.info(
            "Coref (global_catalog_first): skip_linking=True — per-chunk catalog linking skipped "
            "(%s fragments)",
            len(sorted_fragments),
        )
        pruned = _prune_registry_to_fragment_mentions(global_registry, sorted_fragments)
        return pruned, catalog_snapshot

    logger.info(
        "Coref (global_catalog_first): starting per-chunk catalog linking (%s fragments, log each 10th)…",
        len(sorted_fragments),
    )

    # structured LLM с поддержкой Pydantic-модели для chunk linking
    try:
        if hasattr(llm, "with_structured_output"):
            structured_llm = llm.with_structured_output(CoreferenceChunkLinkingResponse)
            use_structured_output = True
        else:
            structured_llm = llm
            use_structured_output = False
            logger.warning(
                "LLM не поддерживает with_structured_output, используется обычный вызов.",
            )
    except Exception as e:  # noqa: BLE001
        logger.warning("Не удалось создать structured LLM для chunk linking: %s", e)
        structured_llm = llm
        use_structured_output = False

    coref_context = CoreferenceContext()
    successful_count = 0
    failed_count = 0

    for fragment_idx, fragment in enumerate(sorted_fragments):
        if not fragment.entities:
            coref_context.add_resolved_chunk(fragment.text, [])
            continue

        try:
            entity_mentions_text = "\n".join(
                [
                    f"- {entity.get('entity_text', '')} ({entity.get('entity_type', '')})"
                    for entity in fragment.entities
                ],
            )

            prompt = COREFERENCE_GLOBAL_CATALOG_LINKING_PROMPT_TEMPLATE.format(
                global_entity_catalog=global_catalog_text or "(каталог пуст)",
                context_chunks=coref_context.get_context_text()
                or "(нет предыдущих чанков)",
                current_chunk=fragment.text,
                entity_mentions=entity_mentions_text,
            )

            if use_structured_output:
                try:
                    raw_response = await structured_llm.ainvoke(
                        [HumanMessage(content=prompt)],
                    )
                    response = cast("CoreferenceChunkLinkingResponse", raw_response)
                except (ValueError, TypeError, RuntimeError, OSError) as e:
                    logger.warning(
                        "Chunk linking structured output failed for fragment %s, fallback: %s",
                        fragment_idx,
                        e,
                    )
                    result_text = await invoke_llm(llm, prompt, stage="processing.coref_linking_fallback")
                    response_dict = json.loads(result_text)
                    response = CoreferenceChunkLinkingResponse(**response_dict)
            else:
                result_text = await invoke_llm(llm, prompt, stage="processing.coref_linking_no_structured")
                response_dict = json.loads(result_text)
                response = CoreferenceChunkLinkingResponse(**response_dict)

            mention_map: dict[tuple[str, str], dict[str, Any]] = {}
            for entity_dict in fragment.entities:
                key = (entity_dict.get("entity_text", ""), entity_dict.get("entity_type", ""))
                mention_map[key] = entity_dict

            canonical_entities_in_chunk: list[str] = []

            for resolution in response.resolutions:
                key = (resolution.mention_text, resolution.mention_type)
                resolved_entity_dict = mention_map.get(key)
                if resolved_entity_dict is None:
                    continue

                cn = resolution.canonical_name
                if isinstance(cn, str) and cn in allowed_canonical_names:
                    resolved_entity_dict["canonical_name"] = cn
                    if cn not in canonical_entities_in_chunk:
                        canonical_entities_in_chunk.append(cn)
                else:
                    resolved_entity_dict["canonical_name"] = None

            coref_context.add_resolved_chunk(fragment.text, canonical_entities_in_chunk)
            successful_count += 1

            if (fragment_idx + 1) % 10 == 0:
                logger.info(
                    "Coref global_catalog_first processed %s/%s fragments...",
                    fragment_idx + 1,
                    len(sorted_fragments),
                )

        except Exception:
            failed_count += 1
            logger.exception("Coref global_catalog_first failed for fragment index %s", fragment_idx)

    if stats is not None:
        stats["llm_calls"] = stats.get("llm_calls", 0) + successful_count + failed_count

    logger.info(
        "Coref global_catalog_first done: success %s, failed %s out of %s fragments.",
        successful_count,
        failed_count,
        len(sorted_fragments),
    )

    if failed_count > 0 and successful_count == 0:
        msg = (
            "Coref global_catalog_first: не удалось разрешить кореференции ни для одного чанка "
            f"из {len(sorted_fragments)}."
        )
        raise EnrichmentError(msg)

    # Оставляем в реестре только сущности, на которые ссылаются упоминания после linking.
    pruned = _prune_registry_to_fragment_mentions(global_registry, sorted_fragments)
    return pruned, catalog_snapshot


def _validate_alias_substring(
    *,
    chunk_text: str,
    alias_text: str,
    start: int,
    end: int,
) -> bool:
    if start < 0 or end < 0 or end < start or end > len(chunk_text):
        return False
    return chunk_text[start:end] == alias_text


def _find_alias_in_original(
    chunk_text: str,
    alias_text: str,
    hint_start: int,
) -> tuple[int, int] | None:
    """Find *alias_text* in *chunk_text*, preferring the occurrence closest to *hint_start*."""
    if not alias_text:
        return None
    positions: list[int] = []
    idx = chunk_text.find(alias_text)
    while idx != -1:
        positions.append(idx)
        idx = chunk_text.find(alias_text, idx + 1)
    if not positions:
        return None
    best = min(positions, key=lambda p: abs(p - hint_start))
    return best, best + len(alias_text)


_ALIAS_ATTR_RE = re.compile(r'(\w+)\s*=\s*"([^"]*)"')


def _strip_alias_tags(marked_chunk: str) -> str:
    out: list[str] = []
    i = 0
    n = len(marked_chunk)
    while i < n:
        if marked_chunk.startswith("</alias>", i):
            i += len("</alias>")
            continue
        if marked_chunk.startswith("<alias", i):
            j = marked_chunk.find(">", i)
            if j == -1:
                out.append(marked_chunk[i:])
                break
            i = j + 1
            continue
        out.append(marked_chunk[i])
        i += 1
    return "".join(out)


def _parse_alias_open_tag(tag: str) -> dict[str, str]:
    attrs: dict[str, str] = {}
    for k, v in _ALIAS_ATTR_RE.findall(tag):
        attrs[k] = v
    return attrs


def _extract_alias_spans_from_marked_chunk(*, marked_chunk: str) -> tuple[str, list[dict[str, Any]]]:
    plain_parts: list[str] = []
    spans: list[dict[str, Any]] = []
    i = 0
    n = len(marked_chunk)
    plain_len = 0
    while i < n:
        if marked_chunk.startswith("<alias", i):
            tag_end = marked_chunk.find(">", i)
            if tag_end == -1:
                plain_parts.append(marked_chunk[i:])
                break
            open_tag = marked_chunk[i : tag_end + 1]
            attrs = _parse_alias_open_tag(open_tag)
            i = tag_end + 1
            close_idx = marked_chunk.find("</alias>", i)
            if close_idx == -1:
                plain_parts.append(marked_chunk[i:])
                break
            alias_text = marked_chunk[i:close_idx]
            start = plain_len
            plain_parts.append(alias_text)
            plain_len += len(alias_text)
            end = plain_len
            spans.append(
                {
                    "alias_text": alias_text,
                    "start": start,
                    "end": end,
                    "entity_type": attrs.get("entity_type") or "PERSON",
                    "canonical_name": (attrs.get("canonical_name") or None),
                    "confidence": attrs.get("confidence") or "low",
                },
            )
            i = close_idx + len("</alias>")
            continue
        if marked_chunk.startswith("</alias>", i):
            i += len("</alias>")
            continue
        plain_parts.append(marked_chunk[i])
        plain_len += 1
        i += 1
    return "".join(plain_parts), spans


async def run_alias_mining(  # noqa: C901, PLR0912, PLR0915
    *,
    fragments: list[TextFragment],
    context: Any,
    llm: BaseLanguageModel[Any] | None,
    global_registry: DocumentEntityRegistry,
) -> list[list[dict[str, Any]]]:
    """Alias mining по чанкам: извлекает descriptive mentions и обновляет aliases в реестре.

    Возвращает список mined-mentions по фрагментам (в порядке sorted_fragments):
    каждый элемент — список dict с полями для последующего сохранения в PG.
    """
    if not fragments or llm is None:
        return [[] for _ in fragments]
    if getattr(context, "processed_doc_id", None) is None:
        return [[] for _ in fragments]

    sorted_fragments = _sorted_document_fragments(fragments)
    mined_by_fragment: list[list[dict[str, Any]]] = [[] for _ in sorted_fragments]
    n_frag = len(sorted_fragments)
    logger.info(
        "Alias mining: %s fragments (log progress each 25th with prompt_chars after LLM)",
        n_frag,
    )

    allowed_canonical_names = set(global_registry.list_all_canonical_names())
    global_catalog_text = _format_global_entity_catalog(global_registry)

    try:
        if hasattr(llm, "with_structured_output"):
            structured_llm = llm.with_structured_output(AliasMiningMarkupResponse)
            use_structured_output = True
        else:
            structured_llm = llm
            use_structured_output = False
            logger.warning("LLM без with_structured_output — alias mining в fallback-режиме.")
    except Exception as e:  # noqa: BLE001
        logger.warning("Alias mining: structured output недоступен, fallback: %s", e)
        structured_llm = llm
        use_structured_output = False

    coref_context = CoreferenceContext()
    t0 = time.monotonic()

    for fragment_idx, fragment in enumerate(sorted_fragments):
        if not fragment.text or not fragment.text.strip():
            coref_context.add_resolved_chunk(fragment.text, [])
            continue

        ner_mentions = (
            "\n".join(
                [
                    f"- {e.get('entity_text', '')} ({e.get('entity_type', '')})"
                    for e in (fragment.entities or [])
                ],
            )
            or "(нет NER упоминаний)"
        )

        prompt = ALIAS_MINING_PROMPT_TEMPLATE.format(
            global_entity_catalog=global_catalog_text or "(каталог пуст)",
            context_chunks=coref_context.get_context_text() or "(нет предыдущих чанков)",
            current_chunk=fragment.text,
            ner_mentions=ner_mentions,
        )

        try:
            t_llm = time.monotonic()
            if use_structured_output:
                raw = await structured_llm.ainvoke([HumanMessage(content=prompt)])
                response = cast("AliasMiningMarkupResponse", raw)
            else:
                result_text = await invoke_llm(llm, prompt, stage="processing.coref_alias_mining_fallback")
                response_dict = json.loads(result_text)
                response = AliasMiningMarkupResponse(**response_dict)
            if (fragment_idx + 1) % 25 == 0 or fragment_idx == 0:
                logger.info(
                    "Alias mining: fragment %s/%s prompt_chars=%s llm_s=%.2f",
                    fragment_idx + 1,
                    n_frag,
                    len(prompt),
                    time.monotonic() - t_llm,
                )
        except Exception:
            logger.exception("Alias mining failed for fragment index %s", fragment_idx)
            coref_context.add_resolved_chunk(fragment.text, [])
            continue

        marked = response.marked_chunk
        if not isinstance(marked, str) or not marked.strip():
            coref_context.add_resolved_chunk(fragment.text, [])
            continue
        plain, spans = _extract_alias_spans_from_marked_chunk(marked_chunk=marked)
        text_matches = plain == fragment.text
        if not text_matches:
            if not spans:
                logger.debug(
                    "Alias mining: marked_chunk mismatch for fragment_idx=%s "
                    "(plain_chars=%s orig_chars=%s), no spans — skipping",
                    fragment_idx, len(plain), len(fragment.text),
                )
                coref_context.add_resolved_chunk(fragment.text, [])
                continue
            logger.debug(
                "Alias mining: marked_chunk text differs for fragment_idx=%s "
                "(plain_chars=%s orig_chars=%s) — recovering span offsets",
                fragment_idx, len(plain), len(fragment.text),
            )

        accepted: list[dict[str, Any]] = []
        for s in spans:
            alias_text = s["alias_text"]
            start = int(s["start"])
            end = int(s["end"])
            if text_matches:
                if not _validate_alias_substring(
                    chunk_text=fragment.text, alias_text=alias_text,
                    start=start, end=end,
                ):
                    continue
            else:
                recovered = _find_alias_in_original(fragment.text, alias_text, start)
                if recovered is None:
                    continue
                start, end = recovered
            cn = s.get("canonical_name")
            if cn is not None and cn not in allowed_canonical_names:
                cn = None
            if cn is not None:
                _add_alias_to_registry(registry=global_registry, canonical_name=cn, alias_text=alias_text)
            conf = str(s.get("confidence") or "low")
            confidence_to_score: dict[str, float] = {"high": 0.9, "medium": 0.7, "low": 0.5}
            confidence_score = confidence_to_score.get(conf, 0.5)
            entity_type = str(s.get("entity_type") or "PERSON")
            # deterministic evidence window
            ev_left = max(0, start - 30)
            ev_right = min(len(fragment.text), end + 30)
            evidence = fragment.text[ev_left:ev_right]
            accepted.append(
                {
                    "entity_text": alias_text,
                    "entity_type": entity_type,
                    "start_offset_in_chunk": start,
                    "end_offset_in_chunk": end,
                    "canonical_name": cn,
                    "confidence_score": confidence_score,
                    "ner_model_used": "alias_mining_llm",
                    "evidence": evidence,
                },
            )

        mined_by_fragment[fragment_idx] = accepted
        if fragment_idx == 0 or (spans and not accepted):
            logger.info(
                "Alias mining: fragment_idx=%s spans_out=%s accepted=%s",
                fragment_idx,
                len(spans),
                len(accepted),
            )
        # Для диалогов полезно сохранять текст в контекст (без сущностей — они в каталоге)
        coref_context.add_resolved_chunk(fragment.text, [])

    logger.info(
        "Alias mining: finished all %s fragments in %.2fs",
        n_frag,
        time.monotonic() - t0,
    )
    return mined_by_fragment


# ==============================================================================
# Основная функция разрешения кореферентности
# ==============================================================================


async def resolve_coreferences(  # noqa: C901, PLR0912, PLR0915
    *,
    fragments: list[TextFragment],
    context: Any,  # ProcessedDocContext
    llm: BaseLanguageModel[Any] | None,
) -> DocumentEntityRegistry | None:
    """Разрешает кореференции для упоминаний сущностей в чанках.

    Процесс полностью в памяти:
    1. Сортирует чанки по порядку (parent_unit_db_id, sequence_order_in_unit)
    2. Для каждого чанка формирует контекст из 2 предыдущих разрешённых чанков
    3. Вызывает LLM для разрешения кореференций через structured output
    4. Заполняет `canonical_name` в `TextFragment.entities` (в памяти)
    5. Регистрирует новые канонические сущности в `DocumentEntityRegistry`

    Args:
        fragments: Список TextFragment для обработки
        context: ProcessedDocContext с информацией о документе
        llm: Языковая модель для разрешения кореференций

    Returns:
        DocumentEntityRegistry: Реестр канонических сущностей документа

    Raises:
        EnrichmentError: При критических ошибках
    """
    if not fragments:
        return None
    if llm is None:
        return None
    if getattr(context, "processed_doc_id", None) is None:
        return None

    logger.info(
        "Начало разрешения кореференций для %s чанков документа %s...",
        len(fragments),
        context.processed_doc_id,
    )

    sorted_fragments = _sorted_document_fragments(fragments)

    # Создаем structured LLM с поддержкой Pydantic-модели
    try:
        # Пытаемся использовать with_structured_output для гарантированного валидного JSON
        if hasattr(llm, "with_structured_output"):
            structured_llm = llm.with_structured_output(CoreferenceResolutionResponse)
            use_structured_output = True
        else:
            # Fallback для LLM без поддержки structured output
            structured_llm = llm
            use_structured_output = False
            logger.warning(
                "LLM не поддерживает with_structured_output, используется обычный вызов.",
            )
    except Exception as e:  # noqa: BLE001 — провайдеры LLM бросают разные типы при отсутствии structured output
        logger.warning("Не удалось создать structured LLM, используется обычный вызов: %s", e)
        structured_llm = llm
        use_structured_output = False

    # Контекст для накопления информации о разрешённых чанках
    coref_context = CoreferenceContext()
    # Реестр канонических сущностей документа (в памяти)
    entity_registry = DocumentEntityRegistry()

    successful_count = 0
    failed_count = 0

    # Последовательная обработка чанков (не батчами, так как нужен накопленный контекст)
    for fragment_idx, fragment in enumerate(sorted_fragments):
        if not fragment.entities:
            logger.debug(
                "Чанк (индекс %s) не содержит упоминаний сущностей, пропускаем.",
                fragment_idx,
            )
            # Добавляем чанк в контекст, даже если в нём нет сущностей
            coref_context.add_resolved_chunk(fragment.text, [])
            continue

        try:
            # Формируем промпт
            entity_mentions_text = "\n".join(
                [
                    f"- {entity.get('entity_text', '')} ({entity.get('entity_type', '')})"
                    for entity in fragment.entities
                ],
            )

            context_text = coref_context.get_context_text()
            known_entities_text = coref_context.get_known_entities_list()

            prompt = COREFERENCE_PROMPT_TEMPLATE.format(
                context_chunks=context_text or "(нет предыдущих чанков)",
                known_entities=known_entities_text or "(нет известных сущностей)",
                current_chunk=fragment.text,
                entity_mentions=entity_mentions_text,
            )

            # Вызов LLM с structured output
            if use_structured_output:
                try:
                    inc_llm_request(
                        stage="processing.coref_chunk",
                        kind="structured",
                        status="attempt",
                        llm=llm,
                    )
                    try:
                        raw_response = await structured_llm.ainvoke([HumanMessage(content=prompt)])
                        inc_llm_request(
                            stage="processing.coref_chunk",
                            kind="structured",
                            status="ok",
                            llm=llm,
                        )
                    except Exception:
                        inc_llm_request(
                            stage="processing.coref_chunk",
                            kind="structured",
                            status="error",
                            llm=llm,
                        )
                        raise
                    response = cast("CoreferenceResolutionResponse", raw_response)
                except (ValueError, TypeError, RuntimeError, OSError) as e:
                    logger.warning(
                        "Ошибка structured output для чанка %s, пробуем обычный вызов: %s",
                        fragment_idx,
                        e,
                    )
                    # Fallback на обычный вызов
                    result_text = await invoke_llm(llm, prompt, stage="processing.coref_chunk_fallback")
                    # Парсинг JSON вручную (не идеально, но работает как fallback)
                    try:
                        response_dict = json.loads(result_text)
                        response = CoreferenceResolutionResponse(**response_dict)
                    except (ValueError, KeyError, TypeError):
                        logger.exception(
                            "Не удалось распарсить ответ LLM для чанка %s",
                            fragment_idx,
                        )
                        failed_count += 1
                        continue
            else:
                # Fallback для LLM без structured output
                result_text = await invoke_llm(llm, prompt, stage="processing.coref_chunk_no_structured")
                try:
                    response_dict = json.loads(result_text)
                    response = CoreferenceResolutionResponse(**response_dict)
                except (ValueError, KeyError, TypeError):
                    logger.exception(
                        "Не удалось распарсить ответ LLM для чанка %s",
                        fragment_idx,
                    )
                    failed_count += 1
                    continue

            # Обработка ответа: регистрация новых сущностей в реестре (в памяти)
            canonical_entities_in_chunk: list[str] = []

            for new_entity_data in response.new_entities:
                # Регистрируем новую сущность в реестре (если еще не зарегистрирована)
                entity_registry.register_entity(
                    canonical_name=new_entity_data.canonical_name,
                    entity_type=new_entity_data.entity_type,
                    first_mention_text=new_entity_data.first_mention_text,
                    aliases=new_entity_data.aliases,
                    first_mention_chunk_idx=fragment_idx,
                )
                canonical_entities_in_chunk.append(new_entity_data.canonical_name)
                logger.debug(
                    "Зарегистрирована новая сущность '%s' в реестре документа",
                    new_entity_data.canonical_name,
                )

            # Обработка ответа: связывание упоминаний с каноническими сущностями (в памяти)
            # Создаем словарь для быстрого поиска упоминаний в fragment.entities
            mention_map: dict[tuple[str, str], dict[str, Any]] = {}
            for entity_dict in fragment.entities:
                key = (entity_dict.get("entity_text", ""), entity_dict.get("entity_type", ""))
                mention_map[key] = entity_dict

            # Обновляем canonical_name для каждого разрешения в памяти
            for resolution in response.resolutions:
                key = (resolution.mention_text, resolution.mention_type)
                resolved_entity_dict = mention_map.get(key)

                if resolved_entity_dict and resolution.canonical_name:
                    coerced = _coerce_document_canonical_name(
                        resolution.canonical_name,
                        resolution.mention_text,
                    )
                    resolved_entity_dict["canonical_name"] = coerced
                    if coerced not in canonical_entities_in_chunk:
                        existing_metadata = entity_registry.get_entity_metadata(coerced)
                        if existing_metadata:
                            canonical_entities_in_chunk.append(coerced)
                    logger.debug(
                        "Связано упоминание '%s' с канонической сущностью '%s' (в памяти)",
                        resolution.mention_text,
                        coerced,
                    )
                    # Если canonical_name is None, упоминание остаётся несвязанным

            # Добавляем разрешённый чанк в контекст
            coref_context.add_resolved_chunk(fragment.text, canonical_entities_in_chunk)

            successful_count += 1

            if (fragment_idx + 1) % 10 == 0:
                logger.info(
                    "Обработано %s/%s чанков для разрешения кореференций...",
                    fragment_idx + 1,
                    len(sorted_fragments),
                )

        except Exception:
            failed_count += 1
            logger.exception(
                "Ошибка разрешения кореференций для чанка (индекс %s)",
                fragment_idx,
            )

    logger.info(
        "Разрешение кореференций завершено: успешно %s, ошибок %s из %s чанков.",
        successful_count,
        failed_count,
        len(sorted_fragments),
    )

    if failed_count > 0 and successful_count == 0:
        # Если все чанки не удалось обработать, это критическая ошибка
        msg = f"Не удалось разрешить кореференции ни для одного из {len(sorted_fragments)} чанков."
        raise EnrichmentError(msg)

    if len(entity_registry.list_all_canonical_names()) > 1:
        before = len(entity_registry.list_all_canonical_names())
        entity_registry = merge_overlapping_global_catalog_entries(entity_registry)
        after = len(entity_registry.list_all_canonical_names())
        if after < before:
            logger.info(
                "Coref: overlap-merge реестра (before=%s, after=%s)",
                before,
                after,
            )

    from kirana.processing.entity_catalog_llm_merge import apply_optional_llm_entity_catalog_merge

    entity_registry, _audit = await apply_optional_llm_entity_catalog_merge(
        registry=entity_registry,
        fragments=fragments,
        llm=llm,
    )

    # Возвращаем реестр канонических сущностей для использования в storage_step
    return entity_registry


async def refine_coreferences_phase2(  # noqa: C901, PLR0912, PLR0915
    *,
    fragments: list[TextFragment],
    context: Any,
    llm: BaseLanguageModel[Any] | None,
    draft_registry: DocumentEntityRegistry,
) -> DocumentEntityRegistry | None:
    """Второй проход coref: глобальный каталог сущностей из phase 1 в каждом промпте.

    Уточняет canonical_name на чанках с локальным окном предыдущих чанков.
    Реестр после прохода обрезается до сущностей, на которые ссылаются упоминания.
    """
    if not fragments or llm is None:
        return draft_registry
    if getattr(context, "processed_doc_id", None) is None:
        return draft_registry
    if not draft_registry.list_all_canonical_names():
        return draft_registry

    logger.info(
        "Phase 2 coref: уточнение кореференций (%s чанков, %s сущностей в каталоге)...",
        len(fragments),
        len(draft_registry.list_all_canonical_names()),
    )

    sorted_fragments = _sorted_document_fragments(fragments)
    global_catalog = _format_global_entity_catalog(draft_registry)

    try:
        if hasattr(llm, "with_structured_output"):
            structured_llm = llm.with_structured_output(CoreferenceResolutionResponse)
            use_structured_output = True
        else:
            structured_llm = llm
            use_structured_output = False
            logger.warning("LLM без with_structured_output — phase 2 в fallback-режиме.")
    except Exception as e:  # noqa: BLE001
        logger.warning("Phase 2: structured output недоступен, fallback: %s", e)
        structured_llm = llm
        use_structured_output = False

    coref_context = CoreferenceContext()
    entity_registry = draft_registry.clone()

    successful_count = 0
    failed_count = 0

    for fragment_idx, fragment in enumerate(sorted_fragments):
        if not fragment.entities:
            coref_context.add_resolved_chunk(fragment.text, [])
            continue

        try:
            mention_lines: list[str] = []
            for entity in fragment.entities:
                text = entity.get("entity_text", "")
                typ = entity.get("entity_type", "")
                draft_cn = entity.get("canonical_name")
                draft_part = (
                    f"; черновой canonical: {draft_cn}"
                    if draft_cn
                    else "; черновой canonical: null"
                )
                mention_lines.append(f"- {text} ({typ}){draft_part}")

            prompt = COREFERENCE_PHASE2_PROMPT_TEMPLATE.format(
                global_entity_catalog=global_catalog,
                context_chunks=coref_context.get_context_text() or "(нет предыдущих чанков)",
                current_chunk=fragment.text,
                entity_mentions="\n".join(mention_lines),
            )

            if use_structured_output:
                try:
                    raw_response = await structured_llm.ainvoke([HumanMessage(content=prompt)])
                    response = cast("CoreferenceResolutionResponse", raw_response)
                except (ValueError, TypeError, RuntimeError, OSError) as e:
                    logger.warning(
                        "Phase 2: ошибка structured output для чанка %s: %s",
                        fragment_idx,
                        e,
                    )
                    result_text = await invoke_llm(llm, prompt, stage="processing.coref_phase2_fallback")
                    try:
                        response_dict = json.loads(result_text)
                        response = CoreferenceResolutionResponse(**response_dict)
                    except (ValueError, KeyError, TypeError):
                        logger.exception("Phase 2: не удалось распарсить ответ для чанка %s", fragment_idx)
                        failed_count += 1
                        continue
            else:
                result_text = await invoke_llm(llm, prompt, stage="processing.coref_phase2_no_structured")
                try:
                    response_dict = json.loads(result_text)
                    response = CoreferenceResolutionResponse(**response_dict)
                except (ValueError, KeyError, TypeError):
                    logger.exception("Phase 2: не удалось распарсить ответ для чанка %s", fragment_idx)
                    failed_count += 1
                    continue

            canonical_entities_in_chunk: list[str] = []

            for new_entity_data in response.new_entities:
                entity_registry.register_entity(
                    canonical_name=new_entity_data.canonical_name,
                    entity_type=new_entity_data.entity_type,
                    first_mention_text=new_entity_data.first_mention_text,
                    aliases=new_entity_data.aliases,
                    first_mention_chunk_idx=fragment_idx,
                )
                canonical_entities_in_chunk.append(new_entity_data.canonical_name)

            mention_map: dict[tuple[str, str], dict[str, Any]] = {}
            for entity_dict in fragment.entities:
                key = (entity_dict.get("entity_text", ""), entity_dict.get("entity_type", ""))
                mention_map[key] = entity_dict

            for resolution in response.resolutions:
                key = (resolution.mention_text, resolution.mention_type)
                resolved_entity_dict = mention_map.get(key)
                if resolved_entity_dict is None:
                    continue
                if resolution.canonical_name:
                    coerced = _coerce_document_canonical_name(
                        resolution.canonical_name,
                        resolution.mention_text,
                    )
                    resolved_entity_dict["canonical_name"] = coerced
                    if coerced not in canonical_entities_in_chunk:
                        existing_metadata = entity_registry.get_entity_metadata(coerced)
                        if existing_metadata:
                            canonical_entities_in_chunk.append(coerced)
                else:
                    resolved_entity_dict["canonical_name"] = None

            coref_context.add_resolved_chunk(fragment.text, canonical_entities_in_chunk)
            successful_count += 1

        except Exception:
            failed_count += 1
            logger.exception("Phase 2 coref: ошибка для чанка (индекс %s)", fragment_idx)

    logger.info(
        "Phase 2 coref завершён: успешно %s, ошибок %s из %s чанков.",
        successful_count,
        failed_count,
        len(sorted_fragments),
    )

    if failed_count > 0 and successful_count == 0:
        msg = "Phase 2: не удалось уточнить кореференции ни для одного чанка."
        raise EnrichmentError(msg)

    from kirana.processing.entity_catalog_llm_merge import apply_optional_llm_entity_catalog_merge

    entity_registry, _audit = await apply_optional_llm_entity_catalog_merge(
        registry=entity_registry,
        fragments=fragments,
        llm=llm,
    )

    return _prune_registry_to_fragment_mentions(entity_registry, sorted_fragments)
