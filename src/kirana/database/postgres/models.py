# src/kirana/database/postgres/models.py

import uuid
from datetime import datetime
from typing import Any, ClassVar, Optional

# Импортируем базовые классы и типы SQLAlchemy
from sqlalchemy import (
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    func,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


# --- Базовый класс для всех моделей ---
class Base(DeclarativeBase):
    """Базовый класс для всех моделей SQLAlchemy в приложении Kirana.

    Использует JSONB в качестве типа для JSON.
    """

    type_annotation_map: ClassVar[dict[Any, Any]] = {
        # По умолчанию SQLAlchemy может использовать 'json',
        # но мы явно указываем 'jsonb' для PostgreSQL
        dict[str, Any]: JSONB,
        list[dict[str, Any]]: JSONB,
    }


# --- Модели Таблиц ---


class SourceDocument(Base):
    """Модель таблицы source_documents."""

    __tablename__ = "source_documents"

    source_id: Mapped[uuid.UUID] = mapped_column(
        Uuid,
        primary_key=True,
        default=uuid.uuid4,
    )
    filepath: Mapped[str] = mapped_column(Text, nullable=False)
    original_filename: Mapped[str | None] = mapped_column(Text)
    original_format: Mapped[str | None] = mapped_column(String(10))
    processing_status: Mapped[str | None] = mapped_column(String(50), default="pending")
    added_timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
    )
    error_message: Mapped[str | None] = mapped_column(Text)
    indexing_status: Mapped[str | None] = mapped_column(String(50), nullable=True)
    indexing_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    indexing_updated_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    pipeline_stage: Mapped[str | None] = mapped_column(String(64), nullable=True)

    # Связь "один-к-одному" с ProcessedDocument
    processed_document: Mapped["ProcessedDocument"] = relationship(
        back_populates="source_document",
        cascade="all, delete-orphan",
    )


class ProcessedDocument(Base):
    """Модель таблицы processed_documents."""

    __tablename__ = "processed_documents"

    processed_doc_id: Mapped[uuid.UUID] = mapped_column(
        Uuid,
        primary_key=True,
        default=uuid.uuid4,
    )
    # source_id должна быть NOT NULL и UNIQUE по логике (в DB добавили FK и UNIQUE)
    source_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("source_documents.source_id", ondelete="CASCADE"),
        unique=True,
        nullable=False,
    )
    processed_filepath: Mapped[str | None] = mapped_column(Text)
    processed_format: Mapped[str | None] = mapped_column(String(10))
    detected_language: Mapped[str | None] = mapped_column(String(10))
    raw_metadata: Mapped[dict[str, Any] | None] = mapped_column(JSONB)  # JSONB
    title: Mapped[str | None] = mapped_column(Text)
    authors: Mapped[list[str] | None] = mapped_column(
        ARRAY(Text),
    )  # Массив строк PostgreSQL
    series_title: Mapped[str | None] = mapped_column(Text)
    series_number: Mapped[int | None] = mapped_column(Integer)

    # Связи
    source_document: Mapped["SourceDocument"] = relationship(
        back_populates="processed_document",
    )
    structural_units: Mapped[list["StructuralUnit"]] = relationship(
        back_populates="processed_document",
        cascade="all, delete-orphan",
    )
    chunks: Mapped[list["Chunk"]] = relationship(
        back_populates="processed_document",
        cascade="all, delete-orphan",
    )
    entities: Mapped[list["Entity"]] = relationship(
        back_populates="processed_document",
        cascade="all, delete-orphan",
    )


class StructuralUnit(Base):
    """Модель таблицы structural_units."""

    __tablename__ = "structural_units"

    unit_id: Mapped[uuid.UUID] = mapped_column(
        Uuid,
        primary_key=True,
        default=uuid.uuid4,
    )
    processed_doc_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("processed_documents.processed_doc_id", ondelete="CASCADE"),
        nullable=False,
    )
    parent_unit_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("structural_units.unit_id", ondelete="CASCADE"),  # Самоссылка
    )
    unit_type: Mapped[str] = mapped_column(String(50), nullable=False)
    sequence_order: Mapped[int] = mapped_column(Integer, nullable=False)
    title: Mapped[str | None] = mapped_column(Text)
    parsing_method: Mapped[str | None] = mapped_column(String(50))

    # Связи
    processed_document: Mapped["ProcessedDocument"] = relationship(
        back_populates="structural_units",
    )
    parent_unit: Mapped[Optional["StructuralUnit"]] = relationship(
        back_populates="child_units",
        remote_side=[unit_id],  # Для иерархии
    )
    child_units: Mapped[list["StructuralUnit"]] = relationship(
        back_populates="parent_unit",
        cascade="all, delete-orphan",
    )
    chunks: Mapped[list["Chunk"]] = relationship(
        back_populates="structural_unit",
        cascade="all, delete-orphan",
    )


class Chunk(Base):
    """Модель таблицы chunks."""

    __tablename__ = "chunks"

    chunk_id: Mapped[uuid.UUID] = mapped_column(
        Uuid,
        primary_key=True,
        default=uuid.uuid4,
    )
    unit_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("structural_units.unit_id", ondelete="CASCADE"),
        nullable=False,
    )
    # Денормализованное поле (FK тоже был добавлен в скрипте)
    processed_doc_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("processed_documents.processed_doc_id", ondelete="CASCADE"),
        nullable=False,
    )
    sequence_order_in_unit: Mapped[int] = mapped_column(Integer, nullable=False)
    chunking_method: Mapped[str | None] = mapped_column(String(50))
    token_count: Mapped[int | None] = mapped_column(Integer)

    # Связи
    structural_unit: Mapped["StructuralUnit"] = relationship(back_populates="chunks")
    processed_document: Mapped["ProcessedDocument"] = relationship(
        back_populates="chunks",
    )
    mentions: Mapped[list["NamedEntityMention"]] = relationship(
        back_populates="chunk",
        cascade="all, delete-orphan",
    )
    outgoing_links: Mapped[list["InternalLink"]] = relationship(
        foreign_keys="InternalLink.source_chunk_id",
        back_populates="source_chunk",
        cascade="all, delete-orphan",
    )
    incoming_links: Mapped[list["InternalLink"]] = relationship(
        foreign_keys="InternalLink.target_chunk_id",
        back_populates="target_chunk",
        cascade="all, delete-orphan",
    )


class NamedEntityMention(Base):
    """Модель таблицы named_entity_mentions."""

    __tablename__ = "named_entity_mentions"

    mention_id: Mapped[uuid.UUID] = mapped_column(
        Uuid,
        primary_key=True,
        default=uuid.uuid4,
    )
    chunk_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("chunks.chunk_id", ondelete="CASCADE"),
        nullable=False,
    )
    entity_text: Mapped[str] = mapped_column(Text, nullable=False)
    entity_type: Mapped[str] = mapped_column(String(50), nullable=False)
    start_offset_in_chunk: Mapped[int | None] = mapped_column(Integer)
    end_offset_in_chunk: Mapped[int | None] = mapped_column(Integer)
    ner_model_used: Mapped[str | None] = mapped_column(String(100))
    confidence_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    entity_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("entities.entity_id", ondelete="SET NULL"),
        nullable=True,
    )

    # Связи
    chunk: Mapped["Chunk"] = relationship(back_populates="mentions")
    entity: Mapped["Entity | None"] = relationship(back_populates="mentions")


class InternalLink(Base):
    """Модель таблицы internal_links."""

    __tablename__ = "internal_links"

    link_id: Mapped[uuid.UUID] = mapped_column(
        Uuid,
        primary_key=True,
        default=uuid.uuid4,
    )
    source_chunk_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("chunks.chunk_id", ondelete="CASCADE"),
        nullable=False,
    )
    target_chunk_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("chunks.chunk_id", ondelete="CASCADE"),
        nullable=False,
    )
    link_context: Mapped[str | None] = mapped_column(Text)
    link_type: Mapped[str | None] = mapped_column(String(50))

    # Добавляем Check constraint, чтобы source и target не совпадали (аналог валидатора в Pydantic)
    __table_args__ = (
        CheckConstraint(
            "source_chunk_id <> target_chunk_id",
            name="check_internal_link_source_target_different",
        ),
        # Индексы source/target (см. также SQL-скрипт):
        Index("idx_internal_links_source_chunk_id", "source_chunk_id"),
        Index("idx_internal_links_target_chunk_id", "target_chunk_id"),
    )

    # Связи
    source_chunk: Mapped["Chunk"] = relationship(
        foreign_keys=[source_chunk_id],
        back_populates="outgoing_links",
    )
    target_chunk: Mapped["Chunk"] = relationship(
        foreign_keys=[target_chunk_id],
        back_populates="incoming_links",
    )


class Entity(Base):
    """Модель таблицы entities для канонических сущностей."""

    __tablename__ = "entities"

    entity_id: Mapped[uuid.UUID] = mapped_column(
        Uuid,
        primary_key=True,
        default=uuid.uuid4,
    )
    processed_doc_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("processed_documents.processed_doc_id", ondelete="CASCADE"),
        nullable=False,
    )
    canonical_name: Mapped[str] = mapped_column(Text, nullable=False)
    entity_type: Mapped[str] = mapped_column(String(50), nullable=False)
    first_mention_chunk_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("chunks.chunk_id", ondelete="SET NULL"),
        nullable=True,
    )
    first_mention_text: Mapped[str] = mapped_column(Text, nullable=False)
    aliases: Mapped[list[str] | None] = mapped_column(JSONB, nullable=True)
    titles: Mapped[list[str] | None] = mapped_column(JSONB, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
    )

    # Связи
    processed_document: Mapped["ProcessedDocument"] = relationship(
        back_populates="entities",
    )
    first_mention_chunk: Mapped["Chunk | None"] = relationship(
        foreign_keys=[first_mention_chunk_id],
    )
    mentions: Mapped[list["NamedEntityMention"]] = relationship(
        back_populates="entity",
    )
    subject_relations: Mapped[list["EntityRelation"]] = relationship(
        foreign_keys="EntityRelation.subject_entity_id",
        back_populates="subject_entity",
    )
    object_relations: Mapped[list["EntityRelation"]] = relationship(
        foreign_keys="EntityRelation.object_entity_id",
        back_populates="object_entity",
    )


class EntityRelation(Base):
    """G4: семантические связи между каноническими сущностями (LightRAG, wiki, manual)."""

    __tablename__ = "entity_relations"

    relation_id: Mapped[uuid.UUID] = mapped_column(
        Uuid,
        primary_key=True,
        default=uuid.uuid4,
    )
    processed_doc_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("processed_documents.processed_doc_id", ondelete="CASCADE"),
        nullable=False,
    )
    subject_entity_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("entities.entity_id", ondelete="CASCADE"),
        nullable=False,
    )
    object_entity_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("entities.entity_id", ondelete="CASCADE"),
        nullable=False,
    )
    predicate_text: Mapped[str] = mapped_column(Text, nullable=False)
    predicate_kind: Mapped[str | None] = mapped_column(String(32), nullable=True)
    keywords: Mapped[list[str] | None] = mapped_column(JSONB, nullable=True)
    evidence_chunk_ids: Mapped[list[uuid.UUID] | None] = mapped_column(
        ARRAY(Uuid),
        nullable=True,
    )
    weight: Mapped[float | None] = mapped_column(Float, nullable=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    source: Mapped[str] = mapped_column(String(32), nullable=False)
    source_ref: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    knowledge_run_id: Mapped[uuid.UUID | None] = mapped_column(Uuid, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
    )

    subject_entity: Mapped["Entity"] = relationship(
        foreign_keys=[subject_entity_id],
        back_populates="subject_relations",
    )
    object_entity: Mapped["Entity"] = relationship(
        foreign_keys=[object_entity_id],
        back_populates="object_relations",
    )

    __table_args__ = (
        Index("ix_entity_relations_doc_subject", "processed_doc_id", "subject_entity_id"),
        Index("ix_entity_relations_doc_object", "processed_doc_id", "object_entity_id"),
        CheckConstraint(
            "subject_entity_id <> object_entity_id",
            name="ck_entity_relations_distinct_endpoints",
        ),
    )


class NerEntityCategory(Base):
    """Модель таблицы ner_entity_categories для настройки категорий NER."""

    __tablename__ = "ner_entity_categories"

    category_id: Mapped[uuid.UUID] = mapped_column(
        Uuid,
        primary_key=True,
        default=uuid.uuid4,
    )
    category_name: Mapped[str] = mapped_column(String(100), nullable=False, unique=True)
    description: Mapped[str | None] = mapped_column(Text)
    is_active: Mapped[bool] = mapped_column(default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
    )

    __table_args__ = (
        Index("idx_ner_entity_categories_name", "category_name"),
        Index("idx_ner_entity_categories_active", "is_active"),
    )


class FandomWikiChunkExtraction(Base):
    """Сырой structured output Phase A по чанку."""

    __tablename__ = "fandom_wiki_chunk_extractions"

    processed_doc_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("processed_documents.processed_doc_id", ondelete="CASCADE"),
        primary_key=True,
    )
    chunk_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("chunks.chunk_id", ondelete="CASCADE"),
        primary_key=True,
    )
    schema_version: Mapped[str] = mapped_column(String(32), nullable=False)
    model_id: Mapped[str] = mapped_column(String(256), nullable=False)
    payload: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    error: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
    )

    __table_args__ = (
        Index(
            "ix_fandom_wiki_chunk_extractions_status",
            "processed_doc_id",
            "status",
        ),
    )


class FandomWikiEntityMerged(Base):
    """Phase B: слитые SourcedClaim по сущности в документе."""

    __tablename__ = "fandom_wiki_entity_merged"

    processed_doc_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("processed_documents.processed_doc_id", ondelete="CASCADE"),
        primary_key=True,
    )
    entity_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("entities.entity_id", ondelete="CASCADE"),
        primary_key=True,
    )
    schema_version: Mapped[str] = mapped_column(String(32), nullable=False)
    model_id: Mapped[str] = mapped_column(String(256), nullable=False)
    payload: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
    )


class FandomWikiEntityDraft(Base):
    """Phase C: FandomCharacterArticleDraft по сущности."""

    __tablename__ = "fandom_wiki_entity_drafts"

    processed_doc_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("processed_documents.processed_doc_id", ondelete="CASCADE"),
        primary_key=True,
    )
    entity_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("entities.entity_id", ondelete="CASCADE"),
        primary_key=True,
    )
    schema_version: Mapped[str] = mapped_column(String(32), nullable=False)
    model_id: Mapped[str] = mapped_column(String(256), nullable=False)
    payload: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
    )


class DocumentOntologyEntitySchema(Base):
    """O0: локальная Schema_e для сущности в документе."""

    __tablename__ = "document_ontology_entity_schemas"

    processed_doc_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("processed_documents.processed_doc_id", ondelete="CASCADE"),
        primary_key=True,
    )
    entity_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("entities.entity_id", ondelete="CASCADE"),
        primary_key=True,
    )
    schema_version: Mapped[str] = mapped_column(String(32), nullable=False)
    model_id: Mapped[str] = mapped_column(String(256), nullable=False)
    payload: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="ok")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
    )


class DocumentOntologyRecord(Base):
    """Скомпилированная онтология документа O_d (O0+слияние+O1)."""

    __tablename__ = "document_ontologies"

    processed_doc_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("processed_documents.processed_doc_id", ondelete="CASCADE"),
        primary_key=True,
    )
    schema_version: Mapped[str] = mapped_column(String(32), nullable=False)
    model_id_o0: Mapped[str] = mapped_column(String(256), nullable=False)
    model_id_o1: Mapped[str | None] = mapped_column(String(256), nullable=True)
    payload: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
    )


class DocumentGlossaryRun(Base):
    """Один прогон построения глоссария для обработанного документа."""

    __tablename__ = "document_glossary_runs"

    glossary_run_id: Mapped[uuid.UUID] = mapped_column(
        Uuid,
        primary_key=True,
        default=uuid.uuid4,
    )
    processed_doc_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("processed_documents.processed_doc_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    source_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("source_documents.source_id", ondelete="SET NULL"),
        nullable=True,
    )
    params: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    cold_schema: Mapped[str | None] = mapped_column(String(64), nullable=True)
    llm_schema: Mapped[str | None] = mapped_column(String(64), nullable=True)
    model_id: Mapped[str | None] = mapped_column(String(256), nullable=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
    )


class DocumentGlossaryEntry(Base):
    """Термин глоссария в рамках одного glossary_run."""

    __tablename__ = "document_glossary_entries"

    entry_id: Mapped[uuid.UUID] = mapped_column(
        Uuid,
        primary_key=True,
        default=uuid.uuid4,
    )
    glossary_run_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("document_glossary_runs.glossary_run_id", ondelete="CASCADE"),
        nullable=False,
    )
    processed_doc_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("processed_documents.processed_doc_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    norm_key: Mapped[str] = mapped_column(Text, nullable=False)
    classification: Mapped[str] = mapped_column(String(32), nullable=False)
    headword_display: Mapped[str] = mapped_column(Text, nullable=False)
    definition: Mapped[str] = mapped_column(Text, nullable=False)
    morphology: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    examples: Mapped[list[Any]] = mapped_column(JSONB, nullable=False)
    surface_forms: Mapped[list[dict[str, Any]] | None] = mapped_column(JSONB, nullable=True)
    provenance: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
    )

    __table_args__ = (UniqueConstraint("glossary_run_id", "norm_key", name="uq_glossary_entry_run_norm"),)


class DocumentGlobalEntityCatalog(Base):
    """Снимок слоёв глобального каталога сущностей (coref global_catalog_first) для аудита."""

    __tablename__ = "document_global_entity_catalogs"

    processed_doc_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("processed_documents.processed_doc_id", ondelete="CASCADE"),
        primary_key=True,
    )
    schema_version: Mapped[str] = mapped_column(String(32), nullable=False)
    model_id: Mapped[str | None] = mapped_column(String(256), nullable=True)
    raw_ner_stats: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, nullable=False)
    llm_catalog_response: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    pre_merge_entities: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, nullable=False)
    merged_entities: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
    )
