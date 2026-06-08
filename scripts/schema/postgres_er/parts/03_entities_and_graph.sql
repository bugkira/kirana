-- chunks, document_ontology_entity_schemas, entities, entity_relations, fandom_wiki_entity_drafts, fandom_wiki_entity_merged, named_entity_mentions, processed_documents

CREATE TABLE public.chunks (
    chunk_id uuid NOT NULL,
    unit_id uuid NOT NULL,
    processed_doc_id uuid NOT NULL,
    sequence_order_in_unit integer NOT NULL,
    chunking_method character varying(50),
    token_count integer
);

CREATE TABLE public.document_ontology_entity_schemas (
    processed_doc_id uuid NOT NULL,
    entity_id uuid NOT NULL,
    schema_version character varying(32) NOT NULL,
    model_id character varying(256) NOT NULL,
    payload jsonb NOT NULL,
    status character varying(32) DEFAULT 'ok'::character varying NOT NULL,
    created_at timestamp with time zone DEFAULT now(),
    updated_at timestamp with time zone DEFAULT now()
);

CREATE TABLE public.entities (
    entity_id uuid NOT NULL,
    processed_doc_id uuid NOT NULL,
    canonical_name text NOT NULL,
    entity_type character varying(50) NOT NULL,
    first_mention_chunk_id uuid,
    first_mention_text text NOT NULL,
    aliases jsonb,
    created_at timestamp with time zone DEFAULT now(),
    titles jsonb
);

CREATE TABLE public.entity_relations (
    relation_id uuid NOT NULL,
    processed_doc_id uuid NOT NULL,
    subject_entity_id uuid NOT NULL,
    object_entity_id uuid NOT NULL,
    predicate_text text NOT NULL,
    predicate_kind character varying(32),
    keywords jsonb,
    evidence_chunk_ids uuid[],
    weight double precision,
    confidence double precision,
    source character varying(32) NOT NULL,
    source_ref jsonb,
    knowledge_run_id uuid,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT ck_entity_relations_distinct_endpoints CHECK ((subject_entity_id <> object_entity_id))
);

CREATE TABLE public.fandom_wiki_entity_drafts (
    processed_doc_id uuid NOT NULL,
    entity_id uuid NOT NULL,
    schema_version character varying(32) NOT NULL,
    model_id character varying(256) NOT NULL,
    payload jsonb NOT NULL,
    created_at timestamp with time zone DEFAULT now(),
    updated_at timestamp with time zone DEFAULT now()
);

CREATE TABLE public.fandom_wiki_entity_merged (
    processed_doc_id uuid NOT NULL,
    entity_id uuid NOT NULL,
    schema_version character varying(32) NOT NULL,
    model_id character varying(256) NOT NULL,
    payload jsonb NOT NULL,
    created_at timestamp with time zone DEFAULT now(),
    updated_at timestamp with time zone DEFAULT now()
);

CREATE TABLE public.named_entity_mentions (
    mention_id uuid NOT NULL,
    chunk_id uuid NOT NULL,
    entity_text text NOT NULL,
    entity_type character varying(50) NOT NULL,
    start_offset_in_chunk integer,
    end_offset_in_chunk integer,
    ner_model_used character varying(100),
    confidence_score double precision,
    entity_id uuid
);

CREATE TABLE public.processed_documents (
    processed_doc_id uuid NOT NULL,
    source_id uuid NOT NULL,
    processed_filepath text,
    processed_format character varying(10),
    detected_language character varying(10),
    raw_metadata jsonb,
    title text,
    authors text[],
    series_title text,
    series_number integer
);


-- FK внутри фрагмента

ALTER TABLE ONLY public.chunks
ALTER TABLE ONLY public.document_ontology_entity_schemas
ALTER TABLE ONLY public.entities
ALTER TABLE ONLY public.entity_relations
ALTER TABLE ONLY public.fandom_wiki_entity_drafts
ALTER TABLE ONLY public.fandom_wiki_entity_merged
ALTER TABLE ONLY public.named_entity_mentions
ALTER TABLE ONLY public.processed_documents
ALTER TABLE ONLY public.processed_documents
ALTER TABLE ONLY public.chunks
ALTER TABLE ONLY public.chunks
ALTER TABLE ONLY public.document_ontology_entity_schemas
ALTER TABLE ONLY public.document_ontology_entity_schemas
ALTER TABLE ONLY public.entities
ALTER TABLE ONLY public.entities
ALTER TABLE ONLY public.entity_relations
ALTER TABLE ONLY public.entity_relations
ALTER TABLE ONLY public.entity_relations
ALTER TABLE ONLY public.fandom_wiki_entity_drafts
ALTER TABLE ONLY public.fandom_wiki_entity_drafts
ALTER TABLE ONLY public.fandom_wiki_entity_merged
ALTER TABLE ONLY public.fandom_wiki_entity_merged
ALTER TABLE ONLY public.named_entity_mentions
ALTER TABLE ONLY public.named_entity_mentions
ALTER TABLE ONLY public.processed_documents
