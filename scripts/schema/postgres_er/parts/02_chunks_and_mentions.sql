-- chunks, fandom_wiki_chunk_extractions, internal_links, named_entity_mentions, processed_documents, structural_units

CREATE TABLE public.chunks (
    chunk_id uuid NOT NULL,
    unit_id uuid NOT NULL,
    processed_doc_id uuid NOT NULL,
    sequence_order_in_unit integer NOT NULL,
    chunking_method character varying(50),
    token_count integer
);

CREATE TABLE public.fandom_wiki_chunk_extractions (
    processed_doc_id uuid NOT NULL,
    chunk_id uuid NOT NULL,
    schema_version character varying(32) NOT NULL,
    model_id character varying(256) NOT NULL,
    payload jsonb NOT NULL,
    status character varying(32) NOT NULL,
    error text,
    created_at timestamp with time zone DEFAULT now(),
    updated_at timestamp with time zone DEFAULT now()
);

CREATE TABLE public.internal_links (
    link_id uuid NOT NULL,
    source_chunk_id uuid NOT NULL,
    target_chunk_id uuid NOT NULL,
    link_context text,
    link_type character varying(50),
    CONSTRAINT check_internal_link_source_target_different CHECK ((source_chunk_id <> target_chunk_id))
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

CREATE TABLE public.structural_units (
    unit_id uuid NOT NULL,
    processed_doc_id uuid NOT NULL,
    parent_unit_id uuid,
    unit_type character varying(50) NOT NULL,
    sequence_order integer NOT NULL,
    title text,
    parsing_method character varying(50)
);


-- FK внутри фрагмента

ALTER TABLE ONLY public.chunks
ALTER TABLE ONLY public.fandom_wiki_chunk_extractions
ALTER TABLE ONLY public.internal_links
ALTER TABLE ONLY public.named_entity_mentions
ALTER TABLE ONLY public.processed_documents
ALTER TABLE ONLY public.processed_documents
ALTER TABLE ONLY public.structural_units
ALTER TABLE ONLY public.chunks
ALTER TABLE ONLY public.chunks
ALTER TABLE ONLY public.fandom_wiki_chunk_extractions
ALTER TABLE ONLY public.fandom_wiki_chunk_extractions
ALTER TABLE ONLY public.named_entity_mentions
ALTER TABLE ONLY public.internal_links
ALTER TABLE ONLY public.internal_links
ALTER TABLE ONLY public.named_entity_mentions
ALTER TABLE ONLY public.processed_documents
ALTER TABLE ONLY public.structural_units
ALTER TABLE ONLY public.structural_units
