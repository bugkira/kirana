-- chunks, document_global_entity_catalogs, document_glossary_entries, document_glossary_runs, document_ontologies, ner_entity_categories, processed_documents, source_documents, structural_units

CREATE TABLE public.chunks (
    chunk_id uuid NOT NULL,
    unit_id uuid NOT NULL,
    processed_doc_id uuid NOT NULL,
    sequence_order_in_unit integer NOT NULL,
    chunking_method character varying(50),
    token_count integer
);

CREATE TABLE public.document_global_entity_catalogs (
    processed_doc_id uuid NOT NULL,
    schema_version character varying(32) NOT NULL,
    model_id character varying(256),
    raw_ner_stats jsonb NOT NULL,
    llm_catalog_response jsonb NOT NULL,
    pre_merge_entities jsonb NOT NULL,
    merged_entities jsonb NOT NULL,
    created_at timestamp with time zone DEFAULT now(),
    updated_at timestamp with time zone DEFAULT now()
);

CREATE TABLE public.document_glossary_entries (
    entry_id uuid NOT NULL,
    glossary_run_id uuid NOT NULL,
    processed_doc_id uuid NOT NULL,
    norm_key text NOT NULL,
    classification character varying(32) NOT NULL,
    headword_display text NOT NULL,
    definition text NOT NULL,
    morphology jsonb,
    examples jsonb DEFAULT '[]'::jsonb NOT NULL,
    surface_forms jsonb,
    provenance jsonb,
    created_at timestamp with time zone DEFAULT now()
);

CREATE TABLE public.document_glossary_runs (
    glossary_run_id uuid NOT NULL,
    processed_doc_id uuid NOT NULL,
    source_id uuid,
    params jsonb NOT NULL,
    cold_schema character varying(64),
    llm_schema character varying(64),
    model_id character varying(256),
    status character varying(32) NOT NULL,
    error text,
    created_at timestamp with time zone DEFAULT now(),
    updated_at timestamp with time zone DEFAULT now()
);

CREATE TABLE public.document_ontologies (
    processed_doc_id uuid NOT NULL,
    schema_version character varying(32) NOT NULL,
    model_id_o0 character varying(256) NOT NULL,
    model_id_o1 character varying(256),
    payload jsonb NOT NULL,
    created_at timestamp with time zone DEFAULT now(),
    updated_at timestamp with time zone DEFAULT now()
);

CREATE TABLE public.ner_entity_categories (
    category_id uuid DEFAULT gen_random_uuid() NOT NULL,
    category_name character varying(100) NOT NULL,
    description text,
    is_active boolean DEFAULT true NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL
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

CREATE TABLE public.source_documents (
    source_id uuid NOT NULL,
    filepath text NOT NULL,
    original_filename text,
    original_format character varying(10),
    processing_status character varying(50) DEFAULT 'pending'::character varying,
    added_timestamp timestamp with time zone DEFAULT now() NOT NULL,
    error_message text,
    indexing_status character varying(50),
    indexing_error text,
    indexing_updated_at timestamp with time zone,
    pipeline_stage character varying(64)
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
ALTER TABLE ONLY public.document_global_entity_catalogs
ALTER TABLE ONLY public.document_glossary_entries
ALTER TABLE ONLY public.document_glossary_runs
ALTER TABLE ONLY public.document_ontologies
ALTER TABLE ONLY public.ner_entity_categories
ALTER TABLE ONLY public.processed_documents
ALTER TABLE ONLY public.processed_documents
ALTER TABLE ONLY public.source_documents
ALTER TABLE ONLY public.structural_units
ALTER TABLE ONLY public.document_glossary_entries
ALTER TABLE ONLY public.ner_entity_categories
ALTER TABLE ONLY public.chunks
ALTER TABLE ONLY public.chunks
ALTER TABLE ONLY public.document_global_entity_catalogs
ALTER TABLE ONLY public.document_glossary_entries
ALTER TABLE ONLY public.document_glossary_entries
ALTER TABLE ONLY public.document_glossary_runs
ALTER TABLE ONLY public.document_glossary_runs
ALTER TABLE ONLY public.document_ontologies
ALTER TABLE ONLY public.processed_documents
ALTER TABLE ONLY public.structural_units
ALTER TABLE ONLY public.structural_units
