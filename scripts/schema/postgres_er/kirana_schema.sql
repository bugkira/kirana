--
-- PostgreSQL database dump
--

\restrict 7QCYQz1Xh1tK1Cl5cLPEes0blMSquZZaOKaX2AOEFg2esv4hkN8bsEC2ssOInQX

-- Dumped from database version 15.17 (Debian 15.17-1.pgdg13+1)
-- Dumped by pg_dump version 15.17 (Debian 15.17-1.pgdg13+1)

SET statement_timeout = 0;
SET lock_timeout = 0;
SET idle_in_transaction_session_timeout = 0;
SET client_encoding = 'UTF8';
SET standard_conforming_strings = on;
SELECT pg_catalog.set_config('search_path', '', false);
SET check_function_bodies = false;
SET xmloption = content;
SET client_min_messages = warning;
SET row_security = off;

SET default_tablespace = '';

SET default_table_access_method = heap;

--
-- Name: alembic_version; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.alembic_version (
    version_num character varying(128) NOT NULL
);


--
-- Name: chunks; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.chunks (
    chunk_id uuid NOT NULL,
    unit_id uuid NOT NULL,
    processed_doc_id uuid NOT NULL,
    sequence_order_in_unit integer NOT NULL,
    chunking_method character varying(50),
    token_count integer
);


--
-- Name: document_global_entity_catalogs; Type: TABLE; Schema: public; Owner: -
--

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


--
-- Name: document_glossary_entries; Type: TABLE; Schema: public; Owner: -
--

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


--
-- Name: document_glossary_runs; Type: TABLE; Schema: public; Owner: -
--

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


--
-- Name: document_ontologies; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.document_ontologies (
    processed_doc_id uuid NOT NULL,
    schema_version character varying(32) NOT NULL,
    model_id_o0 character varying(256) NOT NULL,
    model_id_o1 character varying(256),
    payload jsonb NOT NULL,
    created_at timestamp with time zone DEFAULT now(),
    updated_at timestamp with time zone DEFAULT now()
);


--
-- Name: document_ontology_entity_schemas; Type: TABLE; Schema: public; Owner: -
--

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


--
-- Name: entities; Type: TABLE; Schema: public; Owner: -
--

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


--
-- Name: entity_relations; Type: TABLE; Schema: public; Owner: -
--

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


--
-- Name: fandom_wiki_chunk_extractions; Type: TABLE; Schema: public; Owner: -
--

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


--
-- Name: fandom_wiki_entity_drafts; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.fandom_wiki_entity_drafts (
    processed_doc_id uuid NOT NULL,
    entity_id uuid NOT NULL,
    schema_version character varying(32) NOT NULL,
    model_id character varying(256) NOT NULL,
    payload jsonb NOT NULL,
    created_at timestamp with time zone DEFAULT now(),
    updated_at timestamp with time zone DEFAULT now()
);


--
-- Name: fandom_wiki_entity_merged; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.fandom_wiki_entity_merged (
    processed_doc_id uuid NOT NULL,
    entity_id uuid NOT NULL,
    schema_version character varying(32) NOT NULL,
    model_id character varying(256) NOT NULL,
    payload jsonb NOT NULL,
    created_at timestamp with time zone DEFAULT now(),
    updated_at timestamp with time zone DEFAULT now()
);


--
-- Name: internal_links; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.internal_links (
    link_id uuid NOT NULL,
    source_chunk_id uuid NOT NULL,
    target_chunk_id uuid NOT NULL,
    link_context text,
    link_type character varying(50),
    CONSTRAINT check_internal_link_source_target_different CHECK ((source_chunk_id <> target_chunk_id))
);


--
-- Name: named_entity_mentions; Type: TABLE; Schema: public; Owner: -
--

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


--
-- Name: ner_entity_categories; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.ner_entity_categories (
    category_id uuid DEFAULT gen_random_uuid() NOT NULL,
    category_name character varying(100) NOT NULL,
    description text,
    is_active boolean DEFAULT true NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL
);


--
-- Name: processed_documents; Type: TABLE; Schema: public; Owner: -
--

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


--
-- Name: source_documents; Type: TABLE; Schema: public; Owner: -
--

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


--
-- Name: structural_units; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.structural_units (
    unit_id uuid NOT NULL,
    processed_doc_id uuid NOT NULL,
    parent_unit_id uuid,
    unit_type character varying(50) NOT NULL,
    sequence_order integer NOT NULL,
    title text,
    parsing_method character varying(50)
);


--
-- Name: alembic_version alembic_version_pkc; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.alembic_version
    ADD CONSTRAINT alembic_version_pkc PRIMARY KEY (version_num);


--
-- Name: chunks chunks_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.chunks
    ADD CONSTRAINT chunks_pkey PRIMARY KEY (chunk_id);


--
-- Name: document_global_entity_catalogs document_global_entity_catalogs_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.document_global_entity_catalogs
    ADD CONSTRAINT document_global_entity_catalogs_pkey PRIMARY KEY (processed_doc_id);


--
-- Name: document_glossary_entries document_glossary_entries_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.document_glossary_entries
    ADD CONSTRAINT document_glossary_entries_pkey PRIMARY KEY (entry_id);


--
-- Name: document_glossary_runs document_glossary_runs_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.document_glossary_runs
    ADD CONSTRAINT document_glossary_runs_pkey PRIMARY KEY (glossary_run_id);


--
-- Name: document_ontologies document_ontologies_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.document_ontologies
    ADD CONSTRAINT document_ontologies_pkey PRIMARY KEY (processed_doc_id);


--
-- Name: document_ontology_entity_schemas document_ontology_entity_schemas_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.document_ontology_entity_schemas
    ADD CONSTRAINT document_ontology_entity_schemas_pkey PRIMARY KEY (processed_doc_id, entity_id);


--
-- Name: entities entities_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.entities
    ADD CONSTRAINT entities_pkey PRIMARY KEY (entity_id);


--
-- Name: entity_relations entity_relations_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.entity_relations
    ADD CONSTRAINT entity_relations_pkey PRIMARY KEY (relation_id);


--
-- Name: fandom_wiki_chunk_extractions fandom_wiki_chunk_extractions_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.fandom_wiki_chunk_extractions
    ADD CONSTRAINT fandom_wiki_chunk_extractions_pkey PRIMARY KEY (processed_doc_id, chunk_id);


--
-- Name: fandom_wiki_entity_drafts fandom_wiki_entity_drafts_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.fandom_wiki_entity_drafts
    ADD CONSTRAINT fandom_wiki_entity_drafts_pkey PRIMARY KEY (processed_doc_id, entity_id);


--
-- Name: fandom_wiki_entity_merged fandom_wiki_entity_merged_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.fandom_wiki_entity_merged
    ADD CONSTRAINT fandom_wiki_entity_merged_pkey PRIMARY KEY (processed_doc_id, entity_id);


--
-- Name: internal_links internal_links_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.internal_links
    ADD CONSTRAINT internal_links_pkey PRIMARY KEY (link_id);


--
-- Name: named_entity_mentions named_entity_mentions_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.named_entity_mentions
    ADD CONSTRAINT named_entity_mentions_pkey PRIMARY KEY (mention_id);


--
-- Name: ner_entity_categories ner_entity_categories_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.ner_entity_categories
    ADD CONSTRAINT ner_entity_categories_pkey PRIMARY KEY (category_id);


--
-- Name: processed_documents processed_documents_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.processed_documents
    ADD CONSTRAINT processed_documents_pkey PRIMARY KEY (processed_doc_id);


--
-- Name: processed_documents processed_documents_source_id_key; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.processed_documents
    ADD CONSTRAINT processed_documents_source_id_key UNIQUE (source_id);


--
-- Name: source_documents source_documents_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.source_documents
    ADD CONSTRAINT source_documents_pkey PRIMARY KEY (source_id);


--
-- Name: structural_units structural_units_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.structural_units
    ADD CONSTRAINT structural_units_pkey PRIMARY KEY (unit_id);


--
-- Name: document_glossary_entries uq_glossary_entry_run_norm; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.document_glossary_entries
    ADD CONSTRAINT uq_glossary_entry_run_norm UNIQUE (glossary_run_id, norm_key);


--
-- Name: ner_entity_categories uq_ner_entity_categories_category_name; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.ner_entity_categories
    ADD CONSTRAINT uq_ner_entity_categories_category_name UNIQUE (category_name);


--
-- Name: idx_ner_entity_categories_active; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_ner_entity_categories_active ON public.ner_entity_categories USING btree (is_active);


--
-- Name: idx_ner_entity_categories_name; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_ner_entity_categories_name ON public.ner_entity_categories USING btree (category_name);


--
-- Name: ix_chunks_processed_doc_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_chunks_processed_doc_id ON public.chunks USING btree (processed_doc_id);


--
-- Name: ix_chunks_unit_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_chunks_unit_id ON public.chunks USING btree (unit_id);


--
-- Name: ix_document_glossary_entries_processed_doc_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_document_glossary_entries_processed_doc_id ON public.document_glossary_entries USING btree (processed_doc_id);


--
-- Name: ix_document_glossary_runs_processed_doc_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_document_glossary_runs_processed_doc_id ON public.document_glossary_runs USING btree (processed_doc_id);


--
-- Name: ix_entities_canonical_name; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_entities_canonical_name ON public.entities USING btree (canonical_name);


--
-- Name: ix_entities_entity_type; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_entities_entity_type ON public.entities USING btree (entity_type);


--
-- Name: ix_entities_processed_doc_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_entities_processed_doc_id ON public.entities USING btree (processed_doc_id);


--
-- Name: ix_entities_titles; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_entities_titles ON public.entities USING btree (titles);


--
-- Name: ix_entity_relations_doc_object; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_entity_relations_doc_object ON public.entity_relations USING btree (processed_doc_id, object_entity_id);


--
-- Name: ix_entity_relations_doc_subject; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_entity_relations_doc_subject ON public.entity_relations USING btree (processed_doc_id, subject_entity_id);


--
-- Name: ix_fandom_wiki_chunk_extractions_status; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_fandom_wiki_chunk_extractions_status ON public.fandom_wiki_chunk_extractions USING btree (processed_doc_id, status);


--
-- Name: ix_internal_links_source_chunk_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_internal_links_source_chunk_id ON public.internal_links USING btree (source_chunk_id);


--
-- Name: ix_internal_links_target_chunk_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_internal_links_target_chunk_id ON public.internal_links USING btree (target_chunk_id);


--
-- Name: ix_named_entity_mentions_chunk_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_named_entity_mentions_chunk_id ON public.named_entity_mentions USING btree (chunk_id);


--
-- Name: ix_named_entity_mentions_entity_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_named_entity_mentions_entity_id ON public.named_entity_mentions USING btree (entity_id);


--
-- Name: ix_named_entity_mentions_entity_type; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_named_entity_mentions_entity_type ON public.named_entity_mentions USING btree (entity_type);


--
-- Name: ix_source_documents_processing_status; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_source_documents_processing_status ON public.source_documents USING btree (processing_status);


--
-- Name: ix_structural_units_parent_unit_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_structural_units_parent_unit_id ON public.structural_units USING btree (parent_unit_id);


--
-- Name: ix_structural_units_processed_doc_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ix_structural_units_processed_doc_id ON public.structural_units USING btree (processed_doc_id);


--
-- Name: chunks chunks_processed_doc_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.chunks
    ADD CONSTRAINT chunks_processed_doc_id_fkey FOREIGN KEY (processed_doc_id) REFERENCES public.processed_documents(processed_doc_id) ON DELETE CASCADE;


--
-- Name: chunks chunks_unit_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.chunks
    ADD CONSTRAINT chunks_unit_id_fkey FOREIGN KEY (unit_id) REFERENCES public.structural_units(unit_id) ON DELETE CASCADE;


--
-- Name: document_global_entity_catalogs document_global_entity_catalogs_processed_doc_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.document_global_entity_catalogs
    ADD CONSTRAINT document_global_entity_catalogs_processed_doc_id_fkey FOREIGN KEY (processed_doc_id) REFERENCES public.processed_documents(processed_doc_id) ON DELETE CASCADE;


--
-- Name: document_glossary_entries document_glossary_entries_glossary_run_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.document_glossary_entries
    ADD CONSTRAINT document_glossary_entries_glossary_run_id_fkey FOREIGN KEY (glossary_run_id) REFERENCES public.document_glossary_runs(glossary_run_id) ON DELETE CASCADE;


--
-- Name: document_glossary_entries document_glossary_entries_processed_doc_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.document_glossary_entries
    ADD CONSTRAINT document_glossary_entries_processed_doc_id_fkey FOREIGN KEY (processed_doc_id) REFERENCES public.processed_documents(processed_doc_id) ON DELETE CASCADE;


--
-- Name: document_glossary_runs document_glossary_runs_processed_doc_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.document_glossary_runs
    ADD CONSTRAINT document_glossary_runs_processed_doc_id_fkey FOREIGN KEY (processed_doc_id) REFERENCES public.processed_documents(processed_doc_id) ON DELETE CASCADE;


--
-- Name: document_glossary_runs document_glossary_runs_source_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.document_glossary_runs
    ADD CONSTRAINT document_glossary_runs_source_id_fkey FOREIGN KEY (source_id) REFERENCES public.source_documents(source_id) ON DELETE SET NULL;


--
-- Name: document_ontologies document_ontologies_processed_doc_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.document_ontologies
    ADD CONSTRAINT document_ontologies_processed_doc_id_fkey FOREIGN KEY (processed_doc_id) REFERENCES public.processed_documents(processed_doc_id) ON DELETE CASCADE;


--
-- Name: document_ontology_entity_schemas document_ontology_entity_schemas_entity_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.document_ontology_entity_schemas
    ADD CONSTRAINT document_ontology_entity_schemas_entity_id_fkey FOREIGN KEY (entity_id) REFERENCES public.entities(entity_id) ON DELETE CASCADE;


--
-- Name: document_ontology_entity_schemas document_ontology_entity_schemas_processed_doc_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.document_ontology_entity_schemas
    ADD CONSTRAINT document_ontology_entity_schemas_processed_doc_id_fkey FOREIGN KEY (processed_doc_id) REFERENCES public.processed_documents(processed_doc_id) ON DELETE CASCADE;


--
-- Name: entities entities_first_mention_chunk_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.entities
    ADD CONSTRAINT entities_first_mention_chunk_id_fkey FOREIGN KEY (first_mention_chunk_id) REFERENCES public.chunks(chunk_id) ON DELETE SET NULL;


--
-- Name: entities entities_processed_doc_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.entities
    ADD CONSTRAINT entities_processed_doc_id_fkey FOREIGN KEY (processed_doc_id) REFERENCES public.processed_documents(processed_doc_id) ON DELETE CASCADE;


--
-- Name: entity_relations entity_relations_object_entity_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.entity_relations
    ADD CONSTRAINT entity_relations_object_entity_id_fkey FOREIGN KEY (object_entity_id) REFERENCES public.entities(entity_id) ON DELETE CASCADE;


--
-- Name: entity_relations entity_relations_processed_doc_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.entity_relations
    ADD CONSTRAINT entity_relations_processed_doc_id_fkey FOREIGN KEY (processed_doc_id) REFERENCES public.processed_documents(processed_doc_id) ON DELETE CASCADE;


--
-- Name: entity_relations entity_relations_subject_entity_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.entity_relations
    ADD CONSTRAINT entity_relations_subject_entity_id_fkey FOREIGN KEY (subject_entity_id) REFERENCES public.entities(entity_id) ON DELETE CASCADE;


--
-- Name: fandom_wiki_chunk_extractions fandom_wiki_chunk_extractions_chunk_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.fandom_wiki_chunk_extractions
    ADD CONSTRAINT fandom_wiki_chunk_extractions_chunk_id_fkey FOREIGN KEY (chunk_id) REFERENCES public.chunks(chunk_id) ON DELETE CASCADE;


--
-- Name: fandom_wiki_chunk_extractions fandom_wiki_chunk_extractions_processed_doc_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.fandom_wiki_chunk_extractions
    ADD CONSTRAINT fandom_wiki_chunk_extractions_processed_doc_id_fkey FOREIGN KEY (processed_doc_id) REFERENCES public.processed_documents(processed_doc_id) ON DELETE CASCADE;


--
-- Name: fandom_wiki_entity_drafts fandom_wiki_entity_drafts_entity_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.fandom_wiki_entity_drafts
    ADD CONSTRAINT fandom_wiki_entity_drafts_entity_id_fkey FOREIGN KEY (entity_id) REFERENCES public.entities(entity_id) ON DELETE CASCADE;


--
-- Name: fandom_wiki_entity_drafts fandom_wiki_entity_drafts_processed_doc_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.fandom_wiki_entity_drafts
    ADD CONSTRAINT fandom_wiki_entity_drafts_processed_doc_id_fkey FOREIGN KEY (processed_doc_id) REFERENCES public.processed_documents(processed_doc_id) ON DELETE CASCADE;


--
-- Name: fandom_wiki_entity_merged fandom_wiki_entity_merged_entity_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.fandom_wiki_entity_merged
    ADD CONSTRAINT fandom_wiki_entity_merged_entity_id_fkey FOREIGN KEY (entity_id) REFERENCES public.entities(entity_id) ON DELETE CASCADE;


--
-- Name: fandom_wiki_entity_merged fandom_wiki_entity_merged_processed_doc_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.fandom_wiki_entity_merged
    ADD CONSTRAINT fandom_wiki_entity_merged_processed_doc_id_fkey FOREIGN KEY (processed_doc_id) REFERENCES public.processed_documents(processed_doc_id) ON DELETE CASCADE;


--
-- Name: named_entity_mentions fk_named_entity_mentions_entity_id; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.named_entity_mentions
    ADD CONSTRAINT fk_named_entity_mentions_entity_id FOREIGN KEY (entity_id) REFERENCES public.entities(entity_id) ON DELETE SET NULL;


--
-- Name: internal_links internal_links_source_chunk_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.internal_links
    ADD CONSTRAINT internal_links_source_chunk_id_fkey FOREIGN KEY (source_chunk_id) REFERENCES public.chunks(chunk_id) ON DELETE CASCADE;


--
-- Name: internal_links internal_links_target_chunk_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.internal_links
    ADD CONSTRAINT internal_links_target_chunk_id_fkey FOREIGN KEY (target_chunk_id) REFERENCES public.chunks(chunk_id) ON DELETE CASCADE;


--
-- Name: named_entity_mentions named_entity_mentions_chunk_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.named_entity_mentions
    ADD CONSTRAINT named_entity_mentions_chunk_id_fkey FOREIGN KEY (chunk_id) REFERENCES public.chunks(chunk_id) ON DELETE CASCADE;


--
-- Name: processed_documents processed_documents_source_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.processed_documents
    ADD CONSTRAINT processed_documents_source_id_fkey FOREIGN KEY (source_id) REFERENCES public.source_documents(source_id) ON DELETE CASCADE;


--
-- Name: structural_units structural_units_parent_unit_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.structural_units
    ADD CONSTRAINT structural_units_parent_unit_id_fkey FOREIGN KEY (parent_unit_id) REFERENCES public.structural_units(unit_id) ON DELETE CASCADE;


--
-- Name: structural_units structural_units_processed_doc_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.structural_units
    ADD CONSTRAINT structural_units_processed_doc_id_fkey FOREIGN KEY (processed_doc_id) REFERENCES public.processed_documents(processed_doc_id) ON DELETE CASCADE;


--
-- PostgreSQL database dump complete
--

\unrestrict 7QCYQz1Xh1tK1Cl5cLPEes0blMSquZZaOKaX2AOEFg2esv4hkN8bsEC2ssOInQX

