"""Вспомогательные шаги для NER: эвристики, кандидаты для стыковки с GLiNER."""

from kirana.processing.ner_support.morph_entity_cluster import (
    MorphSurfaceCluster,
    build_clusters_from_ner_gliner_cache,
    clusters_to_jsonable,
    collect_ner_surface_type_counts,
    lemma_cluster_key,
)
from kirana.processing.ner_support.proper_name_candidates import (
    ProperNameCandidate,
    ProperNameExtraction,
    extract_proper_name_candidates,
    gliner_disambiguation_payload,
)

__all__ = [
    "MorphSurfaceCluster",
    "ProperNameCandidate",
    "ProperNameExtraction",
    "build_clusters_from_ner_gliner_cache",
    "clusters_to_jsonable",
    "collect_ner_surface_type_counts",
    "extract_proper_name_candidates",
    "gliner_disambiguation_payload",
    "lemma_cluster_key",
]
