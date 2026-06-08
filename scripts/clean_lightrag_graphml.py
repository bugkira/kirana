#!/usr/bin/env python3
"""Очистка LightRAG GraphML: merge алиасов, шум, слабая связность.

Постобработка экспорта GraphML; переиндексация LightRAG sidecar не нужна.

Пример:
  PYTHONPATH=src poetry run python scripts/clean_lightrag_graphml.py \\
      lightrag_pikovaya.graphml --pikovaya-aliases --stats

  PYTHONPATH=src poetry run python scripts/clean_lightrag_graphml.py \\
      lightrag_pikovaya.graphml --pikovaya-aliases -o lightrag_pikovaya_clean.graphml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from kirana.integrations.lightrag.graphml_aliases import PIKOVAYA_DAMA_ALIASES
from kirana.integrations.lightrag.graphml_clean import GraphCleanConfig, clean_lightrag_graph
from kirana.integrations.lightrag.graphml_io import parse_graphml, write_graphml


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Clean LightRAG GraphML export (alias merge, noise, degree). "
            "Works on saved .graphml only; LightRAG re-index is not required."
        ),
    )
    parser.add_argument("graphml", type=Path)
    parser.add_argument("-o", "--output", type=Path, default=None, help="Write cleaned GraphML")
    parser.add_argument("--stats", action="store_true", help="Print before/after stats")
    parser.add_argument(
        "--person-only",
        action="store_true",
        help="Keep only person nodes (default: person+location)",
    )
    parser.add_argument("--min-degree", type=int, default=1, help="Min edge-count per node (2 = aggressive k-core)")
    parser.add_argument("--min-weight", type=float, default=1.0)
    parser.add_argument("--no-merge-case", action="store_true")
    parser.add_argument(
        "--pikovaya-aliases",
        action="store_true",
        help="Merge Пиковая дама person/location aliases (Графиня ***, Дом Графини ***, Paul→Томский, …)",
    )
    parser.add_argument("--include-all-types", action="store_true")
    args = parser.parse_args()

    if not args.graphml.is_file():
        print(f"File not found: {args.graphml}", file=sys.stderr)
        return 1

    nodes, edges = parse_graphml(args.graphml)
    if args.include_all_types:
        allowed = frozenset({n.entity_type for n in nodes if n.entity_type})
    elif args.person_only:
        allowed = frozenset({"person"})
    else:
        allowed = frozenset({"person", "location"})

    alias_map = dict(PIKOVAYA_DAMA_ALIASES) if args.pikovaya_aliases else {}
    cfg = GraphCleanConfig(
        allowed_entity_types=allowed,
        merge_case_duplicates=not args.no_merge_case,
        label_alias_map=alias_map,
        min_degree=args.min_degree,
        min_edge_weight=args.min_weight,
    )
    out_nodes, out_edges, report = clean_lightrag_graph(nodes, edges, cfg)

    if args.stats or args.output is None:
        print(f"Input:  {report.nodes_in} nodes, {report.edges_in} edges")
        print(f"Output: {report.nodes_out} nodes, {report.edges_out} edges")
        print(f"Merged alias groups: {report.merged_label_groups} ({report.merged_label_aliases} labels)")
        print(
            "Dropped edges: "
            f"type={report.dropped_type_edges}, "
            f"noise={report.dropped_noise_edges}, "
            f"low_weight={report.dropped_low_weight_edges}, "
            f"weak_degree={report.dropped_weak_degree_edges}, "
            f"dup={report.dropped_duplicate_edges}",
        )
        if report.label_remap:
            examples = [(a, b) for a, b in report.label_remap.items() if a != b][:8]
            if examples:
                print("Remap examples:", examples)

    if args.output:
        write_graphml(args.output, out_nodes, out_edges)
        print(f"Wrote {args.output}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
