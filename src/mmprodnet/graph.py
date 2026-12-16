"""Conversion helpers for graph triples."""
from __future__ import annotations

import torch

from .data import KnowledgeGraph, build_id_maps


def triples_to_tensor(graph: KnowledgeGraph) -> tuple[torch.Tensor, dict[str, int], dict[str, int]]:
    """Convert triples to integer IDs in (head, relation, tail) order."""
    entity_to_id, relation_to_id = build_id_maps(graph)
    rows = [
        (entity_to_id[h], relation_to_id[r], entity_to_id[t])
        for h, r, t in graph.triples
    ]
    tensor = torch.tensor(rows, dtype=torch.long)
    if not rows:
        tensor = torch.empty((0, 3), dtype=torch.long)
    return tensor, entity_to_id, relation_to_id
