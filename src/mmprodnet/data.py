"""Utilities for loading and validating a simple knowledge-graph JSON file."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class KnowledgeGraph:
    entities: tuple[str, ...]
    relations: tuple[str, ...]
    triples: tuple[tuple[str, str, str], ...]

    @classmethod
    def from_json(cls, path: str | Path) -> "KnowledgeGraph":
        with Path(path).open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        return cls.from_mapping(payload)

    @classmethod
    def from_mapping(cls, payload: dict) -> "KnowledgeGraph":
        if not isinstance(payload, dict):
            raise ValueError("Input must be a JSON object.")
        raw_entities = payload.get("entities")
        raw_triples = payload.get("triples")
        if not isinstance(raw_entities, list) or not isinstance(raw_triples, list):
            raise ValueError("Expected 'entities' and 'triples' lists.")

        entities = tuple(dict.fromkeys(_valid_name(x, "entity") for x in raw_entities))
        entity_set = set(entities)
        triples: list[tuple[str, str, str]] = []
        relations: set[str] = set()
        for index, triple in enumerate(raw_triples):
            if not isinstance(triple, list) or len(triple) != 3:
                raise ValueError(f"Triple at index {index} must be [head, relation, tail].")
            head = _valid_name(triple[0], "head")
            relation = _valid_name(triple[1], "relation")
            tail = _valid_name(triple[2], "tail")
            if head not in entity_set or tail not in entity_set:
                raise ValueError(f"Triple at index {index} refers to an undeclared entity.")
            triples.append((head, relation, tail))
            relations.add(relation)

        return cls(entities, tuple(sorted(relations)), tuple(triples))


def _valid_name(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} names must be non-empty strings.")
    return value.strip()


def build_id_maps(graph: KnowledgeGraph) -> tuple[dict[str, int], dict[str, int]]:
    """Return deterministic entity and relation ID mappings."""
    entity_to_id = {name: idx for idx, name in enumerate(sorted(graph.entities))}
    relation_to_id = {name: idx for idx, name in enumerate(sorted(graph.relations))}
    return entity_to_id, relation_to_id
