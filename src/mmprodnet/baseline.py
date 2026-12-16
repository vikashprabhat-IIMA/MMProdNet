"""Runnable toy translational baseline; not the original MMProdNet model."""
from __future__ import annotations

import argparse
import torch

from .data import KnowledgeGraph
from .graph import triples_to_tensor
from .embeddings import KnowledgeGraphEmbeddings


def run(input_path: str, embedding_dim: int = 32, seed: int = 42) -> None:
    torch.manual_seed(seed)
    graph = KnowledgeGraph.from_json(input_path)
    triples, entity_ids, relation_ids = triples_to_tensor(graph)
    print(f"Entities: {len(entity_ids)} | Relations: {len(relation_ids)} | Triples: {len(graph.triples)}")
    if triples.numel() == 0:
        print("No triples available; nothing to score.")
        return
    model = KnowledgeGraphEmbeddings(len(entity_ids), len(relation_ids), embedding_dim)
    with torch.no_grad():
        scores = model.score(triples)
    for triple, score in zip(graph.triples, scores.tolist()):
        print(f"{triple[0]} --[{triple[1]}]--> {triple[2]} | baseline score: {score:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Path to KG JSON file.")
    parser.add_argument("--embedding-dim", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run(args.input, args.embedding_dim, args.seed)


if __name__ == "__main__":
    main()
