"""Run a tiny Product A / Product B MMProdNet data-pipeline example.

This demonstrates data loading, triple-to-ID conversion, and a randomly
initialised PyTorch baseline score. It is not the original MMProdNet model
and does not perform training or make product recommendations.
"""
from __future__ import annotations

from pathlib import Path
import sys

# Make the package importable when this script is launched from the repository
# root, including before an editable install has been performed.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import torch

from mmprodnet.data import KnowledgeGraph
from mmprodnet.graph import triples_to_tensor
from mmprodnet.embeddings import KnowledgeGraphEmbeddings


def main() -> None:
    torch.manual_seed(42)

    data_path = PROJECT_ROOT / "examples" / "toy_kg.json"
    graph = KnowledgeGraph.from_json(data_path)
    triple_tensor, entity_to_id, relation_to_id = triples_to_tensor(graph)

    print("\nMMProdNet | Product A / Product B toy example")
    print("=" * 52)
    print(f"Entities ({len(entity_to_id)}):")
    for name, idx in entity_to_id.items():
        print(f"  {name:16s} -> {idx}")

    print(f"\nRelations ({len(relation_to_id)}):")
    for name, idx in relation_to_id.items():
        print(f"  {name:16s} -> {idx}")

    print("\nKnowledge graph facts:")
    for head, relation, tail in graph.triples:
        print(f"  {head} --[{relation}]--> {tail}")

    print("\nInteger triple tensor [head_id, relation_id, tail_id]:")
    print(triple_tensor.tolist())

    model = KnowledgeGraphEmbeddings(
        num_entities=len(entity_to_id),
        num_relations=len(relation_to_id),
        embedding_dim=16,
    )
    with torch.no_grad():
        scores = model.score(triple_tensor)

    print("\nIllustrative untrained baseline scores:")
    for triple, score in zip(graph.triples, scores.tolist()):
        print(
            f"  {triple[0]} --[{triple[1]}]--> {triple[2]} "
            f"| score={score:.4f}"
        )

    print("\nNote: scores come from randomly initialised embeddings.")
    print("They are not trained predictions, accuracy metrics, or recommendations.")


if __name__ == "__main__":
    main()
