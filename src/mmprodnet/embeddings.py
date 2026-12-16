"""Simple trainable embeddings used by the illustrative baseline only."""
from __future__ import annotations

import torch
from torch import nn


class KnowledgeGraphEmbeddings(nn.Module):
    """Entity and relation embeddings for a minimal translational baseline."""

    def __init__(self, num_entities: int, num_relations: int, embedding_dim: int = 64):
        super().__init__()
        if num_entities < 1 or num_relations < 1 or embedding_dim < 1:
            raise ValueError("Entity count, relation count, and dimension must be positive.")
        self.entity = nn.Embedding(num_entities, embedding_dim)
        self.relation = nn.Embedding(num_relations, embedding_dim)
        nn.init.xavier_uniform_(self.entity.weight)
        nn.init.xavier_uniform_(self.relation.weight)

    def score(self, triples: torch.Tensor) -> torch.Tensor:
        """Return negative L1 distance for (head, relation, tail) triples."""
        if triples.ndim != 2 or triples.shape[1] != 3:
            raise ValueError("triples must have shape [batch, 3].")
        h = self.entity(triples[:, 0])
        r = self.relation(triples[:, 1])
        t = self.entity(triples[:, 2])
        return -(h + r - t).abs().sum(dim=-1)
