"""Small NumPy nearest-neighbour helper; FAISS integration is a future extension."""
from __future__ import annotations

import numpy as np


def cosine_top_k(query: np.ndarray, candidates: np.ndarray, k: int = 5) -> list[tuple[int, float]]:
    """Return candidate row indices ranked by cosine similarity.

    This transparent helper is intended for small examples. For large-scale vector
    search, use a configured FAISS index and document its metric and parameters.
    """
    query = np.asarray(query, dtype=np.float32).reshape(-1)
    candidates = np.asarray(candidates, dtype=np.float32)
    if candidates.ndim != 2 or candidates.shape[1] != query.shape[0]:
        raise ValueError("candidates must be [n_candidates, embedding_dim].")
    if k < 1:
        raise ValueError("k must be >= 1.")
    q_norm = np.linalg.norm(query)
    norms = np.linalg.norm(candidates, axis=1)
    denom = norms * q_norm
    scores = np.divide(candidates @ query, denom, out=np.zeros(len(candidates), dtype=np.float32), where=denom > 0)
    order = np.argsort(-scores)[: min(k, len(scores))]
    return [(int(i), float(scores[i])) for i in order]
