import torch
import pytest

from mmprodnet.data import KnowledgeGraph, build_id_maps
from mmprodnet.graph import triples_to_tensor
from mmprodnet.embeddings import KnowledgeGraphEmbeddings


def sample_graph():
    return KnowledgeGraph.from_mapping({
        "entities": ["p1", "brand"],
        "triples": [["p1", "made_by", "brand"]]
    })


def test_graph_maps_and_tensor():
    graph = sample_graph()
    tensor, entity_ids, relation_ids = triples_to_tensor(graph)
    assert tensor.shape == (1, 3)
    assert entity_ids["p1"] != entity_ids["brand"]
    assert relation_ids == {"made_by": 0}


def test_baseline_score_shape():
    graph = sample_graph()
    tensor, entity_ids, relation_ids = triples_to_tensor(graph)
    model = KnowledgeGraphEmbeddings(len(entity_ids), len(relation_ids), 8)
    scores = model.score(tensor)
    assert scores.shape == (1,)
    assert torch.isfinite(scores).all()


def test_invalid_triple_is_rejected():
    with pytest.raises(ValueError):
        KnowledgeGraph.from_mapping({"entities": ["p1"], "triples": [["p1", "rel", "missing"]]})
