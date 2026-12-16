# Hands-on Sample: Discovering Structure Between Two Products

This walkthrough demonstrates the data-processing path in the public MMProdNet starter repository. It uses a tiny **synthetic** knowledge graph, not the original research dataset.

## 1. Scenario

Suppose a small catalogue contains two products:

- `product_A`
- `product_B`

Both products are associated with the same brand (`brand_X`) and category (`category_Y`). We represent these facts as typed edges:

```text
product_A ──manufactured_by──> brand_X
product_B ──manufactured_by──> brand_X

product_A ──belongs_to───────> category_Y
product_B ──belongs_to───────> category_Y
```

This representation makes the entities and relationship types explicit. It does not, by itself, prove that the two products are equivalent or that a recommendation should be made.

## 2. Inspect the JSON graph

Open [toy_kg.json](../examples/toy_kg.json):

```json
{
  "entities": [
    "product_A",
    "product_B",
    "brand_X",
    "category_Y"
  ],
  "triples": [
    ["product_A", "manufactured_by", "brand_X"],
    ["product_B", "manufactured_by", "brand_X"],
    ["product_A", "belongs_to", "category_Y"],
    ["product_B", "belongs_to", "category_Y"]
  ]
}
```

Each triple follows the convention:

`[head_entity, relation_type, tail_entity]`

## 3. Load and encode the graph

The package validates the input and creates deterministic ID maps. Entity and relation names are converted into integer IDs so they can be used by tensor-based models.

For this example, sorted mappings are:

**Entities**

| Entity | ID |
|---|---:|
| brand_X | 0 |
| category_Y | 1 |
| product_A | 2 |
| product_B | 3 |

**Relations**

| Relation | ID |
|---|---:|
| belongs_to | 0 |
| manufactured_by | 1 |

The corresponding tensor rows are:

```text
[
  [2, 1, 0],
  [3, 1, 0],
  [2, 0, 1],
  [3, 0, 1]
]
```

Each row is `[head_id, relation_id, tail_id]`.

## 4. Run the sample

From the repository root:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
python examples/run_toy_sample.py
```

The script prints the entity and relation maps, the readable graph facts, the integer tensor, and scores from a randomly initialised PyTorch baseline.

## 5. What the baseline score means

The current example uses a simple translational scoring function over trainable entity and relation embeddings. In this sample the embeddings are randomly initialised and **not trained**.

Therefore:
- the scores are only a demonstration that the code path runs;
- they are not probabilities or calibrated confidence values;
- they are not evidence that one relationship is more correct than another;
- they are not model accuracy, F1, MRR, Hits@K, or recommendation results.

## 6. How this connects to the full research direction

The thesis/research project identifies a larger heterogeneous graph (617K+ entities and approximately 4M relationships) and the following components:

- ModGated-RotatE and IRGNN for graph representation learning;
- SBERT for text representations;
- CLIP for multimodal image-text representations;
- FAISS for vector similarity search;
- Python and PyTorch for experimentation.

The public sample does **not** implement these complete research components. It is a teaching scaffold for understanding graph data loading and tensor conversion. The exact architecture, feature-fusion logic, training losses, sampling strategy, and evaluation protocol must be implemented from the verified thesis source code and research specification.

## 7. Files used in this walkthrough

- [Sample graph data](../examples/toy_kg.json)
- [Runnable script](../examples/run_toy_sample.py)
- [Graph data loader](../src/mmprodnet/data.py)
- [Triple-to-tensor conversion](../src/mmprodnet/graph.py)
- [Illustrative PyTorch embeddings](../src/mmprodnet/embeddings.py)
- [Baseline command line](../src/mmprodnet/baseline.py)

---
*All names and relationships in this toy example are synthetic and are included for code demonstration only.*
