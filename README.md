# MMProdNet
## A Multimodal Knowledge Graph Framework for Product Relationship Discovery

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-compatible-ee4c2c.svg)](https://pytorch.org/)
[![Status](https://img.shields.io/badge/Research-Manuscript%20under%20review-orange.svg)](#research-status)
[![License](https://img.shields.io/badge/License-TBD-lightgrey.svg)](#license)

**MMProdNet** is a research project investigating product-relationship discovery using a heterogeneous multimodal knowledge graph. The project brings together graph-structured relational information and semantic representations from product content to support the modelling and discovery of relationships among products and related entities.

> **Research scope.** This repository currently provides a structured research description and an extensible baseline scaffold. It is not a release of the complete thesis implementation, original dataset, trained checkpoints, or reported experimental pipeline.

---

## Contents

- [Research motivation](#research-motivation)
- [Project at a glance](#project-at-a-glance)
- [Framework overview](#framework-overview)
- [Methods and components](#methods-and-components)
- [Repository structure](#repository-structure)
- [Quick start](#quick-start)
- [Hands-on toy example](#hands-on-toy-example)
- [Data format](#data-format)
- [Baseline scaffold](#baseline-scaffold)
- [Research status](#research-status)
- [Reproducibility and responsible use](#reproducibility-and-responsible-use)
- [Citation](#citation)
- [Acknowledgements](#acknowledgements)
- [Contact](#contact)

## Research motivation

Product information is distributed across heterogeneous sources and modalities. A product may be connected to other products and entities through different kinds of relationships, while its textual and visual content carries additional semantic signals. A knowledge-graph perspective offers a way to represent entities and typed relations explicitly; multimodal representations can add complementary semantic evidence.

MMProdNet studies this problem through a heterogeneous knowledge graph and a combination of graph-based and representation-learning components. Its central research direction is to use structural and multimodal information for product relationship discovery.

## Project at a glance

| Dimension | Project information |
|---|---|
| Research title | Multimodal Knowledge Graph Framework for Product Relationship Discovery |
| Graph scale | 617K+ entities and approximately 4M relationships |
| Graph setting | Heterogeneous knowledge graph |
| Graph methods named in the research | ModGated-RotatE and IRGNN |
| Semantic / retrieval components | SBERT and FAISS |
| Multimodal component | CLIP |
| Main research tooling | Python and PyTorch |
| Researcher | Vikash Prabhat |
| Academic context | M.Tech in Data Science and Machine Learning, Rashtriya Raksha University |
| Thesis research association | IIT Patna |

The graph-scale figures above describe the research project as recorded in the researcher's project/CV information. They are not a claim that the data is included in this public repository.

## Framework overview

At a conceptual level, the research combines the following kinds of information and computation:

1. **Heterogeneous graph representation:** represent entities and typed relationships in a graph structure.
2. **Semantic representation:** use sentence-level language representations (SBERT) to encode available textual information.
3. **Visual-semantic representation:** use CLIP as a multimodal component for image/text representation where corresponding data is available.
4. **Graph representation learning:** investigate graph methods including ModGated-RotatE and IRGNN.
5. **Similarity search:** use FAISS as a retrieval component for efficient nearest-neighbour search over vector representations.
6. **Relationship discovery:** combine graph structure and semantic evidence to support product relationship discovery.

This is a high-level research description, not a complete specification of the original architecture. Exact equations, feature-fusion details, training objectives, negative-sampling strategy, hyperparameters, and evaluation protocol should be taken from the thesis/manuscript and will be added only when the corresponding materials are available for publication.

## Methods and components

| Component | Role in the research direction |
|---|---|
| ModGated-RotatE | Graph representation / knowledge-graph modelling component named in the project |
| IRGNN | Graph neural network component named in the project |
| SBERT | Text semantic embedding |
| CLIP | Multimodal image-text representation |
| FAISS | Vector similarity search |
| PyTorch | Model development and experimentation framework |

The table deliberately describes component roles at a general level. It does not invent undocumented architectural details or claim a particular component configuration beyond the project summary.

## Repository structure

```text
MMProdNet/
├── README.md
├── requirements.txt
├── pyproject.toml
├── .gitignore
├── configs/
│   └── baseline.yaml
├── data/
│   └── README.md
├── docs/
│   ├── methodology.md
│   └── reproducibility.md
├── examples/
│   └── toy_kg.json
├── notebooks/
│   └── README.md
├── src/
│   └── mmprodnet/
│       ├── __init__.py
│       ├── data.py
│       ├── embeddings.py
│       ├── graph.py
│       ├── retrieval.py
│       └── baseline.py
└── tests/
    └── test_baseline.py
```

## Quick start

### 1. Clone the repository

```bash
git clone https://github.com/vikashprabhat-IIMA/MMProdNet.git
cd MMProdNet
```

### 2. Create an environment

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

### 4. Run the example baseline

```bash
python -m mmprodnet.baseline --input examples/toy_kg.json
```

### 5. Run the hands-on Product A / Product B sample

```bash
python examples/run_toy_sample.py
```

The step-by-step walkthrough is available in [docs/quickstart_sample.md](docs/quickstart_sample.md).

### 6. Run tests

```bash
pytest
```

The starter baseline is intentionally small and uses a toy graph. It is provided to demonstrate data validation and a simple relation-aware embedding/scoring workflow; it is not the claimed MMProdNet thesis model.

## Hands-on toy example

The repository includes a tiny synthetic example with two products, one shared brand, and one shared category. It demonstrates how product facts are represented as typed knowledge-graph triples, converted to integer IDs, and passed to the illustrative PyTorch scoring baseline. See the [hands-on walkthrough](docs/quickstart_sample.md) and [sample runner](examples/run_toy_sample.py).

## Data format

The starter accepts a JSON object with an `entities` list and a `triples` list. Each triple is represented as `[head, relation, tail]`.

Example:

```json
{
  "entities": ["product_A", "product_B", "brand_X"],
  "triples": [
    ["product_A", "same_brand_as", "brand_X"],
    ["product_B", "same_brand_as", "brand_X"]
  ]
}
```

See [examples/toy_kg.json](examples/toy_kg.json), [examples/run_toy_sample.py](examples/run_toy_sample.py), and [data/README.md](data/README.md).

## Baseline scaffold

The Python package provides:
- input validation for entities and typed triples;
- deterministic ID mapping for entities and relations;
- a lightweight PyTorch translational baseline for demonstrating a link-scoring interface;
- a simple command-line example.

It does **not** implement ModGated-RotatE, IRGNN, the original multimodal fusion mechanism, the thesis training pipeline, or the original experimental evaluation. Those should be added from verified source materials rather than approximated and presented as original research code.

## Research status

The associated manuscript is recorded in the researcher's CV as **under review at ACM Multimedia 2026**. This repository does not represent the work as accepted or published.

No experimental performance metrics are reported here. No claim is made that the public toy baseline reproduces the research results.

## Reproducibility and responsible use

- The original graph, source data, and model checkpoints are not included.
- Do not upload licensed, confidential, personally identifiable, or institutionally restricted data.
- Record dataset version, preprocessing, random seeds, model configuration, and evaluation protocol for any future experiment.
- Report metrics with the evaluation split, candidate-generation protocol, and baseline definitions.
- Distinguish original research implementations from illustrative reference code.
- Consult the relevant data and model licences before redistribution.

See [docs/reproducibility.md](docs/reproducibility.md) and [data/README.md](data/README.md).

## Citation

A complete bibliographic citation will be added once the manuscript is publicly available in a citable form. Until then, please refer to the project by its title and researcher:

**Vikash Prabhat.** *Multimodal Knowledge Graph Framework for Product Relationship Discovery (MMProdNet).* Research project / M.Tech thesis work.

## Acknowledgements

The work is part of the researcher's M.Tech in Data Science and Machine Learning at Rashtriya Raksha University, with thesis research associated with IIT Patna. Institutional and supervisory acknowledgements will be stated in the final scholarly record according to the thesis/manuscript.

## Contact

**Vikash Prabhat**  
GitHub: [@vikashprabhat-IIMA](https://github.com/vikashprabhat-IIMA)

---

*For academic use, please cite the publicly available scholarly version when one becomes available.*
