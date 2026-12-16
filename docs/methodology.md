# Methodology: Research Concept and Implementation Boundaries

## 1. Problem setting

MMProdNet investigates product relationship discovery in a heterogeneous knowledge graph. The graph contains entities and typed relationships; product-related textual and visual signals can provide additional semantic information.

## 2. High-level research components

### Heterogeneous graph
Represent entities and typed edges as graph facts. Entity and relation vocabularies must be versioned and mapped consistently across splits.

### Text semantics
SBERT is identified as a component in the project. In a complete experiment, document the exact model checkpoint, text fields, truncation and normalization policy, embedding dimension, and missing-text treatment.

### Visual semantics
CLIP is identified as a multimodal component. Document the exact checkpoint, image preprocessing, image-to-entity matching, and handling of missing or multiple images.

### Graph modelling
ModGated-RotatE and IRGNN are named methods in the research project. Their exact architecture, gating equations, relation parameterization, neighborhood aggregation, losses, and training schedules must follow the original research implementation or scholarly manuscript. This repository does not infer or reconstruct those details.

### Vector retrieval
FAISS is identified as a retrieval component. Any published result should specify index type, metric, normalization, search parameters, and candidate filtering.

## 3. Evaluation protocol

A complete evaluation should state:
- graph split construction and temporal/entity leakage controls;
- task definition and candidate generation;
- ranking metrics (for example, MRR and Hits@K only when actually measured);
- negative sampling and filtering rules;
- baseline implementations and tuning budget;
- random seeds, number of runs, and uncertainty reporting.

No results are asserted in this document.

## 4. Public code status

The code presently included is an illustrative, lightweight baseline scaffold. It is not the thesis model implementation. The full methods should be integrated only from verified source code and documented experimental materials.
