# Data directory

This directory is reserved for datasets used in MMProdNet experiments.

## Public repository policy

The original research graph (reported at 617K+ entities and approximately 4M relationships) is **not included** in this repository. No access to the source data is implied by this scaffold.

Recommended local layout:

```text
data/
├── raw/          # Original source files; keep out of Git unless licensed
├── interim/      # Intermediate transformations
├── processed/    # Model-ready graph splits
└── README.md
```

## Suggested triple schema

A knowledge-graph triple is represented as:

`(head_entity, relation_type, tail_entity)`

For real experiments, maintain separate metadata for entity types, relation types, modality availability, source provenance, timestamps (when applicable), and train/validation/test membership.

## Data protection checklist

- Verify dataset licence and redistribution rights.
- Remove personal, confidential, proprietary, and institutionally restricted information.
- Keep credentials and access tokens outside the repository.
- Document source, extraction date, filters, and preprocessing.
- Avoid leakage between training, validation, and test splits.
