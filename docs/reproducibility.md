# Reproducibility Protocol

For each experiment, record the following.

## Data
- Dataset name, version, source, licence, extraction date.
- Entity and relation counts after each preprocessing step.
- Entity/relation type mappings and missing-modality statistics.
- Train/validation/test split procedure and leakage checks.

## Models
- Exact architecture and implementation commit.
- Pretrained model names and immutable revision identifiers.
- Embedding dimensions, loss, optimizer, scheduler, and regularization.
- Negative sampling strategy and batch construction.

## Runtime
- Python, PyTorch, CUDA, driver, and package versions.
- Hardware type and memory.
- Random seeds and deterministic settings.

## Evaluation
- Candidate generation and filtering rules.
- Metrics, aggregation method, and number of independent runs.
- Baseline configurations and hyperparameter search budget.
- Confidence intervals or dispersion where appropriate.

## Artifact policy
Do not commit credentials, restricted data, large licensed datasets, or model files unless sharing is permitted. Use release assets or an approved artifact repository when appropriate. Ensure every reported number can be traced to a script, configuration, data version, and log.
