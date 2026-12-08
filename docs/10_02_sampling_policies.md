# 10.2 — Advanced Sampling Policies

## Research Objective

This stage investigates the impact of training sample selection on phishing URL detection
performance, generalization and computational efficiency.

Sampling policy is considered an independent experimental variable alongside dataset provenance,
cleaning profile, feature representation, split strategy, classification model, hyperparameter
optimization and training size.

## Sampling Policies

The benchmark provides fourteen sampling policies:

| ID  | Policy                  |
| --- | ----------------------- |
| P00 | Original                |
| P01 | Random nested           |
| P02 | Stratified nested       |
| P03 | Balanced nested         |
| P04 | Domain grouped          |
| P05 | Temporal oldest         |
| P06 | Temporal newest         |
| P07 | Source stratified       |
| P08 | Source-class stratified |
| P09 | Domain diverse          |
| P10 | Source balanced         |
| P11 | Class-domain diverse    |
| P12 | Source-class balanced   |
| P13 | Domain frequency        |

## Nested Sampling

Sampling policies generate deterministic sample orders under equivalent training data, input
ordering, policy configuration and random seed.

Smaller training subsets are contained within larger subsets whenever both configurations are
feasible.

## Class Distribution

Stratified sampling approximately preserves the original class distribution.

Balanced sampling prioritizes equal representation without duplicating existing samples or
generating synthetic observations.

When a sampling group is exhausted, remaining samples are selected from the available groups.

## Domain-Aware Sampling

Domain-grouped sampling selects complete domain groups.

Domain-diverse sampling prioritizes the representation of different registered domains.

Domain-frequency sampling prioritizes domains containing a larger number of training observations.

Class-domain sampling considers domain diversity independently within each classification label.

Domain grouping during sampling does not replace domain-aware outer splitting.

## Temporal Sampling

Temporal sampling supports oldest-first and newest-first selection.

Temporal policies require valid and semantically reliable collection timestamps.

Dataset download dates must not be interpreted as URL collection dates unless this equivalence is
justified.

## Source-Aware Sampling

Source-aware policies investigate the influence of dataset provenance and source representation.

Source-class policies operate on observed combinations of dataset provenance and classification
label.

Balanced source-class sampling does not guarantee simultaneously balanced marginal distributions.

## Sampling Diagnostics

Each inspected subset records available diagnostics including:

- Requested and effective training sizes.
- Training budget utilization.
- Class distributions.
- Class imbalance.
- Normalized entropy.
- Unique URLs.
- Duplicate URL rate.
- Domain diversity and coverage.
- Source diversity and coverage.
- Distribution differences.
- Temporal coverage.
- Sampling execution time.

## Distribution Analysis

Total variation distance measures differences between original and sampled categorical
distributions.

Normalized Shannon entropy provides a measure of distribution balance over observed categories.

Entropy is interpreted jointly with category count and original category coverage.

## Leakage Prevention

Sampling is applied exclusively to the outer training partition.

Validation and test partitions are not modified.

Sampling decisions must not depend on validation or test labels, domain frequencies or other
evaluation partition characteristics.

Learned preprocessing and feature selection must be fitted inside the corresponding training
partitions.

## Compatibility

Policies may be incompatible with datasets lacking required metadata.

Training subsets must meet minimum binary class coverage requirements.

Complete domain group sampling may produce fewer samples than requested.

Incompatible configurations are recorded as skipped.

## Execution

Run sampling inspection with an existing outer training partition:

    python scripts/inspect_sampling.py \
        --train-parquet PATH_TO_TRAIN.parquet \
        --learning all \
        --sampling all \
        --seeds 42

Run sampling tests:

    python -m pytest tests/test_sampling_policies.py -v

## Reproducibility

Sampling configuration identifiers, implementation versions, random seeds and effective sample sizes
are retained as experimental metadata.

These parameters must be incorporated into model experiment fingerprints.

## Limitations

Sampling inspection does not train or evaluate classification models.

Nested group sampling may underutilize the available training budget.

Balanced sampling is constrained by sample availability.

Minimum binary class coverage does not guarantee compatibility with internal cross-validation.

Sampling orders may influence order-sensitive classification algorithms.

Full benchmark and experiment registry integration is implemented in a subsequent stage.
