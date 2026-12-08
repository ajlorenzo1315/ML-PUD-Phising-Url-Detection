# 10 — Learning Curves and Scalability Benchmark

## Research Objective

This stage investigates the relationship between training dataset size, predictive performance,
computational cost and generalization.

Training size and sampling policy are treated as additional experimental variables.

## Training Size Configurations

The benchmark supports fractional and absolute training budgets.

Fractional configurations evaluate performance relative to the available training partition.

Absolute configurations enable comparisons across datasets using equivalent sample budgets.

## Nested Training Subsets

Nested sampling ensures that smaller training subsets are contained within larger subsets under
equivalent sampling conditions.

This reduces variability introduced by independently generated training subsets.

## Sampling Policies

The benchmark is designed to evaluate random, stratified, balanced, domain-aware, temporal and
source-aware sampling policies.

Sampling policies are retained as independent experimental configurations.

## Leakage Prevention

Training subset selection is performed after constructing the outer experimental split.

Validation and test partitions remain unchanged.

Learned preprocessing, feature selection and model optimization must operate exclusively on the
corresponding training partitions.

## Computational Scalability

The benchmark evaluates:

- Effective training size.
- Training class distribution.
- Training duration.
- Memory consumption.
- Classification performance.
- Inference efficiency.

## Reproducibility

Learning configuration identifiers, sampling policies, effective training sizes and random seeds are
recorded as experimental metadata.

These parameters must be included in experiment fingerprints.

## Limitations

Requested training budgets may be incompatible with small datasets.

Group-based sampling may produce effective sample sizes different from the requested budgets.

Temporal sampling requires reliable collection timestamps.

Class coverage does not guarantee sufficient samples for every internal cross-validation protocol.

## Implementation Status

The initial implementation supports reproducible nested class-aware sampling.

Additional sampling policies and full benchmark integration are introduced in subsequent
implementation stages.
