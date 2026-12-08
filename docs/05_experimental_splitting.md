# 05 — Comparative Dataset Splitting Benchmark

## Research Objective

ML-PUD evaluates the impact of dataset partitioning methodologies on phishing URL detection
performance, class distribution, sample independence and generalization.

Dataset splitting is treated as an experimental variable rather than a fixed preprocessing decision.

## Experimental Strategies

The benchmark includes 18 strategies covering:

- Random and stratified holdout.
- URL, hostname and domain-aware grouping.
- Stratified group-aware holdout.
- Conventional and group-aware cross-validation.
- Repeated holdout experiments.
- Temporal and rolling temporal evaluation.
- Official dataset partitions.
- Cross-dataset evaluation.
- Leave-one-dataset-out evaluation.

## Data Cleaning Policies

Three data cleaning policies are considered:

1. Raw standardized samples.
2. Conflict-free samples.
3. Conflict-free and deduplicated samples.

The raw policy is intended for diagnostic comparisons and must not be interpreted as a leakage-free
evaluation protocol.

## Partition Ratios

The following training, validation and testing proportions are evaluated:

| Training | Validation | Testing |
| -------: | ---------: | ------: |
|      50% |        25% |     25% |
|      60% |        20% |     20% |
|      70% |        15% |     15% |
|      80% |        10% |     10% |
|      90% |         5% |      5% |

Group-aware and temporal restrictions may prevent exact sample-level proportions.

## Cross-Validation

The benchmark supports K-Fold, Stratified K-Fold, Group K-Fold and Stratified Group K-Fold.

Three, five and ten outer folds are considered.

An internal validation partition is obtained from the outer training pool.

Outer test folds are not used for hyperparameter optimization.

## Data Independence

Partition independence is evaluated at four levels:

- Sample identifiers.
- Normalized URL hashes.
- Hostnames.
- Registered domain groups.

Random and stratified strategies are retained as diagnostic baselines even when domain overlap
exists.

Group-aware strategies enforce their corresponding independence constraints.

## Temporal Evaluation

Temporal strategies use available collection timestamps to construct chronological training,
validation and testing partitions.

A configurable temporal gap is introduced between partitions.

Datasets without sufficient timestamp coverage are excluded from temporal experiments.

The official PhreshPhish test partition remains reserved for its corresponding evaluation protocols.

## External Evaluation

Cross-dataset evaluation measures transfer performance between independent dataset sources.

Leave-one-dataset-out experiments reserve an entire target source for evaluation.

Both overlapping and domain-independent variants can be evaluated.

The reserved target is not used for supervised feature selection or hyperparameter optimization.

## Partition Diagnostics

Each experimental manifest is accompanied by statistics describing:

- Sample counts.
- Class distributions.
- Unique URLs, hostnames and domains.
- Duplicate ratios.
- Cross-partition overlap.
- Jaccard similarity.
- Previously unseen domains.
- Collection date ranges.
- Dataset provenance.
- Partition generation time.

## Feature Distribution Shift

Feature distributions are compared using standardized mean differences, Kolmogorov-Smirnov
statistics, Wasserstein distances and Population Stability Index.

Test distribution diagnostics are descriptive and must not influence model optimization.

## Reproducibility

Experimental configurations define random seeds, partition ratios, cross-validation folds and
cleaning policies.

Partition manifests preserve original sample identifiers and can be reused by classical machine
learning, deep learning and contextual classification pipelines.

## References

Scikit-learn documentation: Cross-validation — evaluating estimator performance.

https://scikit-learn.org/stable/modules/cross_validation.html

Scikit-learn documentation: Visualizing cross-validation behavior.

https://scikit-learn.org/stable/auto_examples/model_selection/plot_cv_indices.html
