# 09 — Hyperparameter Optimization Benchmark

## Research Objective

This stage evaluates the impact of hyperparameter optimization on phishing URL detection
performance, computational efficiency and generalization.

Optimization is treated as an experimental variable alongside classification model, dataset
provenance, cleaning policy, splitting strategy, feature selection and URL representation.

## Optimization Methods

The benchmark includes eleven optimization configurations:

- Baseline hyperparameters.
- Predefined candidate search.
- Grid Search.
- Randomized Search.
- Halving Grid Search.
- Halving Random Search.
- Gaussian process-based Bayesian optimization.
- Tree-structured Parzen Estimator optimization.
- CMA-ES.
- Multiobjective optimization.
- Hyperband.

## Search Spaces

Model-specific search spaces define supported hyperparameters and their candidate values.

Continuous search spaces are provided for compatible optimization algorithms.

Resource-based optimization is restricted to classifiers exposing an appropriate computational
resource parameter.

## Leakage Prevention

Hyperparameter optimization uses internal cross-validation restricted to the outer training
partition.

Internal validation respects the relevant grouping or temporal constraints of the experimental
protocol.

The validation partition is used for operating-threshold selection.

The test partition is excluded from hyperparameter optimization.

## Optimization Objectives

The benchmark supports F1-score, F2-score, balanced accuracy, ROC-AUC, average precision and
Matthews correlation coefficient.

Multiobjective optimization additionally considers candidate evaluation time.

## Computational Efficiency

Each experiment records the number of evaluated candidates, optimization duration, final training
time, memory consumption and predictive performance.

Search budgets and resource allocation strategies are recorded explicitly.

## Reproducibility

Optimization configurations are incorporated into experiment fingerprints.

Completed experiments can be reused through the persistent SQLite registry.

Candidate search histories are stored separately from final model evaluation metrics.

## Evaluation

Optimized configurations are compared against corresponding baseline models under matching
experimental conditions.

Configuration selection is based on validation results.

Final scientific claims require independent reserved test evaluation.

## Limitations

Exhaustive search may incur substantial computational costs.

Different optimization strategies may explore different search spaces or consume different
computational resources.

Experiment-level recovery does not preserve interrupted internal optimization studies.

Optimization timeouts do not constitute hard process-level execution limits.

Sequential feature selection combined with nested optimization requires a dedicated implementation.

## References

Scikit-learn — Tuning the hyper-parameters of an estimator.

https://scikit-learn.org/stable/modules/grid_search.html

Optuna — Samplers and optimization algorithms.

https://optuna.readthedocs.io/en/stable/reference/samplers/
