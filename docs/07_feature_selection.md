# 07 — Feature Selection and Ablation Study

## Research Objective

This stage evaluates the contribution, redundancy and generalization capabilities of the 38 URL-v1
features used by ML-PUD.

Feature selection is treated as an experimental variable alongside dataset provenance, cleaning
policy, splitting strategy and classification algorithm.

## Feature Groups

The original feature representation is divided into six non-overlapping groups:

- Length-based features.
- Structural features.
- Statistical features.
- Tokenization features.
- Phishing indicators.
- Character and delimiter frequencies.

Both group-only and leave-one-group-out experiments are conducted.

## Selection Methods

The benchmark includes statistical filters, wrapper methods, embedded selection and dimensionality
reduction techniques.

Selection methods include variance thresholding, ANOVA, mutual information, chi-square, correlation
filtering, recursive feature elimination, sequential selection, L1 regularization and tree-based
feature importance.

Dimensionality reduction methods include PCA, Truncated SVD and Linear Discriminant Analysis.

## Experimental Configurations

The benchmark defines 27 feature processing methods and 82 configurations when all supported
feature-count variants are included.

Feature-count experiments evaluate 5, 10, 15, 20, 25 and 30 variables or components.

The original 38-feature representation is retained as the baseline.

## Leakage Prevention

Feature selection and dimensionality reduction are fitted exclusively on training samples.

All fitted transformations are incorporated into the classification pipeline.

Sequential feature selection uses internal group-aware cross-validation.

External validation and testing partitions are not used to fit feature selectors.

## Evaluation

Each experimental run records:

- Selected feature names.
- Input and output dimensionality.
- Feature reduction ratio.
- Predictive performance.
- False-positive and false-negative rates.
- Training and inference time.
- Observed memory consumption.
- Serialized model size.
- Explained variance where applicable.

## Multiobjective Evaluation

Pareto analysis identifies configurations that provide competitive validation performance while
reducing feature dimensionality.

Candidate selection is based on validation results. Final performance claims require independent
reserved test evaluation.

## Reproducibility

Feature selection configurations are incorporated into the existing experiment fingerprint and
persistent SQLite execution registry.

Previously completed matching experiments can be skipped.

## Execution

```bash
python scripts/benchmark_features.py --dataset all --cleaning all --model-profile all --feature-profile all --allow-subsampling

python scripts/compare_features.py
```

## Limitations

Feature selection does not automatically reduce URL feature extraction time when the complete
representation is calculated before selection.

Wrapper methods may incur substantial computational costs.

PCA, SVD and LDA produce transformed components rather than subsets of original features.

Model-dependent feature importance may favor particular types of variables.

Different experimental protocols and software versions must be compared separately.
