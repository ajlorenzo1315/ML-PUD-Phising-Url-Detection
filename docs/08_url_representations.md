# 08 — URL Representation Benchmark

## Research Objective

This stage investigates the impact of URL representation on phishing detection performance, domain
generalization and computational efficiency.

Handcrafted features are compared with automatically extracted lexical representations.

## Representation Families

The benchmark includes twenty representation methods covering:

- Handcrafted URL-v1 features.
- Character frequencies.
- Binary character occurrences.
- Character and token n-grams.
- TF-IDF representations.
- Feature hashing.
- Truncated SVD projections.
- Hybrid numeric and textual representations.

## Experimental Variables

The benchmark supports multiple vocabulary sizes, hashing dimensions and SVD component counts.

These parameters are evaluated across classification algorithms, dataset sources, splitting
strategies and cleaning policies.

## Data Leakage Prevention

Vocabulary learning, IDF weighting, scaling and dimensionality reduction are fitted exclusively on
training samples.

All fitted transformations are incorporated into the classification pipeline.

Original URLs are retrieved through their standardized sample identifiers.

Dataset provenance, sample identifiers and classification labels are excluded from the predictive
representation.

## Computational Efficiency

Sparse matrices are used where appropriate to reduce memory consumption.

Dense conversion is restricted by a configurable memory safeguard.

Representation dimensionality, observed memory consumption, training time and inference latency are
recorded.

## Evaluation

Representations are compared using predictive performance, false-positive rates, generalization to
unseen domains and computational resource measurements.

Configuration selection is based on validation results.

Final performance claims require independent reserved test evaluation.

## Reproducibility

Representation parameters and standardized URL file hashes are incorporated into experiment
fingerprints.

The existing SQLite execution registry provides experiment-level resume and failure tracking.

## Security

URL representations are extracted locally from stored strings.

No live network requests or visits to potentially malicious URLs are required.

## Limitations

Lexical representations may memorize domain names, brands or campaign-specific patterns.

Hashing introduces potential feature collisions.

SVD can discard discriminative information.

High-dimensional representations may be incompatible with the resource requirements of particular
classifiers.

Inference measurements for hybrid representations exclude the initial computation of handcrafted URL
features.

## Execution

```bash
python scripts/benchmark_representations.py --dataset all --cleaning all --model-profile all --representation-profile all --allow-subsampling

python scripts/compare_representations.py
```
