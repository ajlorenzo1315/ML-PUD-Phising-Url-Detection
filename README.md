# ML-PUD Phishing URL Detection

## Overview

ML-PUD is a research-oriented project focused on phishing URL detection using Machine Learning, Deep
Learning, Large Language Models and Retrieval-Augmented Generation.

The main objective is to develop a reproducible experimental framework for comparing different
phishing detection techniques across multiple public datasets.

## Research objectives

- Analyse lexical and structural characteristics of phishing URLs.
- Standardize heterogeneous public datasets.
- Develop a common URL feature extraction pipeline.
- Compare classical Machine Learning and Deep Learning models.
- Evaluate LLM-based classification and retrieval-augmented approaches.
- Assess cross-dataset generalization and temporal robustness.
- Analyse detection performance, computational cost and false positive rates.

## Project methodology

1. Dataset acquisition.
2. Data standardization and validation.
3. URL feature extraction.
4. Exploratory data analysis.
5. Classical Machine Learning.
6. Deep Learning.
7. LLM and RAG-based detection.
8. Experimental evaluation.
9. Interactive demonstration.

## Datasets

| Dataset             | Year |           Samples | Status  |
| ------------------- | ---: | ----------------: | ------- |
| Hannousse-Yahiouche | 2020 |            11,430 | Planned |
| PhiUSIIL            | 2024 |           235,795 | Planned |
| LegitPhish          | 2025 |          ~101,200 | Planned |
| PhreshPhish         | 2025 | Version-dependent | Planned |
| CompPhish           | 2026 |            15,358 | Planned |

## Installation

The project uses Python and an isolated virtual environment.

## Documentation

- [01 — Environment setup](docs/01_setup.md)
- [02 — Dataset acquisition](docs/02_datasets.md)
- [03 — Data standardization](docs/03_standardization.md)
- [04 — Feature engineering](docs/04_feature_engineering.md)
- [Scientific references](docs/references.md)

## Security considerations

URLs are treated as untrusted text. The feature extraction pipeline does not visit, execute or
interact with potentially malicious websites.

## Academic context

This project is developed as part of the MWR course at the University of Vigo.

## Project status

Under development — Phase 1: dataset acquisition and feature engineering.

## Data Standardization Pipeline

ML-PUD integrates multiple public phishing URL datasets using a common data representation.

The standardization stage provides:

- Unified binary classification labels.
- Conservative URL normalization.
- Internationalized domain name support.
- Offline public suffix extraction.
- Dataset provenance tracking.
- Deterministic SHA-256 URL identifiers.
- Original partition preservation.
- Duplicate and conflicting label detection.
- Cross-dataset overlap analysis.
- Domain-aware data leakage prevention.

### Run standardization

```bash
python scripts/standardize_datasets.py --dataset all
```

### Run the global dataset audit

```bash
python scripts/audit_datasets.py
```

### Run unit tests

```bash
python -m pytest tests/ -v
```

All URL processing is performed locally without accessing potentially malicious websites.

See [Data Standardization](docs/03_standardization.md) for additional methodological details.

## Universal URL Feature Engineering

ML-PUD implements a dataset-independent feature extraction pipeline containing 38 numerical URL
features.

The URL-v1 feature schema includes length, structural, statistical, lexical and character frequency
indicators.

The same feature extractor is designed to be reused during training, evaluation and production
inference.

### Generate feature matrices

```bash
python scripts/extract_features.py --dataset all
```

### Inspect feature quality

```bash
python scripts/inspect_features.py --dataset all
```

### Run automated tests

```bash
python -m pytest tests/ -v
```

Feature matrices are stored under `data/processed/url_v1/`, while statistical reports and integrity
manifests are stored under `results/features/url_v1/`.

See [Universal Feature Engineering](docs/04_feature_engineering.md) for additional information.

## Classical Machine Learning Benchmark

ML-PUD provides a configurable classical machine learning benchmark consisting of sixteen
classification configurations, including a dummy baseline.

The benchmark supports eighteen experimental splitting strategies and records predictive
performance, false-positive rates, false-negative rates, training time, inference latency and model
size.

### Train an individual model

```bash
python scripts/train_ml.py \
    --experiment EXPERIMENT_ID \
    --model M01
```

### Run a comparative benchmark

```bash
python scripts/benchmark_ml.py \
    --dataset hannousse \
    --strategies S01 S02 S06 \
    --profile baseline
```

### Compare model results

```bash
python scripts/compare_models.py
```

Results are stored under `results/ml/`.

Trained models are stored locally under `models/classical/`.

See [Classical Machine Learning Benchmark](docs/06_classical_machine_learning.md) for additional
information.

## Learning Curves and Scalability

ML-PUD investigates the relationship between available training data, predictive performance and
computational efficiency.

The learning curve framework supports:

- Fractional training budgets.
- Absolute training budgets.
- Reproducible nested training subsets.
- Class-aware sampling.
- Experimental sampling policy comparison.
- Fixed validation and test partitions.

Learning curve configurations are defined in:

    configs/learning_curves.json

### Run sampling tests

    python -m pytest tests/test_learning_sampling.py -v

### Documentation

See [Learning Curves and Scalability Benchmark](docs/10_learning_curves.md) for methodological
details.

The initial sampling implementation is available. Full benchmark integration and additional sampling
policies are under development.

### Advanced Sampling Policies

ML-PUD provides fourteen training sampling policies to investigate the influence of sample selection
on phishing URL detection performance.

| ID  | Sampling policy         |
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

Sampling configurations are defined in:

    configs/sampling.json

### Inspect Training Sampling Policies

Sampling policies can be inspected independently before training machine learning models.

    python scripts/inspect_sampling.py \
        --train-parquet PATH_TO_TRAIN.parquet \
        --learning all \
        --sampling all \
        --seeds 42

### Sampling Diagnostics

The inspection framework generates reports containing:

- Effective training size.
- Class distribution.
- Class imbalance.
- Domain diversity.
- Source representation.
- Temporal coverage.
- Distribution differences.
- Sampling execution time.

### Learning Framework Tests

    python -m pytest \
        tests/test_learning_sampling.py \
        tests/test_sampling_policies.py \
        -v

### Documentation

- [Learning Curves](docs/10_learning_curves.md)
- [Advanced Sampling Policies](docs/10_02_sampling_policies.md)

The sampling framework does not access potentially malicious URLs or modify validation and test
partitions.

Full classifier benchmark integration is under development.
