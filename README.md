# ML-PUD  Phishing URL Detection

## Overview

ML-PUD is a research-oriented project focused on phishing URL detection using Machine Learning, Deep Learning, Large Language Models and Retrieval-Augmented Generation.

The main objective is to develop a reproducible experimental framework for comparing different phishing detection techniques across multiple public datasets.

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

| Dataset | Year | Samples | Status |
|---|---:|---:|---|
| Hannousse-Yahiouche | 2020 | 11,430 | Planned |
| PhiUSIIL | 2024 | 235,795 | Planned |
| LegitPhish | 2025 | ~101,200 | Planned |
| PhreshPhish | 2025 | Version-dependent | Planned |
| CompPhish | 2026 | 15,358 | Planned |

## Installation

The project uses Python and an isolated virtual environment.

## Documentation

- [01 — Environment setup](docs/01_setup.md)
- [02 — Dataset acquisition](docs/02_datasets.md)
- [03 — Data standardization](docs/03_standardization.md)
- [04 — Feature engineering](docs/04_feature_engineering.md)
- [Scientific references](docs/references.md)

## Security considerations

URLs are treated as untrusted text. The feature extraction pipeline does not visit, execute or interact with potentially malicious websites.

## Academic context

This project is developed as part of the MWR course at the University of Vigo.

## Project status

Under development — Phase 1: dataset acquisition and feature engineering.