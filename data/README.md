# Datasets — ML-PUD

## 1. Overview

This directory contains the datasets used in the **ML-PUD — Phishing URL Detection** research project.

The main objective is to establish a standardized and reproducible data pipeline for comparing Classical Machine Learning, Deep Learning, Large Language Models (LLMs) and Retrieval-Augmented Generation (RAG) approaches to phishing detection.

Multiple public datasets are considered to evaluate model performance, scalability, cross-dataset generalization and robustness against evolving phishing techniques.

## 2. Directory Structure

```text
data/
├── README.md
├── raw/
│   ├── hannousse/
│   │   ├── dataset_B_05_2020.csv
│   │   └── manifest.json
│   ├── phiusiil/
│   │   ├── PhiUSIIL_Phishing_URL_Dataset.csv
│   │   └── manifest.json
│   ├── legitphish/
│   ├── compphish/
│   └── phreshphish/
├── interim/
│   ├── hannousse/
│   ├── phiusiil/
│   ├── legitphish/
│   ├── compphish/
│   └── phreshphish/
└── processed/
    ├── hannousse/
    ├── phiusiil/
    ├── legitphish/
    ├── compphish/
    ├── phreshphish/
    └── combined/
```

The directory structure separates original data from standardized records and extracted features.

| Directory | Description |
|---|---|
| `raw/` | Original datasets downloaded from public repositories. |
| `interim/` | Cleaned and standardized URL records. |
| `processed/` | Extracted feature matrices ready for experimentation. |
| `processed/combined/` | Combined datasets for cross-dataset experiments. |
| `manifest.json` | Dataset metadata, provenance and integrity information. |

Directories associated with future datasets will be created when their acquisition modules are implemented.

## 3. Dataset Overview

| Dataset | Release | Samples | Available information | Status |
|---|---:|---:|---|---|
| Hannousse–Yahiouche | 2021 | 11,430 | URL and 87 features | Configured |
| PhiUSIIL | 2023–2024 | 235,795 | URL and lexical/HTML features | Configured |
| LegitPhish | 2025 | ~101,200 | URL and lexical features | Planned |
| CompPhish | 2026, V4 | 15,358 | URL, HTML and 70 features | Planned |
| PhreshPhish | 2025–2026 | Version-dependent | URL, HTML and benchmark partitions | Planned |

Dataset sizes refer to the published source versions and may differ from the final number of samples after cleaning and deduplication.

## 4. Dataset Description

### 4.1. Hannousse–Yahiouche

**Dataset:** Web page phishing detection.

**Authors:** Abdelhakim Hannousse and Salima Yahiouche.

**Collection date:** May 2020.

**Version:** 3 (2021).

**Repository:** Mendeley Data.

**License:** CC BY 4.0.

This dataset was designed to provide a reproducible benchmark for website phishing detection. It contains a balanced collection of legitimate and phishing URLs together with precomputed lexical, content-based and external features.

| Class | Samples |
|---|---:|
| Legitimate | 5,715 |
| Phishing | 5,715 |
| Total | 11,430 |

The original dataset provides 87 extracted features:

| Feature category | Features |
|---|---:|
| URL-based | 56 |
| Content-based | 24 |
| External services | 7 |
| Total | 87 |

**Purpose in ML-PUD:**

- Reproduce previous academic experiments.
- Validate the common feature extraction pipeline.
- Compare original and newly extracted features.
- Establish baseline Machine Learning performance.

**Original file:** `dataset_B_05_2020.csv`

**Official SHA-256:**

```text
21093e2902e5441c86a6daf95e86e7c332046e477fdf109a579d7bd81e586d6c
```

**Resources:**

- [Dataset — Mendeley Data V3](https://data.mendeley.com/datasets/c2gw7fy2j4/3)
- [Dataset DOI](https://doi.org/10.17632/c2gw7fy2j4.3)
- [Associated research paper](https://doi.org/10.1016/j.engappai.2021.104347)

### 4.2. PhiUSIIL

**Dataset:** PhiUSIIL Phishing URL Dataset.

**Authors:** Arvind Prasad and Shalini Chandra.

**Year:** 2023–2024.

**Repository:** UCI Machine Learning Repository.

**Dataset ID:** 967.

**License:** CC BY 4.0.

PhiUSIIL is a large-scale phishing detection dataset that combines URL characteristics, similarity-based indicators and features obtained from HTML source code.

| Class | Samples |
|---|---:|
| Legitimate | 134,850 |
| Phishing | 100,945 |
| Total | 235,795 |

The dataset includes URL structure, domain information, character statistics and website content indicators.

**Purpose in ML-PUD:**

- Evaluate feature extraction scalability.
- Train Machine Learning models using larger datasets.
- Evaluate cross-dataset generalization.
- Investigate feature leakage and dataset-specific biases.
- Compare URL-only and richer feature representations.

**Original file:** `PhiUSIIL_Phishing_URL_Dataset.csv`

**Resources:**

- [Dataset — UCI Repository](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset)
- [Dataset — Mendeley Data V2](https://doi.org/10.17632/shwpxscxy2.2)
- [Associated research paper](https://doi.org/10.1016/j.cose.2023.103545)

### 4.3. LegitPhish

**Dataset:** LegitPhish Dataset.

**Year:** 2025.

**Repository:** Mendeley Data.

LegitPhish provides approximately 101,200 labelled URLs for research on phishing detection. It includes lexical and structural indicators describing URL length, character distributions, entropy and other URL properties.

Its URL-oriented representation makes it particularly suitable for evaluating lightweight phishing detection systems without accessing website content.

**Purpose in ML-PUD:**

- Validate the standardized feature extractor.
- Evaluate models against an independent dataset.
- Compare lexical and statistical features.
- Investigate generalization across different data sources.
- Evaluate recent phishing patterns.

**Resources:**

- [Dataset — Mendeley Data](https://doi.org/10.17632/hx4m73v2sf.1)
- [Associated research paper](https://doi.org/10.1016/j.dib.2025.111972)

### 4.4. CompPhish

**Dataset:** CompPhish.

**Author:** Richa Goenka.

**Version:** 4 (2026).

**Collection period:** September 2024 – August 2025.

**Repository:** Mendeley Data.

CompPhish provides labelled phishing and legitimate URLs, archived HTML source code and precomputed feature vectors.

The dataset contains 15,358 samples and 70 extracted features. Its inclusion of archived HTML enables research beyond traditional URL-only classification.

**Purpose in ML-PUD:**

- Evaluate more recent phishing samples.
- Compare URL-only and HTML-based detection.
- Investigate contextual phishing characteristics.
- Develop LLM-based website analysis.
- Evaluate retrieval-augmented and multimodal approaches.

**Resources:**

- [Dataset — Mendeley Data V4](https://doi.org/10.17632/fmbs4kp9wz.4)
- [Associated research paper](https://www.sciencedirect.com/science/article/pii/S2352340926007663)

### 4.5. PhreshPhish

**Dataset:** PhreshPhish: A Real-World, High-Quality, Large-Scale Phishing Website Dataset and Benchmark.

**Initial publication:** 2025.

**Repository:** Hugging Face.

PhreshPhish is a large-scale benchmark containing labelled URL and HTML pairs. It was designed to address limitations in previous phishing datasets and provide more realistic evaluation conditions.

The dataset includes predefined benchmark partitions and supports evaluation under different phishing prevalence scenarios.

The exact number of samples depends on the selected dataset release and benchmark configuration.

**Purpose in ML-PUD:**

- Evaluate cross-dataset generalization.
- Investigate temporal distribution shifts.
- Evaluate classifiers under realistic class imbalance.
- Analyse false positive rates at scale.
- Evaluate Transformers and Large Language Models.
- Extend URL-only detection with contextual and retrieval-based methods.

**Resources:**

- [Dataset — Hugging Face](https://huggingface.co/datasets/phreshphish/phreshphish)
- [Associated research paper — arXiv](https://arxiv.org/abs/2507.10854)

## 5. Dataset Acquisition

Dataset acquisition is managed through a centralized configuration file:

```text
configs/datasets.json
```

The acquisition module is responsible for:

- Downloading datasets from configured repositories.
- Supporting verified alternative download sources.
- Importing locally downloaded files.
- Validating file integrity using SHA-256.
- Checking expected columns and record counts.
- Validating the original class distribution.
- Generating dataset manifests.

### Download all configured datasets

```bash
python scripts/download_datasets.py --dataset all
```

### Download Hannousse–Yahiouche

```bash
python scripts/download_datasets.py --dataset hannousse
```

### Download PhiUSIIL

```bash
python scripts/download_datasets.py --dataset phiusiil
```

### Import a local dataset

```bash
python scripts/download_datasets.py \
    --dataset hannousse \
    --local /path/to/dataset_B_05_2020.csv
```

### Inspect downloaded datasets

```bash
python scripts/inspect_datasets.py
```

Only datasets registered in the current configuration can be downloaded automatically.

## 6. Data Standardization

Public phishing datasets use different column names, label conventions and feature extraction methodologies.

ML-PUD defines a common representation to ensure compatibility across datasets.

### 6.1. Label Standardization

| Dataset | Original legitimate label | Original phishing label |
|---|---|---|
| Hannousse–Yahiouche | `legitimate` | `phishing` |
| PhiUSIIL | `1` | `0` |
| LegitPhish | `1` | `0` |
| CompPhish | `0` | `1` |
| PhreshPhish | Release-specific | Release-specific |
| **ML-PUD Standard** | **0** | **1** |

Original labels are preserved in raw datasets. Label conversion is performed during standardization.

The label mapping of every new dataset must be verified before its integration.

### 6.2. Proposed Common Data Schema

| Field | Type | Description |
|---|---|---|
| `sample_id` | String | Reproducible sample identifier. |
| `url_raw` | String | Original URL. |
| `url_normalized` | String | Normalized URL representation. |
| `label` | Integer | 0 = legitimate, 1 = phishing. |
| `source` | String | Original dataset identifier. |
| `source_version` | String | Dataset version. |
| `hostname` | String | Extracted hostname. |
| `registered_domain` | String | Registrable domain obtained using the Public Suffix List. |
| `collected_at` | Datetime | Collection timestamp, when available. |

Missing collection timestamps must remain unknown rather than being replaced with acquisition dates.

## 7. Feature Extraction

Different datasets may provide features with similar names but different computational definitions.

To avoid inconsistencies, ML-PUD will implement a common feature extraction pipeline directly from the original URLs.

The proposed URL-only feature standard includes:

| Feature family | Examples |
|---|---|
| Length-based | URL, hostname, path and query length. |
| Structural | IP address, port, subdomains and protocol. |
| Character-based | Digits, dots, hyphens and special characters. |
| Statistical | Character ratios and Shannon entropy. |
| Token-based | Hostname tokens, path tokens and sensitive words. |
| Text representations | Character n-grams, TF-IDF and embeddings. |

Additional feature families may be incorporated in later experiments:

- HTML and website content.
- DNS and RDAP information.
- Domain reputation.
- Threat intelligence.
- Brand and domain knowledge.
- Contextual embeddings.

URL-only, HTML-based and external features will be evaluated separately to maintain fair comparisons between detection techniques.

## 8. Data Processing Pipeline

```mermaid
flowchart TD
    A[Public Dataset Repositories] --> B[Dataset Acquisition]
    B --> C[Integrity Validation]
    C --> D[Raw Data]
    D --> E[Data Standardization]
    E --> F[Duplicate and Conflict Analysis]
    F --> G[Interim Data]
    G --> H[Common Feature Extraction]
    H --> I[Processed Data]
    I --> J[Dataset Partitioning]
    J --> K[Machine Learning]
    J --> L[Deep Learning]
    J --> M[LLM and RAG]
    K --> N[Experimental Evaluation]
    L --> N
    M --> N
```

## 9. Experimental Data Management

To ensure reproducibility and reduce data leakage, the following principles will be applied:

- Preserve original datasets without modifications.
- Record dataset versions and acquisition sources.
- Verify dataset integrity using reference hashes when available.
- Identify duplicate URLs and conflicting labels.
- Detect overlapping URLs and domains across datasets.
- Compare random, domain-based and temporal partitions.
- Fit normalization and vectorization methods exclusively on training data.
- Preserve official benchmark partitions when applicable.
- Prevent test samples from entering RAG retrieval databases.
- Evaluate models using consistent experimental metrics.

Precomputed features will not be combined directly unless their definitions and generation methods have been verified.

## 10. Security Considerations

Phishing datasets may contain URLs associated with malicious websites.

All URLs must be treated as untrusted text.

The URL feature extraction pipeline must not:

- Visit suspicious websites.
- Execute JavaScript.
- Submit credentials.
- Follow redirects automatically.
- Download content from URLs contained in datasets.

HTML-based experiments must use archived content or explicitly controlled analysis environments.

## 11. Git and Dataset Storage

Large dataset files are excluded from Git to avoid unnecessary repository growth.

The repository tracks:

- Dataset configurations.
- Acquisition scripts.
- Processing scripts.
- Dataset manifests.
- Feature definitions.
- Documentation.
- Selected experimental reports.

Raw datasets, intermediate records and generated feature matrices can be reproduced locally using the project scripts.

Each dataset retains its original licensing and attribution requirements.

## 12. Bibliography

### Dataset References

[1] A. Hannousse and S. Yahiouche, “Web page phishing detection,” Mendeley Data, V3, 2021.

DOI: https://doi.org/10.17632/c2gw7fy2j4.3

[2] A. Hannousse and S. Yahiouche, “Towards benchmark datasets for machine learning based website phishing detection: An experimental study,” Engineering Applications of Artificial Intelligence, vol. 104, Art. 104347, 2021.

DOI: https://doi.org/10.1016/j.engappai.2021.104347

[3] A. Prasad and S. Chandra, “PhiUSIIL: A diverse security profile empowered phishing URL detection framework based on similarity index and incremental learning,” Computers & Security, Art. 103545, 2024.

DOI: https://doi.org/10.1016/j.cose.2023.103545

[4] “LegitPhish: A large-scale annotated dataset for URL-based phishing detection,” Data in Brief, 2025.

DOI: https://doi.org/10.1016/j.dib.2025.111972

[5] R. Goenka, “CompPhish,” Mendeley Data, V4, 2026.

DOI: https://doi.org/10.17632/fmbs4kp9wz.4

[6] “PhreshPhish: A Real-World, High-Quality, Large-Scale Phishing Website Dataset and Benchmark,” arXiv:2507.10854, 2025.

URL: https://arxiv.org/abs/2507.10854

### Feature Engineering and Detection References

[7] J. Ma, L. K. Saul, S. Savage, and G. M. Voelker, “Beyond blacklists: Learning to detect malicious web sites from suspicious URLs,” Proceedings of the 15th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, pp. 1245–1254, 2009.

URL: https://cseweb.ucsd.edu/~savage/papers/KDD09.pdf

[8] D. Sahoo, C. Liu, and S. C. H. Hoi, “Malicious URL Detection using Machine Learning: A Survey,” arXiv:1701.07179, 2017–2019.

URL: https://arxiv.org/abs/1701.07179

[9] H. Le, Q. Pham, D. Sahoo, and S. C. H. Hoi, “URLNet: Learning a URL Representation with Deep Learning for Malicious URL Detection,” arXiv:1802.03162, 2018.

URL: https://arxiv.org/abs/1802.03162

[10] Mozilla Foundation, “Public Suffix List.”

URL: https://publicsuffix.org/

---

**Project:** ML-PUD — Phishing URL Detection

**Academic context:** MWR — University of Vigo

**Current development phase:** Dataset Acquisition and Standardization.