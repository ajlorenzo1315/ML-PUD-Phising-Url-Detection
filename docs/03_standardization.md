# 03 — Data Standardization

## Objective

The objective of this stage is to transform heterogeneous phishing detection datasets into a unified
representation suitable for reproducible machine learning experiments.

The standardization pipeline is independent of the original feature extraction methodologies and
classification algorithms.

## ML-PUD Data Schema v1.0

All accepted samples contain a common set of attributes describing the original URL, normalized URL,
binary classification label, dataset provenance, original partition, hostname, registered domain and
collection date when available.

The standardized classification convention is:

- 0: Legitimate URL.
- 1: Phishing URL.

Original labels are preserved for traceability.

## URL Normalization

URL normalization is deliberately conservative.

The scheme and hostname are normalized, and internationalized hostnames are converted into their
ASCII representation using IDNA.

Potentially relevant URL components are preserved, including:

- Path capitalization.
- Query parameters.
- Fragments.
- Explicit ports.
- User information.
- Special characters.
- Missing protocol information.

The original URL is preserved to support subsequent lexical feature extraction.

## Offline Processing

The standardization pipeline does not visit URLs, perform DNS queries or retrieve website content.

Domain extraction relies on the bundled Public Suffix List provided by a version-controlled Python
dependency. Remote suffix-list retrieval is disabled.

Private suffixes are included to improve the grouping of independently controlled hosted websites.

## Dataset Provenance

Each sample contains its original dataset identifier, version, row position and official partition
when available.

A deterministic SHA-256 identifier is generated for every normalized URL.

A separate sample identifier preserves the distinction between identical URLs originating from
different datasets.

## Data Quality Assessment

The pipeline generates reports containing:

- Original sample counts.
- Accepted and rejected sample counts.
- Class distributions.
- Duplicate URL counts.
- Unique domain counts.
- Rejection reasons.
- Cross-dataset URL overlap.
- Cross-dataset domain overlap.
- Conflicting classification labels.

Duplicate samples are retained during standardization for subsequent auditing.

Conflicting labels are identified without automatically assuming that either source is incorrect.

## Data Leakage Prevention

Registered domains are extracted to support domain-aware training and evaluation.

Official dataset partitions are preserved.

Cross-dataset overlap is measured before constructing experimental training, validation and test
sets.

The original test partitions are not arbitrarily modified during standardization.

## Storage Format

Original datasets remain unchanged under `data/raw/`.

Standardized and rejected samples are stored using Apache Parquet under `data/interim/`.

Quality reports are stored under `results/standardization/`.

## Execution

```bash
python -m pytest tests/test_url_utils.py -v

python scripts/standardize_datasets.py --dataset all

python scripts/audit_datasets.py
```

## Next Stage

The next stage introduces the ML-PUD URL Feature Schema v1.0, a unified feature extraction
methodology applied consistently to every standardized dataset.

## URL Normalization

**File:** [`src/phishing/url_utils.py`](src/phishing/url_utils.py)

### Objective

One of the most important aspects of this research is to prevent the loss of potentially relevant
information during the URL normalization process that could contribute to phishing detection.

The purpose of normalization is to reduce inconsistencies in URL representation while preserving
meaningful features that may be useful for machine learning models.

### Normalization Criteria

| Component          | Normalization Strategy                       |
| ------------------ | -------------------------------------------- |
| Protocol (scheme)  | Convert to lowercase.                        |
| Hostname           | Convert to lowercase.                        |
| Port               | Preserve the original value.                 |
| Path               | Preserve uppercase and lowercase characters. |
| Query parameters   | Preserve the original content.               |
| Fragment           | Preserve the original content.               |
| Special characters | Preserve the original representation.        |
| Original URL       | Store without modifications.                 |

### Normalization Example

The following example illustrates the normalization process using a fictional URL.

**Original URL:**

```text
HTTPS://Login.Account.Example.COM/Verify?id=123
```

**Normalized URL:**

```text
https://login.account.example.com/Verify?id=123
```

<p align="center">
  <img
    src="images/ejemplo_url_estandarizacion.svg"
    alt="URL normalization process"
    width="850"
  />
</p>

<p align="center">
  <em>Figure 1. Example of the URL normalization process.</em>
</p>

### Design Rationale

An overly aggressive normalization strategy could remove relevant indicators for identifying
malicious URLs, including:

- URL length.
- Number of subdomains.
- Presence of explicit ports.
- Special characters.
- Percent-encoded characters.
- Path complexity.
- Number and content of query parameters.
- Uppercase and lowercase characters in case-sensitive components.
- Structural and lexical patterns.

For this reason, a conservative normalization strategy is adopted, preserving both the original URL
and its normalized representation.

This approach supports subsequent lexical and structural feature extraction while minimizing
unnecessary information loss.

### Expected Benefits

- Improved consistency across heterogeneous datasets.
- Preservation of potentially discriminative phishing indicators.
- Reliable lexical and structural feature extraction.
- Improved data preprocessing reproducibility.
- Reduced risk of introducing normalization-related bias.
- Consistent URL representation across machine learning experiments.

> **Design principle:** Normalize URL representations without removing potentially discriminative
> information for phishing detection.
