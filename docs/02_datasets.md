## Mendeley Data API and integrity verification

During the implementation of the dataset acquisition module, an HTTP-style error code 400 was
returned within the JSON response when querying the Mendeley Data public API without specifying the
root folder.

The issue was resolved by including the following query parameters:

- `folder_id=root`
- `version=3`

The corrected request returned the dataset file metadata, including the download URL, file size and
official SHA-256 checksum.

### Verified dataset metadata

| Property     | Value                 |
| ------------ | --------------------- |
| Dataset ID   | c2gw7fy2j4            |
| Version      | 3                     |
| Filename     | dataset_B_05_2020.csv |
| Size         | 3,661,166 bytes       |
| Content type | text/csv              |
| Status       | COMPLETED             |

### Official SHA-256

```text
21093e2902e5441c86a6daf95e86e7c332046e477fdf109a579d7bd81e586d6c
```

The official checksum matches the checksum of the original dataset used in our previous experiments.

The acquisition pipeline verifies the file size and SHA-256 checksum before accepting the downloaded
dataset. The reference checksum is also stored in the dataset configuration to guarantee
experimental reproducibility.

The dataset is preserved without modifications in the raw data directory.

## Download fallback and dataset availability

During dataset acquisition, the Mendeley Data API successfully returned the metadata associated with
dataset version 3. However, the file download endpoint returned an HTTP 403 Forbidden response.

To improve acquisition robustness, ML-PUD implements a fallback mechanism supporting alternative
dataset mirrors.

Alternative files are accepted only when their SHA-256 checksum matches the official reference
checksum. File size, dataset structure, record count and class distribution are also validated.

The acquisition manifest distinguishes the original scientific repository from the actual download
source.

This approach improves reproducibility and availability while preserving dataset integrity.

## Extended Dataset Acquisition

### Additional datasets

ML-PUD extends its initial dataset collection with LegitPhish V2, CompPhish V4 and PhreshPhish
V1.0.1.

These datasets provide additional diversity in terms of collection dates, URL structures, class
distributions and feature extraction methodologies.

### Dataset discovery

Mendeley Data repositories are inspected using the public API before downloading their files.

The discovery module records available filenames, file sizes, identifiers and official SHA-256
checksums.

```bash
python scripts/discover_datasets.py --dataset all
```

Dataset metadata is stored in `results/datasets/`.

### LegitPhish

LegitPhish provides 101,219 reported records and lexical URL characteristics.

The published class distribution accounts for 101,218 labelled samples. Consequently, the
acquisition module supports recording one unlabelled sample without modifying the original dataset.

Original labels:

- 0: Phishing.
- 1: Legitimate.

Reference: https://doi.org/10.17632/hx4m73v2sf.2

### CompPhish

CompPhish V4 contains 15,358 URL and HTML pairs, including 7,204 phishing and 8,154 legitimate
samples.

The dataset provides 70 extracted features together with documentation describing their computation.

Original labels:

- 0: Legitimate.
- 1: Phishing.

Reference: https://doi.org/10.17632/fmbs4kp9wz.4

### PhreshPhish

PhreshPhish provides a large-scale benchmark with official training and testing partitions.

To reduce computational and storage requirements, the initial acquisition module retrieves the
following columns:

- sha256
- url
- label
- date

The resulting CSV files represent derived URL metadata projections rather than complete copies of
the original dataset.

HTML content and target-brand annotations are excluded from the initial URL-only experiments.

```bash
python scripts/download_phreshphish.py --split all --limit 100
```

Full acquisition:

```bash
python scripts/download_phreshphish.py --split all --full
```

Each acquisition records the exact Hugging Face repository revision to improve reproducibility.

The original training and testing partitions are preserved.

Development previews must not be reported as official benchmark results.

Reference: https://arxiv.org/abs/2507.10854

### Scientific limitations

Dataset feature definitions and labels must be verified before integration.

The raw acquisition process does not remove duplicated records, conflicting labels or incomplete
samples.

These operations are performed during the subsequent standardization phase and documented in
separate audit reports.

Cross-dataset comparisons must account for source-specific biases and overlapping URLs or domains.

## Cloudflare Challenge Detection

During the acquisition of public datasets from Mendeley Data, automated HTTP clients received HTTP
403 responses.

The response headers confirmed that Cloudflare was returning a browser verification challenge:

```http
HTTP/2 403
cf-mitigated: challenge
server: cloudflare
content-type: text/html; charset=UTF-8
```

Dataset metadata remained accessible through the public API, while direct file downloads were
restricted.

The ML-PUD acquisition pipeline supports the following acquisition methods:

- Official repository downloads.
- Alternative mirrors validated using official SHA-256 checksums.
- Manual downloads followed by local import.
- Detection of Cloudflare challenge responses.

All acquisition methods preserve the original dataset integrity requirements.

Manual acquisition does not modify the original dataset content and therefore remains compatible
with experimental reproducibility.

### Reference

Cloudflare, Detect a Challenge Page response.

https://developers.cloudflare.com/cloudflare-challenges/challenge-types/challenge-pages/detect-response/
