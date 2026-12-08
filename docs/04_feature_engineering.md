# 04 — Universal URL Feature Engineering

## Objective

The objective of this stage is to establish a consistent URL feature representation across
heterogeneous public phishing detection datasets.

Instead of directly combining the original feature matrices, ML-PUD independently extracts a common
set of features from the original URLs.

This approach enables controlled comparisons across datasets and classification algorithms.

## ML-PUD URL Feature Schema v1.0

The proposed feature schema contains 38 numerical features organized into five categories:

| Category                     | Number of features |
| ---------------------------- | -----------------: |
| Length features              |                  6 |
| Structural features          |                 11 |
| Statistical features         |                  4 |
| Lexical features             |                  6 |
| Character frequency features |                 11 |
| Total                        |                 38 |

## Feature Extraction Methodology

URL-level length, character frequency, digit ratio and entropy features are calculated from the
original URL after removing surrounding whitespace.

Hostname-level features are calculated from the normalized hostname.

Structural components are extracted using Python's URL parsing utilities.

Domain and public suffix information is obtained using an offline Public Suffix List.

Missing protocol information is explicitly preserved.

## Statistical Features

Shannon entropy is used to quantify character diversity within URLs and hostnames.

Digit ratios measure the relative frequency of ASCII numerical characters.

Empty components return zero for entropy and digit ratio calculations.

## Lexical Features

Lexical features are extracted using deterministic ASCII alphanumeric tokenization.

A predefined set of phishing-related terms is stored as a version-controlled research resource.

The keyword list is fixed independently of the experimental test labels.

URL shortening services are identified through a predefined hostname list.

These features represent statistical indicators rather than definitive evidence of malicious
activity.

## Mathematical Foundations of Feature Extraction

The feature extraction process transforms raw URLs into numerical representations that can be
processed by machine learning algorithms.

The selected features aim to capture lexical, statistical, and structural patterns that may help
distinguish legitimate URLs from phishing URLs.

### URL Length and Structure

Phishing URLs may use long paths, multiple subdomains, or additional query parameters to obscure
their actual destination or imitate legitimate websites.

The structural analysis considers the following URL components:

| Feature                 | Description                                 |
| ----------------------- | ------------------------------------------- |
| URL length              | Total number of characters in the URL.      |
| Hostname length         | Number of characters in the hostname.       |
| Path length             | Number of characters in the URL path.       |
| Query length            | Number of characters in the query string.   |
| Subdomain count         | Number of subdomains.                       |
| Dot count               | Number of occurrences of the `.` character. |
| Hyphen count            | Number of occurrences of the `-` character. |
| Parameter count         | Number of query parameters.                 |
| Special character count | Number of characters classified as special. |

The length of a string $s$ is formally defined as:

$$
L(s) = |s|
$$

The number of occurrences of a specific character $c$ is defined as:

$$
N_c(s) = \sum_{i=1}^{|s|} \mathbb{1}(s_i = c)
$$

Where:

- $s$ represents the input string.
- $|s|$ represents the total length of the string.
- $s_i$ represents the character at position $i$.
- $\mathbb{1}$ represents the indicator function.

<p align="center">
  <img
    src="images/ejemplo_sintetico_analisis_estructural.svg"
    alt="Synthetic example of URL structural analysis"
    width="850"
  />
</p>

<p align="center">
  <em>Figure 2. Synthetic example of URL structural analysis.</em>
</p>

> These properties are statistical indicators rather than independent evidence of phishing activity.

### Digit Ratio

The digit ratio measures the proportion of numerical characters within a given string.

It is mathematically defined as:

$$
R_d(s) =
\frac{
    \sum_{i=1}^{|s|} \mathbb{1}(s_i \in \{0,1,\ldots,9\})
}{
    |s|
}
$$

To prevent division by zero, an empty string returns a value of zero:

$$
R_d(s) =
\begin{cases}
\frac{N_d(s)}{|s|}, & |s| > 0 \\
0, & |s| = 0
\end{cases}
$$

Where:

- $s$ represents the input string.
- $N_d(s)$ represents the total number of digits.
- $|s|$ represents the total number of characters.
- $R_d(s)$ represents the digit ratio.

The resulting value belongs to the interval:

$$
0 \leq R_d(s) \leq 1
$$

#### Example

| String         | Length | Digits | Digit Ratio |
| -------------- | -----: | -----: | ----------: |
| `example.com`  |     11 |      0 |      0.0000 |
| `login123.com` |     12 |      3 |      0.2500 |
| `123456.com`   |     10 |      6 |      0.6000 |
| `123456789`    |      9 |      9 |      1.0000 |
| Empty string   |      0 |      0 |      0.0000 |

For example, a hostname containing randomly generated numerical sequences may exhibit a higher digit
ratio than a conventional domain name.

However, numerical characters can also appear in legitimate URLs. Therefore, this feature should be
evaluated together with other indicators.

### Shannon Entropy

Shannon entropy measures the uncertainty associated with the empirical distribution of characters
within a string.

It is particularly useful for identifying strings containing random-looking character sequences,
identifiers, encoded values, or automatically generated domain names.

Shannon entropy is mathematically defined as:

$$
H(s) = -\sum_{c \in A} p(c)\log_2 p(c)
$$

The relative frequency of each character is calculated as:

$$
p(c) = \frac{N_c(s)}{|s|}
$$

Where:

- $A$ represents the set of distinct characters in the string.
- $N_c(s)$ represents the number of occurrences of character $c$.
- $p(c)$ represents the relative frequency of character $c$.
- $|s|$ represents the total length of the string.
- $H(s)$ represents the Shannon entropy, expressed in bits.

For an empty string:

$$
H(\varnothing) = 0
$$

The maximum entropy for a non-empty string with a given set of distinct characters is achieved when
all characters have the same frequency:

$$
H_{\max}(s) = \log_2 |A|
$$

Therefore:

$$
0 \leq H(s) \leq \log_2 |A|
$$

#### Shannon Entropy Calculation Example

Consider the following synthetic string:

```text
abc123xyz
```

The string contains nine characters, all of which are unique.

| Character | Frequency | Probability |
| --------- | --------: | ----------: |
| `a`       |         1 |         1/9 |
| `b`       |         1 |         1/9 |
| `c`       |         1 |         1/9 |
| `1`       |         1 |         1/9 |
| `2`       |         1 |         1/9 |
| `3`       |         1 |         1/9 |
| `x`       |         1 |         1/9 |
| `y`       |         1 |         1/9 |
| `z`       |         1 |         1/9 |

Applying the Shannon entropy formula:

$$
H(s) =
-9 \left(
\frac{1}{9}\log_2\frac{1}{9}
\right)
$$

$$
H(s) = \log_2 9
$$

$$
\boxed{H(s) \approx 3.170\ \text{bits}}
$$

#### Entropy Comparison

| Input String  | Length | Unique Characters | Entropy (bits) |
| ------------- | -----: | ----------------: | -------------: |
| `aaaaaaa`     |      7 |                 1 |          0.000 |
| `abcabcabc`   |      9 |                 3 |          1.585 |
| `abc123xyz`   |      9 |                 9 |          3.170 |
| `example.com` |     11 |                 9 |          3.096 |

Strings containing repetitive characters tend to exhibit lower entropy, whereas strings with a
greater number of uniformly distributed characters tend to exhibit higher entropy.

High entropy may indicate:

- Randomly generated character sequences.
- Automatically generated domain names.
- Encoded or obfuscated URL components.
- Tracking identifiers.
- Session tokens.
- Complex query parameters.

Nevertheless, legitimate URLs may also contain high-entropy components, particularly when using
authentication tokens, content delivery networks, or dynamically generated identifiers.

> High entropy alone does not constitute evidence of phishing. It must be combined with other
> lexical, structural, and statistical features to improve classification reliability.

### Feature Extraction Design Principles

The mathematical features are designed according to the following principles:

- **Reproducibility:** Identical inputs produce identical feature values.
- **Determinism:** Feature extraction does not rely on random operations.
- **Information preservation:** Potentially relevant URL characteristics are retained.
- **Computational efficiency:** Features can be extracted from large-scale datasets with limited
  computational overhead.
- **Interpretability:** Each feature has a mathematical definition and an understandable meaning.
- **Independence from external services:** Lexical and structural features can be extracted without
  accessing the target website.
- **Dataset independence:** The same extraction methodology can be applied consistently across
  heterogeneous datasets.

These principles support the development of a reproducible and interpretable machine learning
pipeline for phishing URL detection.

## Offline and Safe Processing

Feature extraction does not require:

- Website visits.
- DNS requests.
- TLS certificate retrieval.
- External reputation services.
- WHOIS queries.
- HTML execution.

All URL processing is performed locally.

## Batch Processing

Standardized datasets are transformed into feature matrices using configurable processing batches.

Apache Parquet with Zstandard compression is used to store the resulting datasets.

Each output contains 38 predictive features and separate provenance metadata.

## Data Leakage Prevention

Classification labels, dataset names, sample identifiers and domain groups are not included in the
predictive feature schema.

No supervised feature selection or dataset-dependent vocabulary learning is performed during this
stage.

Statistical scaling, feature selection, resampling and model optimization will be restricted to the
training partitions.

## Reproducibility

The pipeline generates reports containing:

- Input and output sample counts.
- Feature schema version.
- Ordered feature names.
- Input and output SHA-256 checksums.
- Processing time.
- Feature extraction throughput.
- Output file size.

## Execution

```bash
python -m pytest tests/ -v

python scripts/extract_features.py --dataset all

python scripts/inspect_features.py --dataset all
```

## Limitations

The initial feature schema relies exclusively on lexical and structural properties.

It does not incorporate dynamic website content, historical domain reputation or contextual semantic
information.

The proposed feature set must be empirically evaluated before conclusions can be drawn about its
predictive performance.

## Next Stage

The next stage focuses on experimental data partitioning, cross-dataset contamination prevention,
exploratory analysis and machine learning benchmarking.
