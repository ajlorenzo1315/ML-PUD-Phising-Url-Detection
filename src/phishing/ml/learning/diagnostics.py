"""Diagnostic statistics for training subsets."""

from __future__ import annotations

import math

import pandas as pd


def normalized_entropy(
    values: pd.Series,
) -> float | None:
    """Calculate normalized Shannon entropy."""

    counts = values.value_counts(dropna=True)

    if counts.empty:
        return None

    if len(counts) == 1:
        return 0.0

    probabilities = counts / counts.sum()

    entropy = -sum(
        float(probability) * math.log(float(probability))
        for probability in probabilities
    )

    return entropy / math.log(len(counts))


def total_variation_distance(
    original: pd.Series,
    sampled: pd.Series,
) -> float | None:
    """Measure changes in categorical distributions."""

    original_distribution = original.value_counts(
        normalize=True,
        dropna=True,
    )

    sampled_distribution = sampled.value_counts(
        normalize=True,
        dropna=True,
    )

    if original_distribution.empty or sampled_distribution.empty:
        return None

    categories = original_distribution.index.union(sampled_distribution.index)

    original_distribution = original_distribution.reindex(
        categories,
        fill_value=0,
    )

    sampled_distribution = sampled_distribution.reindex(
        categories,
        fill_value=0,
    )

    distance = (original_distribution - sampled_distribution).abs().sum()

    return float(distance / 2)


def categorical_diagnostics(
    original: pd.DataFrame,
    subset: pd.DataFrame,
    column: str,
    prefix: str,
) -> dict:
    """Describe coverage and concentration of categories."""

    if column not in original.columns or column not in subset.columns:
        return {}

    original_values = original[column]

    subset_values = subset[column]

    original_unique = int(original_values.nunique())

    subset_unique = int(subset_values.nunique())

    frequencies = subset_values.value_counts(normalize=True)

    return {
        f"original_unique_{prefix}": (original_unique),
        f"unique_{prefix}": subset_unique,
        f"{prefix}_coverage": (
            subset_unique / original_unique if original_unique else None
        ),
        f"{prefix}_entropy": (normalized_entropy(subset_values)),
        f"{prefix}_distribution_distance": (
            total_variation_distance(
                original_values,
                subset_values,
            )
        ),
        f"{prefix}_max_share": (
            float(frequencies.iloc[0]) if not frequencies.empty else None
        ),
        f"{prefix}_missing_rate": (float(subset_values.isna().mean())),
    }


def temporal_diagnostics(
    subset: pd.DataFrame,
    date_column: str = "collection_date",
) -> dict:
    """Describe temporal coverage of a training subset."""

    if date_column not in subset.columns:
        return {}

    dates = pd.to_datetime(
        subset[date_column],
        errors="coerce",
        utc=True,
        format="mixed",
    )

    coverage = float(dates.notna().mean())

    dates = dates.dropna()

    if dates.empty:
        return {
            "timestamp_coverage": coverage,
            "oldest_timestamp": None,
            "newest_timestamp": None,
            "temporal_span_days": None,
        }

    oldest = dates.min()

    newest = dates.max()

    return {
        "timestamp_coverage": coverage,
        "oldest_timestamp": oldest.isoformat(),
        "newest_timestamp": newest.isoformat(),
        "temporal_span_days": ((newest - oldest).total_seconds() / 86400),
    }


def describe_training_subset(
    original: pd.DataFrame,
    subset: pd.DataFrame,
) -> dict:
    """Generate learning subset diagnostics."""

    if original.empty or subset.empty:
        raise ValueError("Training partitions cannot be empty")

    class_counts = (
        subset["label"]
        .value_counts()
        .reindex(
            [0, 1],
            fill_value=0,
        )
    )

    legitimate = int(class_counts.loc[0])

    phishing = int(class_counts.loc[1])

    original_phishing_rate = float(original["label"].eq(1).mean())

    sampled_phishing_rate = phishing / len(subset)

    result = {
        "train_samples": len(subset),
        "legitimate_samples": legitimate,
        "phishing_samples": phishing,
        "legitimate_rate": (legitimate / len(subset)),
        "phishing_rate": sampled_phishing_rate,
        "original_phishing_rate": (original_phishing_rate),
        "class_distribution_distance": abs(
            original_phishing_rate - sampled_phishing_rate
        ),
        "imbalance_ratio": (
            max(legitimate, phishing) / min(legitimate, phishing)
            if min(legitimate, phishing) > 0
            else None
        ),
        "class_entropy": normalized_entropy(subset["label"]),
    }

    result.update(
        categorical_diagnostics(
            original,
            subset,
            column="domain_group",
            prefix="domains",
        )
    )

    result.update(
        categorical_diagnostics(
            original,
            subset,
            column="source",
            prefix="sources",
        )
    )

    result.update(temporal_diagnostics(subset))

    if "url_hash" in subset.columns:
        unique_urls = int(subset["url_hash"].nunique())

        known_urls = int(subset["url_hash"].notna().sum())

        result["unique_urls"] = unique_urls

        result["url_duplicate_rate"] = (
            1 - unique_urls / known_urls if known_urls else None
        )

        result["url_hash_coverage"] = known_urls / len(subset)

    return result
