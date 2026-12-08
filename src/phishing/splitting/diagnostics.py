from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import (
    ks_2samp,
    wasserstein_distance,
)


def population_stability_index(
    train,
    test,
    bins=10,
    epsilon=1e-6,
):
    edges = np.unique(
        np.quantile(
            train,
            np.linspace(0, 1, bins + 1),
        )
    )

    if len(edges) < 3:
        return float("nan")

    edges[0] = -np.inf
    edges[-1] = np.inf

    train_counts = np.histogram(
        train,
        bins=edges,
    )[0]

    test_counts = np.histogram(
        test,
        bins=edges,
    )[0]

    train_ratio = (train_counts + epsilon) / (
        train_counts.sum() + epsilon * len(train_counts)
    )

    test_ratio = (test_counts + epsilon) / (
        test_counts.sum() + epsilon * len(test_counts)
    )

    return float(np.sum((test_ratio - train_ratio) * np.log(test_ratio / train_ratio)))


def feature_distribution_shift(
    training,
    testing,
    feature_names,
):
    results = []

    for feature in feature_names:
        train = training[feature].to_numpy(dtype=float)

        test = testing[feature].to_numpy(dtype=float)

        if not np.isfinite(train).all() or not np.isfinite(test).all():
            raise ValueError(f"Invalid feature: {feature}")

        pooled_std = np.sqrt((train.var() + test.var()) / 2)

        smd = (
            abs(train.mean() - test.mean()) / pooled_std
            if pooled_std > 0
            else (0.0 if train.mean() == test.mean() else float("inf"))
        )

        ks = ks_2samp(
            train,
            test,
            method="asymp",
        ).statistic

        results.append(
            {
                "feature": feature,
                "train_mean": float(train.mean()),
                "test_mean": float(test.mean()),
                "train_std": float(train.std()),
                "test_std": float(test.std()),
                "standardized_mean_difference": smd,
                "ks_statistic": float(ks),
                "wasserstein": float(
                    wasserstein_distance(
                        train,
                        test,
                    )
                ),
                "psi": population_stability_index(
                    train,
                    test,
                ),
            }
        )

    return pd.DataFrame(results)


def jaccard(first, second):
    first = set(first)
    second = set(second)

    union = first | second

    if not union:
        return 0.0

    return len(first & second) / len(union)


def compare_partitions(
    first,
    second,
    first_name,
    second_name,
):
    result = {
        "first_partition": first_name,
        "second_partition": second_name,
    }

    for column, name in [
        ("sample_id", "samples"),
        ("url_hash", "urls"),
        ("hostname", "hostnames"),
        ("domain_group", "domains"),
    ]:
        first_values = set(first[column].dropna())

        second_values = set(second[column].dropna())

        intersection = first_values & second_values

        result[f"shared_{name}"] = len(intersection)

        result[f"{name}_jaccard"] = jaccard(
            first_values,
            second_values,
        )

    result["unseen_domain_ratio"] = float(
        (~second["domain_group"].isin(first["domain_group"])).mean()
    )

    result["unseen_url_ratio"] = float(
        (~second["url_hash"].isin(first["url_hash"])).mean()
    )

    return result


def describe_split(manifest):
    rows = []

    for split in [
        "train",
        "validation",
        "test",
    ]:
        frame = manifest[manifest["split"] == split]

        dates = pd.to_datetime(
            frame["collected_at"],
            errors="coerce",
            utc=True,
        )

        rows.append(
            {
                "split": split,
                "samples": len(frame),
                "legitimate": int(frame["label"].eq(0).sum()),
                "phishing": int(frame["label"].eq(1).sum()),
                "phishing_ratio": float(frame["label"].mean()),
                "unique_urls": int(frame["url_hash"].nunique()),
                "unique_hostnames": int(frame["hostname"].nunique()),
                "unique_domains": int(frame["domain_group"].nunique()),
                "duplicate_ratio": float(frame["url_hash"].duplicated().mean()),
                "date_coverage": float(dates.notna().mean()),
                "date_min": (dates.min().isoformat() if dates.notna().any() else None),
                "date_max": (dates.max().isoformat() if dates.notna().any() else None),
                "source_count": int(frame["source"].nunique()),
            }
        )

    overlaps = []

    for first_name, second_name in combinations(
        ["train", "validation", "test"],
        2,
    ):
        first = manifest[manifest["split"] == first_name]

        second = manifest[manifest["split"] == second_name]

        overlaps.append(
            compare_partitions(
                first,
                second,
                first_name,
                second_name,
            )
        )

    statistics = pd.DataFrame(rows)
    overlap_df = pd.DataFrame(overlaps)

    return statistics, overlap_df
