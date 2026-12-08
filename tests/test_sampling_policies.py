"""Tests for advanced training sampling policies."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from phishing.ml.learning.diagnostics import (
    describe_training_subset,
    normalized_entropy,
    total_variation_distance,
)
from phishing.ml.learning.policies import (
    IncompatibleSamplingPolicy,
    load_sampling_policies,
    sample_training_partition,
)
from phishing.ml.learning.sampling import (
    LearningConfiguration,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def policies():
    return load_sampling_policies(ROOT / "configs/sampling.json")


@pytest.fixture
def dataset():
    n = 1000

    rng = np.random.default_rng(42)

    return pd.DataFrame(
        {
            "sample_id": np.arange(n),
            "label": np.arange(n) % 2,
            "domain_group": [f"domain-{i // 10}.example" for i in range(n)],
            "source": rng.choice(
                ["dataset_a", "dataset_b"],
                size=n,
            ),
            "collection_date": pd.date_range(
                "2024-01-01",
                periods=n,
                freq="D",
            ),
        }
    )


def absolute_size(value):
    return LearningConfiguration(
        id=f"test_{value}",
        type="absolute",
        value=value,
    )


def test_load_all_policies(policies):
    assert len(policies) == 14

    assert "P00" in policies

    assert "P13" in policies


def test_original_preserves_order(
    dataset,
    policies,
):
    subset, metadata = sample_training_partition(
        dataset,
        absolute_size(len(dataset)),
        policies["P00"],
    )

    pd.testing.assert_frame_equal(
        subset,
        dataset,
    )

    assert metadata["effective_fraction"] == 1.0


def test_original_rejects_reduced_size(
    dataset,
    policies,
):
    with pytest.raises(IncompatibleSamplingPolicy):
        sample_training_partition(
            dataset,
            absolute_size(100),
            policies["P00"],
        )


@pytest.mark.parametrize(
    "policy_id",
    [f"P{i:02d}" for i in range(1, 14)],
)
def test_sampling_reproducibility(
    dataset,
    policies,
    policy_id,
):
    first, _ = sample_training_partition(
        dataset,
        absolute_size(100),
        policies[policy_id],
        seed=42,
    )

    second, _ = sample_training_partition(
        dataset,
        absolute_size(100),
        policies[policy_id],
        seed=42,
    )

    pd.testing.assert_frame_equal(
        first,
        second,
    )


@pytest.mark.parametrize(
    "policy_id",
    [f"P{i:02d}" for i in range(1, 14)],
)
def test_nested_sampling(
    dataset,
    policies,
    policy_id,
):
    small, _ = sample_training_partition(
        dataset,
        absolute_size(100),
        policies[policy_id],
        seed=42,
    )

    large, _ = sample_training_partition(
        dataset,
        absolute_size(500),
        policies[policy_id],
        seed=42,
    )

    assert set(small["sample_id"]).issubset(set(large["sample_id"]))


@pytest.mark.parametrize(
    "policy_id",
    [f"P{i:02d}" for i in range(1, 14)],
)
def test_sampling_without_replacement(
    dataset,
    policies,
    policy_id,
):
    subset, _ = sample_training_partition(
        dataset,
        absolute_size(100),
        policies[policy_id],
        seed=42,
    )

    assert subset["sample_id"].is_unique

    assert set(subset["sample_id"]).issubset(set(dataset["sample_id"]))


def test_stratified_distribution(
    dataset,
    policies,
):
    subset, _ = sample_training_partition(
        dataset,
        absolute_size(100),
        policies["P02"],
    )

    assert subset["label"].mean() == (
        pytest.approx(
            0.5,
            abs=0.03,
        )
    )


def test_balanced_classes(
    dataset,
    policies,
):
    subset, _ = sample_training_partition(
        dataset,
        absolute_size(100),
        policies["P03"],
    )

    counts = subset["label"].value_counts()

    assert counts.loc[0] == 50

    assert counts.loc[1] == 50


def test_complete_domain_groups(
    dataset,
    policies,
):
    subset, metadata = sample_training_partition(
        dataset,
        absolute_size(105),
        policies["P04"],
    )

    original_counts = dataset.groupby("domain_group").size()

    sampled_counts = subset.groupby("domain_group").size()

    for domain, count in sampled_counts.items():
        assert count == (original_counts.loc[domain])

    assert metadata["effective_train_size"] == 100

    assert len(subset) <= 105


def test_temporal_oldest(
    dataset,
    policies,
):
    subset, _ = sample_training_partition(
        dataset,
        absolute_size(100),
        policies["P05"],
    )

    expected = dataset.nsmallest(
        100,
        "collection_date",
    )

    assert set(subset["sample_id"]) == set(expected["sample_id"])


def test_temporal_newest(
    dataset,
    policies,
):
    subset, _ = sample_training_partition(
        dataset,
        absolute_size(100),
        policies["P06"],
    )

    expected = dataset.nlargest(
        100,
        "collection_date",
    )

    assert set(subset["sample_id"]) == set(expected["sample_id"])


def test_domain_diversity(
    dataset,
    policies,
):
    subset, _ = sample_training_partition(
        dataset,
        absolute_size(100),
        policies["P09"],
    )

    assert subset["domain_group"].nunique() == 100


def test_missing_required_column(
    dataset,
    policies,
):
    dataset = dataset.drop(columns="domain_group")

    with pytest.raises(IncompatibleSamplingPolicy):
        sample_training_partition(
            dataset,
            absolute_size(100),
            policies["P09"],
        )


def test_invalid_timestamps(
    dataset,
    policies,
):
    dataset["collection_date"] = "invalid"

    with pytest.raises(IncompatibleSamplingPolicy):
        sample_training_partition(
            dataset,
            absolute_size(100),
            policies["P05"],
        )


def test_insufficient_class_coverage(
    policies,
):
    dataset = pd.DataFrame(
        {
            "label": [0] * 100 + [1],
        }
    )

    with pytest.raises(IncompatibleSamplingPolicy):
        sample_training_partition(
            dataset,
            absolute_size(101),
            policies["P03"],
        )


def test_balanced_entropy():
    values = pd.Series([0, 0, 1, 1])

    assert normalized_entropy(values) == pytest.approx(1.0)


def test_single_class_entropy():
    values = pd.Series([0, 0, 0, 0])

    assert normalized_entropy(values) == pytest.approx(0.0)


def test_distribution_distance():
    original = pd.Series([0] * 80 + [1] * 20)

    sampled = pd.Series([0] * 50 + [1] * 50)

    assert total_variation_distance(
        original,
        sampled,
    ) == pytest.approx(0.3)


def test_sampling_diagnostics(
    dataset,
    policies,
):
    subset, _ = sample_training_partition(
        dataset,
        absolute_size(100),
        policies["P03"],
    )

    result = describe_training_subset(
        dataset,
        subset,
    )

    assert result["train_samples"] == 100

    assert result["phishing_samples"] == 50

    assert result["class_entropy"] == pytest.approx(1.0)

    assert result["domains_coverage"] <= 1.0


def test_original_dataframe_unchanged(
    dataset,
    policies,
):
    original = dataset.copy(deep=True)

    sample_training_partition(
        dataset,
        absolute_size(100),
        policies["P09"],
    )

    pd.testing.assert_frame_equal(
        dataset,
        original,
    )
