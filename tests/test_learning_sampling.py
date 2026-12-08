"""Tests for learning curve sampling."""

import pandas as pd
import pytest

from phishing.ml.learning.sampling import (
    IncompatibleLearningSize,
    LearningConfiguration,
    resolve_training_size,
    select_training_subset,
)


@pytest.fixture
def dataset():
    return pd.DataFrame(
        {
            "sample_id": range(1000),
            "label": [0] * 500 + [1] * 500,
        }
    )


def test_fraction_size():
    config = LearningConfiguration(
        id="L06",
        type="fraction",
        value=0.1,
    )

    assert (
        resolve_training_size(
            1000,
            config,
        )
        == 100
    )


def test_absolute_size():
    config = LearningConfiguration(
        id="L15",
        type="absolute",
        value=100,
    )

    assert (
        resolve_training_size(
            1000,
            config,
        )
        == 100
    )


def test_incompatible_size():
    config = LearningConfiguration(
        id="L27",
        type="absolute",
        value=2000,
    )

    with pytest.raises(IncompatibleLearningSize):
        resolve_training_size(
            1000,
            config,
        )


def test_reproducibility(dataset):
    config = LearningConfiguration(
        id="L15",
        type="absolute",
        value=100,
    )

    first, _ = select_training_subset(
        dataset,
        config,
        seed=42,
    )

    second, _ = select_training_subset(
        dataset,
        config,
        seed=42,
    )

    pd.testing.assert_frame_equal(
        first,
        second,
    )


def test_nested_subsets(dataset):
    small_config = LearningConfiguration(
        id="small",
        type="absolute",
        value=100,
    )

    large_config = LearningConfiguration(
        id="large",
        type="absolute",
        value=500,
    )

    small, _ = select_training_subset(
        dataset,
        small_config,
    )

    large, _ = select_training_subset(
        dataset,
        large_config,
    )

    assert set(small["sample_id"]).issubset(set(large["sample_id"]))


def test_class_distribution(dataset):
    config = LearningConfiguration(
        id="L15",
        type="absolute",
        value=100,
    )

    subset, metadata = select_training_subset(
        dataset,
        config,
    )

    assert len(subset) == 100

    assert subset["label"].nunique() == 2

    assert metadata["effective_train_size"] == 100


def test_full_training_size(dataset):
    config = LearningConfiguration(
        id="L00",
        type="fraction",
        value=1.0,
    )

    subset, metadata = select_training_subset(
        dataset,
        config,
    )

    assert len(subset) == len(dataset)

    assert set(subset["sample_id"]) == set(dataset["sample_id"])

    assert metadata["effective_fraction"] == 1.0


def test_no_duplicate_sampling(dataset):
    config = LearningConfiguration(
        id="L15",
        type="absolute",
        value=100,
    )

    subset, _ = select_training_subset(
        dataset,
        config,
    )

    assert subset["sample_id"].is_unique


def test_insufficient_class_size():
    dataset = pd.DataFrame({"label": [0] * 100 + [1]})

    config = LearningConfiguration(
        id="L15",
        type="absolute",
        value=100,
    )

    with pytest.raises(IncompatibleLearningSize):
        select_training_subset(
            dataset,
            config,
        )
