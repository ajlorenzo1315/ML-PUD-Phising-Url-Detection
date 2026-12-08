"""Tests for learning benchmark integration."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from phishing.ml.learning.fingerprints import (
    build_learning_fingerprints,
    partition_fingerprint,
)

from phishing.ml.learning.integration import (
    InvalidPartitionError,
    prepare_learning_partitions,
    validate_outer_partitions,
)

from phishing.ml.learning.planning import (
    LearningExperiment,
    build_learning_experiments,
    plan_learning_experiments,
)

from phishing.ml.learning.policies import (
    load_sampling_policies,
)

from phishing.ml.learning.sampling import (
    LearningConfiguration,
)


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def policies():
    return load_sampling_policies(
        ROOT / "configs/sampling.json"
    )


@pytest.fixture
def partitions():
    n = 1400

    dataframe = pd.DataFrame({
        "sample_id": [
            f"sample-{i}"
            for i in range(n)
        ],
        "label": np.arange(n) % 2,
        "domain_group": [
            f"domain-{i // 10}.example"
            for i in range(n)
        ],
        "source": [
            f"dataset-{i % 3}"
            for i in range(n)
        ],
        "collection_date": pd.date_range(
            "2024-01-01",
            periods=n,
            freq="h",
        ),
    })

    return (
        dataframe.iloc[:1000].copy(),
        dataframe.iloc[1000:1200].copy(),
        dataframe.iloc[1200:].copy(),
    )


def absolute_learning(
    identifier,
    size,
):
    return LearningConfiguration(
        id=identifier,
        type="absolute",
        value=size,
    )


def test_valid_outer_partitions(
    partitions,
):
    train, validation, test = partitions

    validate_outer_partitions(
        train,
        validation,
        test,
    )


def test_overlapping_partitions(
    partitions,
):
    train, validation, test = partitions

    validation = pd.concat([
        validation,
        train.iloc[:1],
    ])

    with pytest.raises(
        InvalidPartitionError
    ):
        validate_outer_partitions(
            train,
            validation,
            test,
        )


def test_duplicate_sample_identifiers(
    partitions,
):
    train, validation, test = partitions

    train = pd.concat([
        train,
        train.iloc[:1],
    ])

    with pytest.raises(
        InvalidPartitionError
    ):
        validate_outer_partitions(
            train,
            validation,
            test,
        )


def test_validation_and_test_unchanged(
    partitions,
    policies,
):
    train, validation, test = partitions

    experiment = LearningExperiment(
        learning=absolute_learning(
            "L_test",
            100,
        ),
        sampling=policies["P02"],
    )

    prepared = prepare_learning_partitions(
        train,
        validation,
        test,
        experiment,
    )

    pd.testing.assert_frame_equal(
        prepared.validation,
        validation,
    )

    pd.testing.assert_frame_equal(
        prepared.test,
        test,
    )

    assert len(prepared.train) == 100

    assert len(prepared.validation) == 200

    assert len(prepared.test) == 200


def test_training_subset_isolation(
    partitions,
    policies,
):
    train, validation, test = partitions

    experiment = LearningExperiment(
        learning=absolute_learning(
            "L_test",
            200,
        ),
        sampling=policies["P09"],
    )

    prepared = prepare_learning_partitions(
        train,
        validation,
        test,
        experiment,
    )

    train_ids = set(
        prepared.train["sample_id"]
    )

    assert train_ids.issubset(
        set(train["sample_id"])
    )

    assert train_ids.isdisjoint(
        validation["sample_id"]
    )

    assert train_ids.isdisjoint(
        test["sample_id"]
    )


def test_preserve_original_order(
    partitions,
    policies,
):
    train, validation, test = partitions

    experiment = LearningExperiment(
        learning=absolute_learning(
            "L_test",
            100,
        ),
        sampling=policies["P01"],
    )

    prepared = prepare_learning_partitions(
        train,
        validation,
        test,
        experiment,
        preserve_original_order=True,
    )

    expected = train[
        train["sample_id"].isin(
            prepared.train["sample_id"]
        )
    ]

    pd.testing.assert_frame_equal(
        prepared.train,
        expected,
    )


def test_original_baseline_unchanged(
    partitions,
    policies,
):
    train, validation, test = partitions

    experiment = LearningExperiment(
        learning=LearningConfiguration(
            id="L00",
            type="fraction",
            value=1.0,
        ),
        sampling=policies["P00"],
    )

    prepared = prepare_learning_partitions(
        train,
        validation,
        test,
        experiment,
    )

    pd.testing.assert_frame_equal(
        prepared.train,
        train,
    )


def test_planning_cartesian_product(
    policies,
):
    learning = [
        absolute_learning("small", 100),
        absolute_learning("large", 500),
    ]

    sampling = [
        policies["P01"],
        policies["P02"],
        policies["P03"],
    ]

    experiments = build_learning_experiments(
        learning_configurations=learning,
        sampling_policies=sampling,
        sampling_seeds=[42, 123],
    )

    assert len(experiments) == 12

    assert len({
        experiment.id
        for experiment in experiments
    }) == 12


def test_plan_incompatible_original(
    partitions,
    policies,
):
    train, _, _ = partitions

    experiment = LearningExperiment(
        learning=absolute_learning(
            "small",
            100,
        ),
        sampling=policies["P00"],
    )

    plan = plan_learning_experiments(
        train,
        [experiment],
    )

    assert plan[0].status == "skipped"


def test_plan_missing_temporal_metadata(
    partitions,
    policies,
):
    train, _, _ = partitions

    train = train.drop(
        columns="collection_date"
    )

    experiment = LearningExperiment(
        learning=absolute_learning(
            "small",
            100,
        ),
        sampling=policies["P05"],
    )

    plan = plan_learning_experiments(
        train,
        [experiment],
    )

    assert plan[0].status == "skipped"


def test_partition_fingerprint_reproducibility(
    partitions,
):
    train, _, _ = partitions

    first = partition_fingerprint(
        train
    )

    second = partition_fingerprint(
        train.copy()
    )

    assert first == second


def test_partition_fingerprint_order(
    partitions,
):
    train, _, _ = partitions

    reversed_train = train.iloc[::-1]

    assert partition_fingerprint(
        train
    ) != partition_fingerprint(
        reversed_train
    )

    assert partition_fingerprint(
        train,
        order_sensitive=False,
    ) == partition_fingerprint(
        reversed_train,
        order_sensitive=False,
    )


def test_partition_fingerprint_label_change(
    partitions,
):
    train, _, _ = partitions

    changed = train.copy()

    changed.iloc[
        0,
        changed.columns.get_loc("label"),
    ] = 1

    assert partition_fingerprint(
        train
    ) != partition_fingerprint(
        changed
    )


def test_equivalent_learning_budgets(
    partitions,
    policies,
):
    train, validation, test = partitions

    fractional = LearningExperiment(
        learning=LearningConfiguration(
            id="L06",
            type="fraction",
            value=0.1,
        ),
        sampling=policies["P02"],
    )

    absolute = LearningExperiment(
        learning=absolute_learning(
            "L15",
            100,
        ),
        sampling=policies["P02"],
    )

    first = prepare_learning_partitions(
        train,
        validation,
        test,
        fractional,
    )

    second = prepare_learning_partitions(
        train,
        validation,
        test,
        absolute,
    )

    base_config = {
        "dataset": "synthetic",
        "model": "M00",
        "model_seed": 42,
        "strategy": "test",
    }

    first_hashes = (
        build_learning_fingerprints(
            base_config,
            fractional,
            first,
        )
    )

    second_hashes = (
        build_learning_fingerprints(
            base_config,
            absolute,
            second,
        )
    )

    assert (
        first_hashes["configuration_fingerprint"]
        != second_hashes[
            "configuration_fingerprint"
        ]
    )

    assert (
        first_hashes["effective_fingerprint"]
        == second_hashes[
            "effective_fingerprint"
        ]
    )


def test_model_change_affects_fingerprint(
    partitions,
    policies,
):
    train, validation, test = partitions

    experiment = LearningExperiment(
        learning=absolute_learning(
            "small",
            100,
        ),
        sampling=policies["P02"],
    )

    prepared = prepare_learning_partitions(
        train,
        validation,
        test,
        experiment,
    )

    first = build_learning_fingerprints(
        {"model": "M00"},
        experiment,
        prepared,
    )

    second = build_learning_fingerprints(
        {"model": "M01"},
        experiment,
        prepared,
    )

    assert (
        first["effective_fingerprint"]
        != second["effective_fingerprint"]
    )