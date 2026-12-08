import pytest

from phishing.ml.legacy import (
    legacy_key,
    validate_metrics,
)


def test_legacy_key_is_deterministic():
    report = {
        "experiment_id": "S01_test",
        "model_id": "M01",
        "seed": 42,
        "config": {
            "params": {
                "C": 1.0,
            },
        },
        "n_jobs": 4,
    }

    assert legacy_key(report) == legacy_key(report)


def test_different_seeds():
    report = {
        "experiment_id": "S01_test",
        "model_id": "M01",
        "seed": 42,
        "config": {},
        "n_jobs": 4,
    }

    different = {
        **report,
        "seed": 123,
    }

    assert legacy_key(report) != legacy_key(different)


def test_matching_metrics():
    validate_metrics(
        {"f1": 0.9},
        {"f1": 0.9},
    )


def test_invalid_metrics():
    with pytest.raises(
        ValueError,
        match="Metric mismatch",
    ):
        validate_metrics(
            {"f1": 0.9},
            {"f1": 0.5},
        )


def test_missing_metric():
    with pytest.raises(
        ValueError,
        match="Missing metric",
    ):
        validate_metrics(
            {},
            {"f1": 0.9},
        )
