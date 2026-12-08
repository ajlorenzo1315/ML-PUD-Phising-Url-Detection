import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import (
    LogisticRegression,
)
from sklearn.pipeline import Pipeline

from phishing.ml.optimization.cross_validation import (
    build_internal_cv,
)
from phishing.ml.optimization.optimizer import (
    optimize_model,
)
from phishing.ml.optimization.search_spaces import (
    count_grid,
    get_search_space,
)


@pytest.fixture
def synthetic_data():
    rng = np.random.default_rng(42)

    features = pd.DataFrame(rng.normal(size=(120, 4)))

    labels = (features[0] > 0).astype(int)

    metadata = pd.DataFrame(
        {
            "domain_group": [f"domain-{index // 4}" for index in range(120)],
            "hostname": [f"host-{index // 4}" for index in range(120)],
            "url_hash": [f"url-{index}" for index in range(120)],
            "collected_at": pd.date_range(
                "2025-01-01",
                periods=120,
                freq="D",
            ),
        }
    )

    return features, labels, metadata


def test_search_space():
    parameters = get_search_space("M01")

    assert "classifier__C" in parameters

    assert count_grid("M01") == 12


def test_grouped_cv(synthetic_data):
    features, labels, metadata = synthetic_data

    folds = build_internal_cv(
        features,
        labels,
        metadata,
        strategy="S06",
        folds=3,
    )

    for train_idx, val_idx in folds:
        train_groups = set(metadata.iloc[train_idx]["domain_group"])

        val_groups = set(metadata.iloc[val_idx]["domain_group"])

        assert not train_groups & val_groups


def test_temporal_cv(synthetic_data):
    features, labels, metadata = synthetic_data

    folds = build_internal_cv(
        features,
        labels,
        metadata,
        strategy="S13",
        folds=3,
    )

    for train_idx, val_idx in folds:
        train_dates = metadata.iloc[train_idx]["collected_at"]

        validation_dates = metadata.iloc[val_idx]["collected_at"]

        assert train_dates.max() < (validation_dates.min())


@pytest.mark.parametrize(
    "method",
    [
        "baseline",
        "manual",
        "random",
        "tpe",
    ],
)
def test_optimization(
    synthetic_data,
    method,
):
    features, labels, metadata = synthetic_data

    cv = build_internal_cv(
        features,
        labels,
        metadata,
        strategy="S02",
        folds=3,
    )

    model = Pipeline(
        [
            (
                "classifier",
                LogisticRegression(
                    max_iter=500,
                    random_state=42,
                ),
            ),
        ]
    )

    optimized, report = optimize_model(
        model,
        model_id="M01",
        features=features,
        labels=labels,
        cv=cv,
        config={
            "method": method,
            "trials": 2,
            "scoring": "f1",
            "timeout_seconds": 60,
        },
        seed=42,
    )

    optimized.fit(
        features,
        labels,
    )

    assert report["method"] == method

    assert len(optimized.predict(features)) == len(labels)
