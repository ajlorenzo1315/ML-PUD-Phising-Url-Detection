import numpy as np
import pytest

from phishing.ml.metrics import (
    evaluate_predictions,
    select_threshold,
)
from phishing.ml.registry import build_model


def test_perfect_classification():
    labels = np.array([0, 0, 1, 1])

    predictions = np.array([0, 0, 1, 1])

    scores = np.array([0.1, 0.2, 0.8, 0.9])

    report = evaluate_predictions(
        labels,
        predictions,
        scores,
    )

    assert report["accuracy"] == 1.0
    assert report["f1"] == 1.0
    assert report["roc_auc"] == 1.0
    assert report["fpr"] == 0.0


def test_confusion_matrix():
    labels = np.array([0, 0, 1, 1])

    predictions = np.array([0, 1, 0, 1])

    scores = np.array([0.1, 0.7, 0.2, 0.9])

    report = evaluate_predictions(
        labels,
        predictions,
        scores,
    )

    assert report["tp"] == 1
    assert report["tn"] == 1
    assert report["fp"] == 1
    assert report["fn"] == 1

    assert report["fpr"] == 0.5
    assert report["fnr"] == 0.5


def test_threshold_selection():
    labels = np.array([0, 0, 1, 1])

    scores = np.array([0.1, 0.2, 0.8, 0.9])

    result = select_threshold(
        labels,
        scores,
        target_fpr=0.01,
    )

    assert result["validation_fpr"] <= 0.01

    assert result["validation_tpr"] == 1.0


@pytest.mark.parametrize(
    "model_id",
    ["M00", "M01", "M02", "M04", "M05"],
)
def test_model_training(model_id):
    rng = np.random.default_rng(42)

    features = rng.normal(size=(100, 4))

    labels = (features[:, 0] > 0).astype(int)

    model = build_model(
        model_id,
        {"params": {}},
        n_jobs=1,
    )

    model.fit(
        features,
        labels,
    )

    predictions = model.predict(features)

    assert len(predictions) == len(labels)

    assert set(predictions).issubset({0, 1})
