import json
import math
from pathlib import Path

import pandas as pd

from phishing.features import FEATURE_NAMES
from phishing.ml.fingerprint import (
    sha256_file,
    sha256_object,
)
from phishing.ml.metrics import evaluate_predictions

ROOT = Path(__file__).resolve().parents[3]

RESULT_DIR = ROOT / "results/ml"

SPLIT_DIR = ROOT / "data/processed/splits"

FEATURE_DIR = ROOT / "data/processed/url_v1"

MODEL_DIR = ROOT / "models/classical"

CATALOG_PATH = ROOT / "results/registry/legacy_catalog.json"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def current_data_identity(experiment_id):
    manifest_path = SPLIT_DIR / experiment_id / "manifest.parquet"

    manifest = pd.read_parquet(
        manifest_path,
        columns=["source"],
    )

    feature_hashes = {}

    for source in sorted(manifest["source"].unique()):
        feature_path = FEATURE_DIR / source / "features.parquet"

        feature_hashes[source] = sha256_file(feature_path)

    return {
        "manifest_sha256": sha256_file(manifest_path),
        "feature_files": feature_hashes,
    }


def legacy_key(report):
    identity = {
        "experiment_id": report["experiment_id"],
        "model_id": report["model_id"],
        "seed": report["seed"],
        "config": report["config"],
        "n_jobs": report["n_jobs"],
    }

    return sha256_object(identity)


def validate_metrics(
    reported,
    recalculated,
    tolerance=1e-8,
):
    for name, value in recalculated.items():
        if name not in reported:
            raise ValueError(f"Missing metric: {name}")

        if not math.isclose(
            float(reported[name]),
            float(value),
            abs_tol=tolerance,
            rel_tol=tolerance,
        ):
            raise ValueError(f"Metric mismatch: {name}")


def inspect_legacy_result(
    metrics_path,
    model_config,
):
    metrics_path = Path(metrics_path)

    report = read_json(metrics_path)

    if report.get("fingerprint"):
        raise ValueError("Result already uses the new fingerprint system")

    if report.get("feature_names") != list(FEATURE_NAMES):
        raise ValueError("Feature schema mismatch")

    if report["config"] != model_config:
        raise ValueError("Model configuration mismatch")

    experiment_id = report["experiment_id"]

    manifest_path = SPLIT_DIR / experiment_id / "manifest.parquet"

    manifest = pd.read_parquet(
        manifest_path,
        columns=[
            "sample_id",
            "label",
            "split",
        ],
    )

    if not manifest["sample_id"].is_unique:
        raise ValueError("Duplicate manifest sample identifiers")

    counts = manifest["split"].value_counts()

    for split, field in [
        ("train", "original_train_rows"),
        ("validation", "validation_rows"),
        ("test", "test_rows"),
    ]:
        if int(counts.get(split, 0)) != report[field]:
            raise ValueError(f"Partition size mismatch: {split}")

    if report.get("subsampled"):
        raise ValueError("Historical training subset cannot be verified")

    if report["train_rows"] != counts["train"]:
        raise ValueError("Training size mismatch")

    predictions_path = metrics_path.parent / "predictions.parquet"

    if not predictions_path.is_file():
        raise FileNotFoundError(predictions_path)

    predictions = pd.read_parquet(predictions_path)

    expected = (
        manifest.loc[
            manifest["split"] == "test",
            ["sample_id", "label"],
        ]
        .sort_values("sample_id")
        .reset_index(drop=True)
    )

    actual = (
        predictions[["sample_id", "label"]]
        .sort_values("sample_id")
        .reset_index(drop=True)
    )

    pd.testing.assert_frame_equal(
        expected,
        actual,
        check_dtype=False,
    )

    recalculated = evaluate_predictions(
        predictions["label"],
        predictions["prediction"],
        predictions["score"],
    )

    validate_metrics(
        report["test_metrics"],
        recalculated,
    )

    if "threshold_prediction" in predictions:
        recalculated_threshold = evaluate_predictions(
            predictions["label"],
            predictions["threshold_prediction"],
            predictions["score"],
        )

        validate_metrics(
            report["threshold_test_metrics"],
            recalculated_threshold,
        )

    model_path = MODEL_DIR / report["run_id"] / "pipeline.joblib"

    return {
        "legacy_key": legacy_key(report),
        "run_id": report["run_id"],
        "experiment_id": experiment_id,
        "model_id": report["model_id"],
        "seed": report["seed"],
        "n_jobs": report["n_jobs"],
        "metrics_path": str(metrics_path.resolve()),
        "metrics_sha256": sha256_file(metrics_path),
        "predictions_path": str(predictions_path.resolve()),
        "predictions_sha256": sha256_file(predictions_path),
        "model_path": (str(model_path.resolve()) if model_path.is_file() else None),
        "model_sha256": (sha256_file(model_path) if model_path.is_file() else None),
        "current_data_identity": (current_data_identity(experiment_id)),
        "verification": "legacy_compatible",
        "historical_training_inputs_verified": False,
        "resource_monitor_available": False,
    }


def load_catalog():
    if not CATALOG_PATH.is_file():
        return {}

    return read_json(CATALOG_PATH)


def find_compatible_legacy(
    experiment_id,
    model_id,
    model_config,
    seed,
    n_jobs,
    storage,
):
    catalog = load_catalog()

    key = legacy_key(
        {
            "experiment_id": experiment_id,
            "model_id": model_id,
            "seed": seed,
            "config": model_config,
            "n_jobs": n_jobs,
        }
    )

    candidates = catalog.get("results", {}).get(
        key,
        [],
    )

    for candidate in candidates:
        try:
            if candidate["current_data_identity"] != current_data_identity(
                experiment_id
            ):
                continue

            metrics_path = Path(candidate["metrics_path"])

            predictions_path = Path(candidate["predictions_path"])

            if sha256_file(metrics_path) != (candidate["metrics_sha256"]):
                continue

            if sha256_file(predictions_path) != (candidate["predictions_sha256"]):
                continue

            if storage["save_models"]:
                model_path = candidate.get("model_path")

                if not model_path:
                    continue

                if sha256_file(model_path) != (candidate["model_sha256"]):
                    continue

            return candidate

        except (OSError, ValueError, KeyError):
            continue

    return None
