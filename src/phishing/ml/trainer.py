import hashlib
import json
from pathlib import Path
import time

import joblib
import numpy as np
from sklearn.model_selection import (
    StratifiedGroupKFold,
    train_test_split,
)

from phishing.features import FEATURE_NAMES
from phishing.ml.data_loader import load_experiment
from phishing.ml.feature_selection import (
    describe_fitted_selector,
)
from phishing.ml.metrics import (
    evaluate_predictions,
    get_scores,
    select_threshold,
)
from phishing.ml.optimization.cross_validation import (
    build_internal_cv,
)
from phishing.ml.optimization.optimizer import (
    optimize_model,
)
from phishing.ml.registry import build_model
from phishing.ml.representations import (
    describe_representation,
)

ROOT = Path(__file__).resolve().parents[3]

MODEL_DIR = ROOT / "models/classical"

RESULT_DIR = ROOT / "results/ml"


def train_experiment(
    experiment_id,
    model_id,
    model_config,
    seed=42,
    n_jobs=4,
    allow_subsampling=False,
    fingerprint=None,
    save_model=True,
    save_predictions=True,
):
    representation_config = model_config.get(
        "representation",
        {"id": "R01", "name": "URL-v1"},
    )

    representation_id = representation_config["id"]

    partitions = load_experiment(
        experiment_id,
        include_urls=representation_id != "R01",
    )

    train = partitions["train"]
    validation = partitions["validation"]
    test = partitions["test"]

    X_train = train["X"]
    y_train = train["y"]

    original_train_rows = len(X_train)

    maximum = model_config.get("max_train_samples")

    if maximum and len(X_train) > maximum:
        if not allow_subsampling:
            raise ValueError(
                f"{model_id} exceeds its configured "
                "training limit. Enable subsampling "
                "explicitly."
            )

        X_train, _, y_train, _ = train_test_split(
            X_train,
            y_train,
            train_size=maximum,
            stratify=y_train,
            random_state=seed,
        )

    identity = {
        "experiment_id": experiment_id,
        "model_id": model_id,
        "seed": seed,
        "config": model_config,
        "training_samples": len(X_train),
        "n_jobs": n_jobs,
    }

    digest = hashlib.sha256(
        json.dumps(
            identity,
            sort_keys=True,
        ).encode()
    ).hexdigest()[:12]

    run_id = f"{experiment_id}_{model_id}_seed{seed}_{fingerprint or digest}"

    output_dir = RESULT_DIR / run_id

    model_dir = MODEL_DIR / run_id

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    model_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    selection_config = model_config.get(
        "feature_selection",
        {
            "id": "F00",
            "method": "all",
        },
    )

    inner_cv = None

    if selection_config["method"] in {
        "sequential_forward",
        "sequential_backward",
    }:
        groups = (
            train["metadata"]
            .loc[
                X_train.index,
                "domain_group",
            ]
            .to_numpy()
        )

        splitter = StratifiedGroupKFold(
            n_splits=3,
            shuffle=True,
            random_state=seed,
        )

        inner_cv = list(
            splitter.split(
                X_train,
                y_train,
                groups,
            )
        )

        for fit_idx, val_idx in inner_cv:
            if (
                y_train.iloc[fit_idx].nunique() != 2
                or y_train.iloc[val_idx].nunique() != 2
            ):
                raise ValueError("Invalid inner CV class distribution")

    model = build_model(
        model_id=model_id,
        config=model_config,
        seed=seed,
        n_jobs=n_jobs,
        inner_cv=inner_cv,
    )

    optimization_config = model_config.get(
        "optimization",
        {
            "id": "H00",
            "method": "baseline",
        },
    )

    optimization_method = optimization_config["method"]

    if optimization_method != "baseline":
        if selection_config["method"] in {
            "sequential_forward",
            "sequential_backward",
        }:
            raise ValueError(
                "Sequential selection combined with "
                "nested optimization requires "
                "a dedicated nested CV implementation"
            )

        split_report_path = ROOT / "results/splits" / experiment_id / "summary.json"

        split_report = json.loads(split_report_path.read_text(encoding="utf-8"))

        training_metadata = train["metadata"].loc[X_train.index]

        optimization_cv = build_internal_cv(
            features=X_train,
            labels=y_train,
            metadata=training_metadata,
            strategy=split_report["strategy"],
            folds=optimization_config.get(
                "cv_folds",
                3,
            ),
            seed=seed,
            gap_days=optimization_config.get(
                "gap_days",
                7,
            ),
        )

    else:
        optimization_cv = None

    model, optimization_report = optimize_model(
        model=model,
        model_id=model_id,
        features=X_train,
        labels=y_train,
        cv=optimization_cv,
        config=optimization_config,
        seed=seed,
    )

    start = time.perf_counter()

    model.fit(
        X_train,
        y_train,
    )
    representation_report = describe_representation(
        model,
        X_train,
    )

    if representation_id == "R01":
        feature_report = describe_fitted_selector(
            model,
            X_train,
        )

        final_dimensions = feature_report["output_features"]

    else:
        final_dimensions = int(representation_report["output_dimensions"])

        feature_report = {
            "input_features": None,
            "output_features": final_dimensions,
            "selected_features": None,
            "representation_type": "textual",
        }

    training_seconds = time.perf_counter() - start

    validation_scores, score_type = get_scores(
        model,
        validation["X"],
    )

    validation_predictions = model.predict(validation["X"])

    validation_metrics = evaluate_predictions(
        validation["y"],
        validation_predictions,
        validation_scores,
    )

    operating_point = select_threshold(
        validation["y"],
        validation_scores,
        target_fpr=0.01,
    )

    # Evaluate inference time in batch mode.
    start = time.perf_counter()

    test_predictions = model.predict(test["X"])

    inference_seconds = time.perf_counter() - start

    test_scores, _ = get_scores(
        model,
        test["X"],
    )

    test_metrics = evaluate_predictions(
        test["y"],
        test_predictions,
        test_scores,
    )

    threshold = operating_point["threshold"]

    custom_predictions = (test_scores >= threshold).astype(int)

    threshold_metrics = evaluate_predictions(
        test["y"],
        custom_predictions,
        test_scores,
    )

    # Save the fitted preprocessing and classifier.
    model_path = model_dir / "pipeline.joblib"

    temporary_model = model_dir / "pipeline.joblib.part"

    try:
        joblib.dump(
            model,
            temporary_model,
            compress=3,
        )

        model_size_bytes = temporary_model.stat().st_size

        if save_model:
            temporary_model.replace(model_path)

    finally:
        temporary_model.unlink(missing_ok=True)

    predictions = test["metadata"].copy()

    predictions["label"] = test["y"].to_numpy()

    predictions["prediction"] = test_predictions

    predictions["score"] = test_scores

    predictions["threshold_prediction"] = custom_predictions

    if save_predictions:
        temporary_predictions = output_dir / "predictions.parquet.part"

        try:
            predictions.to_parquet(
                temporary_predictions,
                index=False,
            )

            temporary_predictions.replace(output_dir / "predictions.parquet")

        finally:
            temporary_predictions.unlink(missing_ok=True)

    # JSON does not support infinite thresholds.
    if not np.isfinite(threshold):
        operating_point["threshold"] = None
        operating_point["reject_all_phishing"] = True

    report = {
        **identity,
        "run_id": run_id,
        "model_name": model_config["name"],
        "feature_names": FEATURE_NAMES,
        "feature_count": len(FEATURE_NAMES),
        "original_train_rows": original_train_rows,
        "train_rows": len(X_train),
        "validation_rows": len(validation["X"]),
        "test_rows": len(test["X"]),
        "subsampled": (len(X_train) != original_train_rows),
        "training_seconds": training_seconds,
        "inference_seconds": inference_seconds,
        "inference_ms_per_sample": (inference_seconds / len(test["X"]) * 1000),
        "samples_per_second": (len(test["X"]) / max(inference_seconds, 1e-12)),
        "model_size_bytes": (model_path.stat().st_size),
        "score_type": score_type,
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
        "operating_point": operating_point,
        "threshold_test_metrics": threshold_metrics,
        "feature_selection": selection_config,
        "feature_selection_id": selection_config.get(
            "id",
            "F00",
        ),
        "feature_selection_method": selection_config["method"],
        "feature_selection_k": selection_config.get("k"),
        "feature_selection_report": feature_report,
        "input_feature_count": feature_report["input_features"],
        "output_feature_count": feature_report["output_features"],
        "representation_id": representation_id,
        "representation_config": representation_config,
        "representation_report": representation_report,
        "final_dimensions": final_dimensions,
        "optimization_id": optimization_config.get(
            "id",
            "H00",
        ),
        "optimization_config": optimization_config,
        "optimization_report": optimization_report,
        "optimization_seconds": optimization_report["optimization_seconds"],
        "best_hyperparameters": optimization_report["best_params"],
        "total_fit_seconds": (
            training_seconds + optimization_report["optimization_seconds"]
        ),
    }

    optimization_history = optimization_report.pop(
        "history",
        [],
    )

    if optimization_history:
        history_path = output_dir / "optimization_history.json"

        temporary_history = history_path.with_suffix(".json.part")

        temporary_history.write_text(
            json.dumps(
                optimization_history,
                indent=4,
                allow_nan=False,
            )
            + "\n",
            encoding="utf-8",
        )

        temporary_history.replace(history_path)

    metrics_path = output_dir / "metrics.json"

    temporary_metrics = output_dir / "metrics.json.part"

    try:
        temporary_metrics.write_text(
            json.dumps(
                report,
                indent=4,
                allow_nan=False,
            )
            + "\n",
            encoding="utf-8",
        )

        temporary_metrics.replace(metrics_path)

    finally:
        temporary_metrics.unlink(missing_ok=True)
    print(f"\n[MODEL] {model_config['name']}")
    print(f"[TRAIN] {len(X_train)}")
    print(f"[TIME] {training_seconds:.3f}s")
    print(f"[F1] {test_metrics['f1']:.6f}")
    print(f"[ROC-AUC] {test_metrics['roc_auc']:.6f}")
    print(f"[FPR] {test_metrics['fpr']:.6f}")
    print(f"[OK] {run_id}")

    return report
