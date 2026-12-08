import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

RESULT_DIR = ROOT / "results/ml"

SPLIT_DIR = ROOT / "results/splits"

OUTPUT_DIR = ROOT / "results/features_benchmark"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    rows = []
    selected_rows = []

    for path in sorted(RESULT_DIR.glob("*/metrics.json")):
        report = read_json(path)

        if not report.get("fingerprint"):
            continue

        if "resources" not in report:
            continue

        if "feature_selection_report" not in report:
            continue

        selection = report.get(
            "feature_selection",
            {},
        )

        feature_report = report["feature_selection_report"]

        experiment = report["experiment_id"]

        split_report = read_json(SPLIT_DIR / experiment / "summary.json")

        settings = split_report["settings"]

        metrics = report["test_metrics"]

        validation = report["validation_metrics"]

        feature_count = feature_report["output_features"]

        row = {
            "run_id": report["run_id"],
            "fingerprint": report["fingerprint"],
            "experiment": experiment,
            "dataset": settings["dataset"],
            "target": settings.get("target"),
            "strategy": split_report["strategy"],
            "cleaning": settings["cleaning"],
            "split_seed": settings["seed"],
            "fold": settings.get("fold"),
            "model_seed": report["seed"],
            "model_id": report["model_id"],
            "model": report["model_name"],
            "feature_method": selection.get(
                "id",
                "F00",
            ),
            "selection_method": selection.get(
                "method",
                "all",
            ),
            "requested_k": selection.get("k"),
            "input_features": 38,
            "output_features": feature_count,
            "representation_type": feature_report["representation_type"],
            "reduction_ratio": (1 - feature_count / 38),
            "train_samples": report["train_rows"],
            "test_samples": report["test_rows"],
            "subsampled": report["subsampled"],
            "validation_f1": validation["f1"],
            "f1": metrics["f1"],
            "accuracy": metrics["accuracy"],
            "balanced_accuracy": metrics["balanced_accuracy"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "roc_auc": metrics["roc_auc"],
            "mcc": metrics["mcc"],
            "fpr": metrics["fpr"],
            "fnr": metrics["fnr"],
            "tpr_at_fpr_1pct": metrics["tpr_at_fpr_1pct"],
            "training_seconds": report["training_seconds"],
            "latency_ms": report["inference_ms_per_sample"],
            "model_size_mb": (report["model_size_bytes"] / 1024**2),
            "peak_ram_mb": report.get(
                "resources",
                {},
            ).get("peak_rss_mb"),
            "explained_variance": (feature_report.get("total_explained_variance")),
        }

        rows.append(row)

        selected = feature_report.get("selected_features")

        if selected is not None:
            for feature in selected:
                selected_rows.append(
                    {
                        "run_id": report["run_id"],
                        "experiment": experiment,
                        "dataset": row["dataset"],
                        "strategy": row["strategy"],
                        "cleaning": row["cleaning"],
                        "model_id": row["model_id"],
                        "feature_method": row["feature_method"],
                        "requested_k": row["requested_k"],
                        "feature": feature,
                    }
                )

    if not rows:
        raise SystemExit("No feature selection results found")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    comparison = pd.DataFrame(rows)

    comparison.to_csv(
        OUTPUT_DIR / "comparison.csv",
        index=False,
    )

    pd.DataFrame(
        selected_rows,
        columns=[
            "run_id",
            "experiment",
            "dataset",
            "strategy",
            "cleaning",
            "model_id",
            "feature_method",
            "requested_k",
            "feature",
        ],
    ).to_csv(
        OUTPUT_DIR / "selected_features.csv",
        index=False,
    )

    print(
        comparison[
            [
                "dataset",
                "strategy",
                "model_id",
                "feature_method",
                "output_features",
                "validation_f1",
                "f1",
                "roc_auc",
                "training_seconds",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
