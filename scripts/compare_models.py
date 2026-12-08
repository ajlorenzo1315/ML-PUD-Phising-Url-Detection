import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

RESULT_DIR = ROOT / "results/ml"

SPLIT_REPORT_DIR = ROOT / "results/splits"


def main():
    rows = []

    for path in sorted(RESULT_DIR.glob("*/metrics.json")):
        report = json.loads(path.read_text(encoding="utf-8"))

        split_report = json.loads(
            (SPLIT_REPORT_DIR / report["experiment_id"] / "summary.json").read_text(
                encoding="utf-8"
            )
        )

        row = {
            "run_id": report["run_id"],
            "experiment": report["experiment_id"],
            "model_id": report["model_id"],
            "model": report["model_name"],
            "dataset": split_report["settings"]["dataset"],
            "target": split_report["settings"].get("target"),
            "strategy": split_report["strategy"],
            "cleaning": split_report["settings"]["cleaning"],
            "split_seed": split_report["settings"]["seed"],
            "fold": split_report["settings"].get("fold"),
            "model_seed": report["seed"],
            "train_samples": report["train_rows"],
            "test_samples": report["test_rows"],
            "subsampled": report["subsampled"],
            "training_seconds": report["training_seconds"],
            "latency_ms": report["inference_ms_per_sample"],
            "throughput": report["samples_per_second"],
            "model_size_mb": (report["model_size_bytes"] / 1024**2),
            **report["test_metrics"],
        }

        for key, value in report["threshold_test_metrics"].items():
            row[f"threshold_{key}"] = value

        rows.append(row)

    if not rows:
        raise SystemExit("No model evaluation results found")

    comparison = pd.DataFrame(rows)

    comparison.to_csv(
        RESULT_DIR / "comparison.csv",
        index=False,
    )

    print(
        comparison[
            [
                "model",
                "dataset",
                "strategy",
                "f1",
                "roc_auc",
                "fpr",
                "training_seconds",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
