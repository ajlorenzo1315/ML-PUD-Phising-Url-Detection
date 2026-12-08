import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

RESULT_DIR = ROOT / "results/ml"

SPLIT_DIR = ROOT / "results/splits"

OUTPUT_DIR = ROOT / "results/optimization"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    rows = []

    for path in sorted(RESULT_DIR.glob("*/metrics.json")):
        report = read_json(path)

        if not report.get("fingerprint"):
            continue

        if "resources" not in report:
            continue

        if "optimization_report" not in report:
            continue

        optimization = report["optimization_report"]

        configuration = report["optimization_config"]

        experiment = report["experiment_id"]

        split_report = read_json(SPLIT_DIR / experiment / "summary.json")

        settings = split_report["settings"]

        rows.append(
            {
                "run_id": report["run_id"],
                "fingerprint": report["fingerprint"],
                "experiment": experiment,
                "dataset": settings["dataset"],
                "target": settings.get("target"),
                "strategy": split_report["strategy"],
                "cleaning": settings["cleaning"],
                "split_seed": settings["seed"],
                "model_seed": report["seed"],
                "fold": settings.get("fold"),
                "model_id": report["model_id"],
                "model": report["model_name"],
                "representation_id": report.get(
                    "representation_id",
                    "R01",
                ),
                "representation_config": json.dumps(
                    report.get(
                        "representation_config",
                        {},
                    ),
                    sort_keys=True,
                ),
                "feature_method": report.get(
                    "feature_selection_id",
                    "F00",
                ),
                "feature_config": json.dumps(
                    report.get(
                        "feature_selection",
                        {},
                    ),
                    sort_keys=True,
                ),
                "optimization_id": report["optimization_id"],
                "optimization_method": optimization["method"],
                "trials": configuration.get("trials"),
                "cv_folds": configuration.get("cv_folds"),
                "scoring": configuration.get("scoring"),
                "candidate_count": optimization["candidate_count"],
                "best_cv_score": optimization.get("best_cv_score"),
                "validation_f1": report["validation_metrics"]["f1"],
                "optimization_seconds": optimization["optimization_seconds"],
                "training_seconds": report["training_seconds"],
                "total_fit_seconds": report["total_fit_seconds"],
                "train_samples": report["train_rows"],
                "subsampled": report["subsampled"],
                "peak_ram_mb": report["resources"].get("peak_rss_mb"),
                "latency_ms": report["inference_ms_per_sample"],
                "best_params": json.dumps(
                    optimization["best_params"],
                    sort_keys=True,
                ),
                **report["test_metrics"],
            }
        )

    if not rows:
        raise SystemExit("No optimization results found")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    comparison = pd.DataFrame(rows)

    comparison.to_csv(
        OUTPUT_DIR / "comparison.csv",
        index=False,
    )

    print(
        comparison[
            [
                "dataset",
                "model_id",
                "optimization_id",
                "candidate_count",
                "validation_f1",
                "f1",
                "optimization_seconds",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
