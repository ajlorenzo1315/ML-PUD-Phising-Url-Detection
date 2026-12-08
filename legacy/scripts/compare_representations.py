import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

RESULT_DIR = ROOT / "results/ml"

SPLIT_DIR = ROOT / "results/splits"

OUTPUT_DIR = ROOT / "results/representations"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    rows = []

    for path in sorted(RESULT_DIR.glob("*/metrics.json")):
        report = read_json(path)

        if not report.get("fingerprint"):
            continue

        if "representation_report" not in report:
            continue

        if "resources" not in report:
            continue

        if (
            report.get(
                "feature_selection_id",
                "F00",
            )
            != "F00"
        ):
            continue

        configuration = report["representation_config"]

        representation = report["representation_report"]

        split_report = read_json(SPLIT_DIR / report["experiment_id"] / "summary.json")

        settings = split_report["settings"]

        rows.append(
            {
                "run_id": report["run_id"],
                "fingerprint": report["fingerprint"],
                "experiment": report["experiment_id"],
                "dataset": settings["dataset"],
                "target": settings.get("target"),
                "strategy": split_report["strategy"],
                "cleaning": settings["cleaning"],
                "split_seed": settings["seed"],
                "fold": settings.get("fold"),
                "model_seed": report["seed"],
                "model_id": report["model_id"],
                "model": report["model_name"],
                "representation_id": report["representation_id"],
                "representation": configuration["name"],
                "max_features": configuration.get("max_features"),
                "hashing_features": configuration.get("hashing_features"),
                "svd_components": configuration.get("svd_components"),
                "dimensions": report["final_dimensions"],
                "sparse": representation["sparse"],
                "density": representation.get("sample_density"),
                "train_samples": report["train_rows"],
                "test_samples": report["test_rows"],
                "subsampled": report["subsampled"],
                "validation_f1": report["validation_metrics"]["f1"],
                "training_seconds": report["training_seconds"],
                "latency_ms": report["inference_ms_per_sample"],
                "peak_ram_mb": report["resources"].get("peak_rss_mb"),
                "model_size_mb": (report["model_size_bytes"] / 1024**2),
                **report["test_metrics"],
            }
        )

    if not rows:
        raise SystemExit("No representation results found")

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
                "strategy",
                "model_id",
                "representation_id",
                "dimensions",
                "validation_f1",
                "f1",
                "roc_auc",
                "peak_ram_mb",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
