import argparse
import json
from pathlib import Path

from phishing.ml.trainer import train_experiment

ROOT = Path(__file__).resolve().parents[1]

CONFIG_PATH = ROOT / "configs/models.json"

SPLIT_DIR = ROOT / "data/processed/splits"

REPORT_DIR = ROOT / "results/splits"


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        default="hannousse",
    )

    parser.add_argument(
        "--strategies",
        nargs="+",
        default=["S01", "S02", "S06"],
    )

    parser.add_argument(
        "--profile",
        default="baseline",
    )

    parser.add_argument(
        "--models",
        nargs="+",
    )

    parser.add_argument(
        "--jobs",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--cleaning",
        default="deduplicated",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--allow-subsampling",
        action="store_true",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
    )

    args = parser.parse_args()

    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))

    model_ids = args.models or config["profiles"][args.profile]

    experiments = []

    for path in sorted(SPLIT_DIR.glob("*/manifest.parquet")):
        experiment_id = path.parent.name

        summary_path = REPORT_DIR / experiment_id / "summary.json"

        summary = json.loads(summary_path.read_text(encoding="utf-8"))

        settings = summary["settings"]

        if summary["strategy"] not in args.strategies:
            continue

        if args.dataset != "all" and settings["dataset"] != args.dataset:
            continue

        if settings["cleaning"] != args.cleaning:
            continue

        experiments.append(experiment_id)

    if not experiments:
        raise SystemExit("No matching experiments found")

    print(f"[EXPERIMENTS] {len(experiments)}")
    print(f"[MODELS] {len(model_ids)}")
    print(f"[RUNS] {len(experiments) * len(model_ids)}")

    failures = []

    for experiment_id in experiments:
        for model_id in model_ids:
            print(f"\n[RUN] {experiment_id} / {model_id}")

            if args.dry_run:
                continue

            try:
                train_experiment(
                    experiment_id=experiment_id,
                    model_id=model_id,
                    model_config=config["models"][model_id],
                    seed=args.seed,
                    n_jobs=args.jobs,
                    allow_subsampling=args.allow_subsampling,
                )

            except Exception as error:
                print(f"[ERROR] {error}")

                failures.append(
                    {
                        "experiment": experiment_id,
                        "model": model_id,
                        "error": str(error),
                    }
                )

    if failures:
        print(
            json.dumps(
                failures,
                indent=4,
            )
        )

        raise SystemExit(1)


if __name__ == "__main__":
    main()
