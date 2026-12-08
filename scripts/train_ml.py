import argparse
import json
from pathlib import Path

from phishing.ml.trainer import train_experiment

ROOT = Path(__file__).resolve().parents[1]

CONFIG_PATH = ROOT / "configs/models.json"


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--experiment",
        required=True,
    )

    parser.add_argument(
        "--model",
        required=True,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--jobs",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--allow-subsampling",
        action="store_true",
    )

    args = parser.parse_args()

    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))

    if args.model not in config["models"]:
        parser.error("Unknown model identifier")

    train_experiment(
        experiment_id=args.experiment,
        model_id=args.model,
        model_config=config["models"][args.model],
        seed=args.seed,
        n_jobs=args.jobs,
        allow_subsampling=args.allow_subsampling,
    )


if __name__ == "__main__":
    main()
