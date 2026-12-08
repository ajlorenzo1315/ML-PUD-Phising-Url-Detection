import argparse
import itertools
import json
from pathlib import Path
import subprocess
import sys

from phishing.ml.optimization.search_spaces import (
    CONTINUOUS_SPACES,
    RESOURCE_PARAMETERS,
)

ROOT = Path(__file__).resolve().parents[1]

CONFIG_PATH = ROOT / "configs/optimization.json"

MODEL_CONFIG = ROOT / "configs/models.json"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        default="all",
    )

    parser.add_argument(
        "--cleaning",
        default="all",
        choices=[
            "all",
            "raw",
            "conflict_free",
            "deduplicated",
        ],
    )

    parser.add_argument(
        "--strategies",
        nargs="+",
        default=[f"S{i:02d}" for i in range(1, 19)],
    )

    parser.add_argument(
        "--models",
        nargs="+",
    )

    parser.add_argument(
        "--model-profile",
        default="all",
    )

    parser.add_argument(
        "--optimization-profile",
        default="all",
    )

    parser.add_argument(
        "--methods",
        nargs="+",
    )

    parser.add_argument(
        "--trials",
        nargs="+",
        type=int,
        default=[30],
    )

    parser.add_argument(
        "--folds",
        nargs="+",
        type=int,
        default=[3],
    )

    parser.add_argument(
        "--scoring",
        nargs="+",
        default=["f1"],
    )

    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[42],
    )

    parser.add_argument(
        "--timeout",
        type=int,
        default=3600,
    )

    parser.add_argument(
        "--jobs",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--storage",
        default="metrics_only",
        choices=[
            "metrics_only",
            "research",
            "full",
        ],
    )

    parser.add_argument(
        "--representation-config",
        type=json.loads,
    )

    parser.add_argument(
        "--feature-config",
        type=json.loads,
    )

    parser.add_argument(
        "--allow-subsampling",
        action="store_true",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
    )

    return parser.parse_args()


def supported_models(
    model_ids,
    method,
):
    if method in {
        "halving_grid",
        "halving_random",
        "hyperband",
    }:
        return [model for model in model_ids if model in RESOURCE_PARAMETERS]

    if method == "cmaes":
        return [
            model
            for model in model_ids
            if len(
                CONTINUOUS_SPACES.get(
                    model,
                    {},
                )
            )
            >= 2
        ]

    return model_ids


def build_configurations(args, config):
    method_ids = args.methods or config["profiles"][args.optimization_profile]

    configurations = []

    for method_id in dict.fromkeys(method_ids):
        method = config["methods"][method_id]

        if method_id == "H00":
            configurations.append(
                {
                    "id": method_id,
                    **method,
                }
            )

            continue

        budgets = (
            [None] if method_id in {"H01", "H02", "H04"} else sorted(set(args.trials))
        )

        for trials, folds, scoring in itertools.product(
            budgets,
            sorted(set(args.folds)),
            dict.fromkeys(args.scoring),
        ):
            settings = {
                "id": method_id,
                **method,
                "cv_folds": folds,
                "scoring": scoring,
            }

            if trials is not None:
                settings["trials"] = trials

            if method_id in {
                "H06",
                "H07",
                "H08",
                "H09",
                "H10",
            }:
                settings["timeout_seconds"] = args.timeout

            configurations.append(settings)

    return configurations


def build_command(
    args,
    configuration,
    models,
    seed,
):
    command = [
        sys.executable,
        "-u",
        str(ROOT / "scripts/benchmark_ml.py"),
        "--dataset",
        args.dataset,
        "--cleaning",
        args.cleaning,
        "--strategies",
        *args.strategies,
        "--models",
        *models,
        "--seed",
        str(seed),
        "--jobs",
        str(args.jobs),
        "--storage",
        args.storage,
    ]

    if configuration["id"] != "H00":
        command.extend(
            [
                "--optimization-config",
                json.dumps(configuration),
            ]
        )

    if args.representation_config:
        command.extend(
            [
                "--representation-config",
                json.dumps(args.representation_config),
            ]
        )

    if args.feature_config:
        command.extend(
            [
                "--feature-config",
                json.dumps(args.feature_config),
            ]
        )

    if args.allow_subsampling:
        command.append("--allow-subsampling")

    if args.dry_run:
        command.append("--dry-run")

    return command


def main():
    args = parse_args()

    config = read_json(CONFIG_PATH)

    model_config = read_json(MODEL_CONFIG)

    models = args.models or model_config["profiles"][args.model_profile]

    configurations = build_configurations(
        args,
        config,
    )

    batches = []

    for seed, configuration in itertools.product(
        args.seeds,
        configurations,
    ):
        supported = supported_models(
            models,
            configuration["method"],
        )

        if not supported:
            continue

        batches.append(
            (
                seed,
                configuration,
                supported,
            )
        )

    failures = []

    print(f"[BATCHES] {len(batches)}")

    for index, (
        seed,
        configuration,
        supported,
    ) in enumerate(batches, start=1):
        print(
            f"\n[PROGRESS] {index}/{len(batches)}",
            flush=True,
        )

        print(
            "[OPTIMIZATION]",
            configuration,
            flush=True,
        )

        print(
            "[MODELS]",
            supported,
            flush=True,
        )

        try:
            result = subprocess.run(
                build_command(
                    args,
                    configuration,
                    supported,
                    seed,
                ),
                cwd=ROOT,
                check=False,
            )

        except KeyboardInterrupt:
            raise SystemExit(130) from None

        if result.returncode in {
            130,
            -2,
        }:
            raise SystemExit(130)

        if result.returncode != 0:
            failures.append(
                {
                    "configuration": configuration,
                    "seed": seed,
                    "returncode": result.returncode,
                }
            )

    print(
        json.dumps(
            {
                "batches": len(batches),
                "failed_batches": len(failures),
                "failures": failures,
            },
            indent=4,
        )
    )

    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
