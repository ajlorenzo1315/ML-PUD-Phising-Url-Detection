import argparse
import itertools
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]

CONFIG_PATH = ROOT / "configs/representations.json"


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        default="all",
    )

    parser.add_argument(
        "--cleaning",
        choices=[
            "all",
            "raw",
            "conflict_free",
            "deduplicated",
        ],
        default="all",
    )

    parser.add_argument(
        "--strategies",
        nargs="+",
        default=[f"S{i:02d}" for i in range(1, 19)],
    )

    parser.add_argument(
        "--representation-profile",
        default="all",
    )

    parser.add_argument(
        "--representations",
        nargs="+",
    )

    parser.add_argument(
        "--model-profile",
        default="all",
    )

    parser.add_argument(
        "--models",
        nargs="+",
    )

    parser.add_argument(
        "--vocabulary-sizes",
        nargs="+",
        type=int,
    )

    parser.add_argument(
        "--hashing-dimensions",
        nargs="+",
        type=int,
    )

    parser.add_argument(
        "--svd-components",
        nargs="+",
        type=int,
    )

    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[42],
    )

    parser.add_argument(
        "--jobs",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--storage",
        choices=[
            "metrics_only",
            "research",
            "full",
        ],
        default="metrics_only",
    )

    parser.add_argument(
        "--full-grid",
        action="store_true",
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


def build_configurations(args, config):
    defaults = config["defaults"]

    selected = args.representations or config["profiles"][args.representation_profile]

    configurations = []

    for representation_id in dict.fromkeys(selected):
        representation = config["representations"][representation_id]

        branches = representation["branches"]

        uses_vocabulary = any(
            branch["type"]
            in {
                "count",
                "tfidf",
            }
            for branch in branches
        )

        uses_hashing = any(branch["type"] == "hashing" for branch in branches)

        uses_svd = any(branch.get("svd", False) for branch in branches)

        vocabulary_sizes = args.vocabulary_sizes or (
            config["vocabulary_sizes"] if args.full_grid else [defaults["max_features"]]
        )

        hashing_dimensions = args.hashing_dimensions or (
            config["hashing_dimensions"]
            if args.full_grid
            else [defaults["hashing_features"]]
        )

        components = args.svd_components or (
            config["svd_components"] if args.full_grid else [defaults["svd_components"]]
        )

        for vocabulary, hashing, svd in itertools.product(
            vocabulary_sizes if uses_vocabulary else [None],
            hashing_dimensions if uses_hashing else [None],
            components if uses_svd else [None],
        ):
            settings = {
                "id": representation_id,
                **representation,
                "lowercase": defaults["lowercase"],
                "min_df": defaults["min_df"],
            }

            if vocabulary is not None:
                settings["max_features"] = vocabulary

            if hashing is not None:
                settings["hashing_features"] = hashing

            if svd is not None:
                settings["svd_components"] = svd

            configurations.append(settings)

    unique = {}

    for settings in configurations:
        key = json.dumps(
            settings,
            sort_keys=True,
        )

        unique[key] = settings

    return list(unique.values())


def build_command(
    args,
    representation,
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
        "--profile",
        args.model_profile,
        "--jobs",
        str(args.jobs),
        "--seed",
        str(seed),
        "--storage",
        args.storage,
    ]

    if representation["id"] != "R01":
        command.extend(
            [
                "--representation-config",
                json.dumps(representation),
            ]
        )

    if args.models:
        command.extend(
            [
                "--models",
                *args.models,
            ]
        )

    if args.allow_subsampling:
        command.append("--allow-subsampling")

    if args.dry_run:
        command.append("--dry-run")

    return command


def main():
    args = parse_args()

    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))

    configurations = build_configurations(
        args,
        config,
    )

    total = len(configurations) * len(args.seeds)

    failures = []
    started = time.perf_counter()

    print(f"[REPRESENTATIONS] {len(configurations)}")

    print(f"[BATCHES] {total}")

    batches = itertools.product(
        args.seeds,
        configurations,
    )

    for index, (
        seed,
        representation,
    ) in enumerate(batches, start=1):
        print(
            f"\n[PROGRESS] {index}/{total}",
            flush=True,
        )

        print(
            "[REPRESENTATION]",
            representation,
            flush=True,
        )

        command = build_command(
            args,
            representation,
            seed,
        )

        try:
            result = subprocess.run(
                command,
                cwd=ROOT,
                check=False,
            )

        except KeyboardInterrupt:
            raise SystemExit(130) from None

        if result.returncode in {130, -2}:
            raise SystemExit(130)

        if result.returncode != 0:
            failures.append(
                {
                    "representation": representation,
                    "seed": seed,
                    "returncode": result.returncode,
                }
            )

        print(
            "[ELAPSED]",
            f"{(time.perf_counter() - started) / 60:.2f} min",
        )

    print(
        json.dumps(
            {
                "total_batches": total,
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
