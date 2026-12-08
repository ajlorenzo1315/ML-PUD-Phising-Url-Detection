import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]

CONFIG_PATH = ROOT / "configs/feature_selection.json"

BENCHMARK_SCRIPT = ROOT / "scripts/benchmark_ml.py"


def load_config():
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        default="all",
    )

    parser.add_argument(
        "--strategies",
        nargs="+",
        default=[f"S{i:02d}" for i in range(1, 19)],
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
        "--model-profile",
        default="all",
    )

    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
    )

    parser.add_argument(
        "--feature-profile",
        default="all",
    )

    parser.add_argument(
        "--feature-methods",
        nargs="+",
        default=None,
    )

    parser.add_argument(
        "--k",
        nargs="+",
        type=int,
        default=None,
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
        "--allow-subsampling",
        action="store_true",
    )

    parser.add_argument(
        "--force",
        action="store_true",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
    )

    return parser.parse_args()


def build_configurations(args, config):
    method_ids = args.feature_methods or config["profiles"][args.feature_profile]

    k_values = args.k or config["k_values"]

    configurations = []

    for method_id in dict.fromkeys(method_ids):
        if method_id not in config["methods"]:
            raise ValueError(f"Unknown method: {method_id}")

        method = config["methods"][method_id].copy()

        method["id"] = method_id

        if method.get("uses_k", False):
            for k in sorted(set(k_values)):
                if not 1 <= k < 38:
                    raise ValueError(f"Invalid K: {k}")

                configurations.append(
                    {
                        **method,
                        "k": k,
                    }
                )

        else:
            configurations.append(method)

    return configurations


def build_command(
    args,
    configuration,
    seed,
):
    command = [
        sys.executable,
        "-u",
        str(BENCHMARK_SCRIPT),
        "--dataset",
        args.dataset,
        "--strategies",
        *args.strategies,
        "--cleaning",
        args.cleaning,
        "--profile",
        args.model_profile,
        "--jobs",
        str(args.jobs),
        "--seed",
        str(seed),
        "--storage",
        args.storage,
    ]

    # Reuse the standard baseline configuration.
    if configuration["id"] != "F00":
        command.extend(
            [
                "--feature-config",
                json.dumps(configuration),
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

    if args.force:
        command.append("--force")

    if args.dry_run:
        command.append("--dry-run")

    return command


def main():
    args = parse_args()
    config = load_config()

    configurations = build_configurations(
        args,
        config,
    )

    total = len(configurations) * len(args.seeds)

    print(
        "\n=== FEATURE SELECTION BENCHMARK ===",
        flush=True,
    )

    print(f"[CONFIGURATIONS] {len(configurations)}")

    print(f"[DATASET] {args.dataset}")
    print(f"[CLEANING] {args.cleaning}")
    print(f"[MODEL PROFILE] {args.model_profile}")
    print(f"[BENCHMARK BATCHES] {total}")

    failures = []
    completed = 0

    started = time.perf_counter()

    for seed in args.seeds:
        for configuration in configurations:
            completed += 1

            method_id = configuration["id"]

            k = configuration.get(
                "k",
                "automatic",
            )

            print(
                f"\n[PROGRESS] {completed}/{total}",
                flush=True,
            )

            print(
                f"[METHOD] {method_id}",
                flush=True,
            )

            print(f"[K] {k}", flush=True)

            print(
                f"[SEED] {seed}",
                flush=True,
            )

            command = build_command(
                args,
                configuration,
                seed,
            )

            try:
                result = subprocess.run(
                    command,
                    cwd=ROOT,
                    check=False,
                )

            except KeyboardInterrupt:
                print("\n[INTERRUPTED] Completed runs remain saved.")

                raise SystemExit(130) from None

            if result.returncode == 130:
                raise SystemExit(130)

            if result.returncode != 0:
                failures.append(
                    {
                        "feature_method": method_id,
                        "k": k,
                        "seed": seed,
                        "returncode": result.returncode,
                    }
                )

            elapsed = time.perf_counter() - started

            print(f"[ELAPSED] {elapsed / 60:.2f} min")

    print("\n=== FINAL SUMMARY ===")

    print(
        json.dumps(
            {
                "batches": total,
                "successful_batches": (total - len(failures)),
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
