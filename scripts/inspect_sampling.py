"""Inspect training sampling policies without fitting models."""

from __future__ import annotations

import argparse
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import pandas as pd

from phishing.ml.learning.diagnostics import (
    describe_training_subset,
)
from phishing.ml.learning.policies import (
    IncompatibleSamplingPolicy,
    load_sampling_policies,
    sample_training_partition,
)
from phishing.ml.learning.sampling import (
    IncompatibleLearningSize,
    load_learning_configurations,
)

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_LEARNING = ROOT / "configs/learning_curves.json"

DEFAULT_SAMPLING = ROOT / "configs/sampling.json"

DEFAULT_OUTPUT = ROOT / "results/learning_curves/sampling"


def parse_args():
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(
        description=("Inspect ML-PUD training sampling policies")
    )

    parser.add_argument(
        "--train-parquet",
        type=Path,
        required=True,
        help="Parquet containing only the outer training partition",
    )

    parser.add_argument(
        "--learning-config",
        type=Path,
        default=DEFAULT_LEARNING,
    )

    parser.add_argument(
        "--sampling-config",
        type=Path,
        default=DEFAULT_SAMPLING,
    )

    parser.add_argument(
        "--learning",
        nargs="+",
        default=["all"],
    )

    parser.add_argument(
        "--sampling",
        nargs="+",
        default=["all"],
    )

    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[42],
    )

    parser.add_argument(
        "--minimum-samples-per-class",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
    )

    return parser.parse_args()


def select_configurations(
    configurations: dict,
    selected: list[str],
) -> list:
    """Resolve explicit identifiers or all configurations."""

    if selected == ["all"]:
        return list(configurations.values())

    unknown = set(selected).difference(configurations)

    if unknown:
        raise ValueError(f"Unknown configurations: {sorted(unknown)}")

    return [configurations[key] for key in dict.fromkeys(selected)]


def main():
    """Execute sampling inspection experiments."""

    args = parse_args()

    args.output.mkdir(
        parents=True,
        exist_ok=True,
    )

    learning_configurations = load_learning_configurations(args.learning_config)

    sampling_policies = load_sampling_policies(args.sampling_config)

    learning = select_configurations(
        learning_configurations,
        args.learning,
    )

    sampling = select_configurations(
        sampling_policies,
        args.sampling,
    )

    dataframe = pd.read_parquet(args.train_parquet)

    if dataframe.empty:
        raise SystemExit("Empty training partition")

    if "label" not in dataframe.columns:
        raise SystemExit("Training partition has no label column")

    # Reject known non-training partitions when present.
    if "partition" in dataframe.columns:
        partitions = set(
            dataframe["partition"].dropna().astype(str).str.lower().unique()
        )

        if partitions != {"train"}:
            raise SystemExit("Expected only outer training samples")

    seeds = list(dict.fromkeys(args.seeds))

    experiments = list(
        product(
            learning,
            sampling,
            seeds,
        )
    )

    print(f"[TRAIN] {len(dataframe):,}")
    print(f"[LEARNING] {len(learning)}")
    print(f"[SAMPLING] {len(sampling)}")
    print(f"[SEEDS] {len(seeds)}")
    print(f"[EXPERIMENTS] {len(experiments)}")

    results = []

    for index, experiment in enumerate(
        experiments,
        start=1,
    ):
        size, policy, seed = experiment

        record = {
            "learning_id": size.id,
            "sampling_id": policy.id,
            "sampling_name": policy.name,
            "sampling_seed": seed,
            "status": "pending",
        }

        start = perf_counter()

        try:
            subset, metadata = sample_training_partition(
                dataframe,
                learning=size,
                policy=policy,
                seed=seed,
                minimum_samples_per_class=(args.minimum_samples_per_class),
            )

            sampling_time = perf_counter() - start

            diagnostics = describe_training_subset(
                dataframe,
                subset,
            )

            record.update(metadata)

            record.update(diagnostics)

            record["sampling_time_s"] = sampling_time

            record["status"] = "completed"

            print(
                f"[{index}/{len(experiments)}] "
                f"{size.id} {policy.id} "
                f"seed={seed} "
                f"n={len(subset):,} "
                f"phishing="
                f"{diagnostics['phishing_rate']:.4f}"
            )

        except (
            IncompatibleLearningSize,
            IncompatibleSamplingPolicy,
        ) as exc:
            record["status"] = "skipped"

            record["reason"] = str(exc)

            print(f"[{index}/{len(experiments)}] [SKIP] {size.id} {policy.id}: {exc}")

        record["inspection_time_s"] = perf_counter() - start

        results.append(record)

        # Incremental results reduce data loss if interrupted.
        pd.DataFrame(results).to_csv(
            args.output / "sampling_results.csv",
            index=False,
        )

    result = pd.DataFrame(results)

    completed = result[result["status"] == "completed"].copy()

    skipped = result[result["status"] == "skipped"].copy()

    completed.to_csv(
        args.output / "sampling_completed.csv",
        index=False,
    )

    skipped.to_csv(
        args.output / "sampling_skipped.csv",
        index=False,
    )

    if not completed.empty:
        diagnostic_columns = [
            "effective_train_size",
            "phishing_rate",
            "imbalance_ratio",
            "unique_domains",
            "domains_coverage",
            "unique_sources",
            "sources_coverage",
            "sampling_time_s",
        ]

        available_columns = [
            column for column in diagnostic_columns if column in completed.columns
        ]

        summary = completed.groupby(
            [
                "learning_id",
                "sampling_id",
                "sampling_name",
            ]
        )[available_columns].agg(["mean", "std", "min", "max"])

        summary.columns = [
            f"{metric}_{statistic}" for metric, statistic in summary.columns
        ]

        summary.reset_index().to_csv(
            args.output / "sampling_summary.csv",
            index=False,
        )

    else:
        pd.DataFrame(
            columns=[
                "learning_id",
                "sampling_id",
                "sampling_name",
            ]
        ).to_csv(
            args.output / "sampling_summary.csv",
            index=False,
        )

    report = {
        "training_file": str(args.train_parquet),
        "original_train_size": len(dataframe),
        "learning_configurations": len(learning),
        "sampling_policies": len(sampling),
        "seeds": seeds,
        "experiments": len(experiments),
        "completed": len(completed),
        "skipped": len(skipped),
    }

    (args.output / "sampling_report.json").write_text(
        json.dumps(
            report,
            indent=4,
        ),
        encoding="utf-8",
    )

    print("\n=== SAMPLING INSPECTION ===")

    for key, value in report.items():
        print(f"{key}: {value}")

    print(f"[OUTPUT] {args.output}")


if __name__ == "__main__":
    main()
