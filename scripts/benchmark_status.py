import argparse

import pandas as pd

from phishing.ml.experiment_registry import ExperimentRegistry


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--status",
        choices=[
            "pending",
            "running",
            "completed",
            "failed",
            "interrupted",
        ],
        default=None,
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=20,
    )

    args = parser.parse_args()

    registry = ExperimentRegistry()

    summary = registry.summary()

    total = sum(summary.values())

    completed = summary.get(
        "completed",
        0,
    )

    legacy_reused = summary.get(
        "legacy_reused",
        0,
    )

    resolved = completed + legacy_reused

    print("\n=== EXPERIMENT REGISTRY ===")

    print(f"Total: {total}")

    for name in [
        "pending",
        "running",
        "completed",
        "failed",
        "interrupted",
    ]:
        print(f"{name:15s}: {summary.get(name, 0)}")

    if total:
        progress = resolved / total

        width = 40

        filled = int(progress * width)

        bar = "#" * filled + "-" * (width - filled)

        print(f"\n[{bar}] {progress:.2%}")

    records = registry.list_experiments(args.status)

    if not records:
        return

    frame = pd.DataFrame(records)

    columns = [
        "experiment_id",
        "model_id",
        "seed",
        "status",
        "attempts",
        "duration_seconds",
        "error",
    ]

    print(frame[columns].tail(args.limit).to_string(index=False))


if __name__ == "__main__":
    main()
