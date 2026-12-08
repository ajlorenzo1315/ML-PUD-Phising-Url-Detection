from itertools import combinations
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

SPLIT_DIR = ROOT / "data" / "processed" / "splits"

REPORT_DIR = ROOT / "results" / "splits"


DOMAIN_INDEPENDENT = {
    "S05",
    "S06",
    "S09",
    "S10",
    "S12",
    "S15",
}


def validate(path):
    name = path.parent.name

    frame = pd.read_parquet(path)

    report = json.loads(
        (REPORT_DIR / name / "summary.json").read_text(encoding="utf-8")
    )

    strategy = report["strategy"]

    if not frame["sample_id"].is_unique:
        raise ValueError("Sample identifiers overlap")

    expected = {
        "train",
        "validation",
        "test",
    }

    if set(frame["split"]) != expected:
        raise ValueError("Missing experimental partition")

    for split in expected:
        subset = frame[frame["split"] == split]

        if set(subset["label"]) != {0, 1}:
            raise ValueError(f"Invalid class coverage: {split}")

    independent = strategy in DOMAIN_INDEPENDENT or (
        strategy
        in {
            "S16",
            "S17",
            "S18",
        }
        and report["settings"].get("overlap_policy") == "independent"
    )

    for first_name, second_name in combinations(
        sorted(expected),
        2,
    ):
        first = frame[frame["split"] == first_name]

        second = frame[frame["split"] == second_name]

        if independent:
            shared = set(first["domain_group"]) & set(second["domain_group"])

            if shared:
                raise ValueError(f"Domain leakage: {first_name}/{second_name}")

        if strategy == "S03" or independent:
            shared = set(first["url_hash"]) & set(second["url_hash"])

            if shared:
                raise ValueError("URL leakage detected")

        if strategy == "S04":
            shared = set(first["hostname"]) & set(second["hostname"])

            if shared:
                raise ValueError("Hostname leakage detected")

    if strategy in {"S13", "S14", "S15"}:
        dates = pd.to_datetime(
            frame["collected_at"],
            errors="raise",
            utc=True,
        )

        train_max = dates[frame["split"] == "train"].max()

        val_min = dates[frame["split"] == "validation"].min()

        val_max = dates[frame["split"] == "validation"].max()

        test_min = dates[frame["split"] == "test"].min()

        if not (train_max < val_min and val_max < test_min):
            raise ValueError("Temporal leakage detected")

    official_test = frame["source"].eq("phreshphish") & frame["source_split"].eq("test")

    if (official_test & frame["split"].ne("test")).any():
        raise ValueError("Official test used for training")

    print(f"[OK] {name}")


def main():
    paths = sorted(SPLIT_DIR.glob("*/manifest.parquet"))

    if not paths:
        raise SystemExit("No split manifests found")

    failures = []

    for path in paths:
        try:
            validate(path)

        except Exception as error:
            print(f"[ERROR] {path.parent.name}: {error}")

            failures.append(path.parent.name)

    print(f"\n[VALIDATED] {len(paths) - len(failures)}/{len(paths)}")

    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
