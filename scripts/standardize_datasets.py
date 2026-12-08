import argparse
import json
from pathlib import Path

import pandas as pd

from phishing.standardization import standardize_dataset

ROOT = Path(__file__).resolve().parents[1]

CONFIG_PATH = ROOT / "configs" / "datasets_legacy.json"

RAW_DIR = ROOT / "data" / "raw"

INTERIM_DIR = ROOT / "data" / "interim"

REPORT_DIR = ROOT / "results" / "standardization"


def load_config():
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))["datasets"]


def get_input_files(name, config):
    directory = RAW_DIR / name

    if name == "phreshphish":
        return [
            (directory / "train_full.csv", "train"),
            (directory / "test_full.csv", "test"),
        ]

    return [(directory / config["filename"], "unspecified")]


def save_report(report, path):
    path.write_text(
        json.dumps(report, indent=4, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def process_dataset(name, config):
    print(f"\n[DATASET] {name.upper()}")

    frames = []
    rejected_frames = []
    reports = []

    for path, split in get_input_files(name, config):
        if not path.is_file():
            raise FileNotFoundError(path)

        print(f"[INPUT] {path.name}")
        print(f"[SPLIT] {split}")

        standardized, rejected, report = standardize_dataset(
            path, name, config, source_split=split
        )

        frames.append(standardized)
        rejected_frames.append(rejected)
        reports.append(report)

        print("[INPUT ROWS]", report["input_rows"])
        print("[ACCEPTED]", report["accepted_rows"])
        print("[REJECTED]", report["rejected_rows"])

    combined = pd.concat(frames, ignore_index=True)

    rejected = pd.concat(rejected_frames, ignore_index=True)

    output_dir = INTERIM_DIR / name

    output_dir.mkdir(parents=True, exist_ok=True)

    combined.to_parquet(output_dir / "standardized.parquet", index=False)

    rejected.to_parquet(output_dir / "rejected.parquet", index=False)

    save_report(
        {
            "dataset": name,
            "total_input": sum(report["input_rows"] for report in reports),
            "total_accepted": len(combined),
            "total_rejected": len(rejected),
            "partitions": reports,
        },
        REPORT_DIR / f"{name}.json",
    )

    print(f"[OK] {name} standardized")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--dataset", default="all")

    args = parser.parse_args()

    configs = load_config()

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    selected = list(configs) if args.dataset == "all" else [args.dataset]

    failures = []

    for name in selected:
        try:
            process_dataset(name, configs[name])

        except Exception as error:
            print(f"[ERROR] {name}: {error}")
            failures.append(name)

    if failures:
        print("[FAILED]", failures)

        raise SystemExit(1)


if __name__ == "__main__":
    main()
