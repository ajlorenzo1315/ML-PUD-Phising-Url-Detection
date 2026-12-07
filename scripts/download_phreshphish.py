import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]

REPOSITORY = "phreshphish/phreshphish"

OUTPUT_DIR = ROOT / "data" / "raw" / "phreshphish"

COLUMNS = ["sha256", "url", "label", "date"]

EXPECTED = {"train": 498255, "test": 168060}


def calculate_sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(65536), b""):
            digest.update(chunk)

    return digest.hexdigest()


def resolve_revision(revision):
    api = HfApi()

    information = api.dataset_info(REPOSITORY, revision=revision)

    return information.sha


def download_split(split, revision, limit):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    mode = "full" if limit is None else f"preview_{limit}"

    destination = OUTPUT_DIR / f"{split}_{mode}.csv"

    temporary = destination.with_suffix(".csv.part")

    manifest_path = destination.with_suffix(".manifest.json")

    print(f"[DATASET] {REPOSITORY}")
    print(f"[SPLIT] {split}")
    print(f"[REVISION] {revision}")
    print(f"[MODE] {mode}")

    dataset = load_dataset(
        REPOSITORY, split=split, revision=revision, streaming=True, columns=COLUMNS
    )

    if limit is not None:
        dataset = dataset.take(limit)

    counts = Counter()

    rows = 0

    try:
        with temporary.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=COLUMNS)

            writer.writeheader()

            for row in dataset:
                label = row["label"]

                if label not in {"benign", "phish"}:
                    raise ValueError(f"Unexpected label: {label}")

                writer.writerow({column: row[column] for column in COLUMNS})

                counts[label] += 1

                rows += 1

                if rows % 10000 == 0:
                    print(f"[PROGRESS] {split}: {rows:,} records")

        if limit is not None:
            expected = min(limit, EXPECTED[split])

        else:
            expected = EXPECTED[split]

        if rows != expected:
            raise ValueError(f"Expected {expected} records, obtained {rows}.")

        manifest = {
            "dataset": REPOSITORY,
            "repository_revision": revision,
            "split": split,
            "mode": mode,
            "limit": limit,
            "rows": rows,
            "columns": COLUMNS,
            "label_counts": dict(counts),
            "sha256": calculate_sha256(temporary),
            "size_bytes": temporary.stat().st_size,
            "acquired_at": datetime.now(timezone.utc).isoformat(),
            "contains_html": False,
            "representation": "url_metadata_projection",
            "license": "CC-BY-4.0",
        }

        temporary.replace(destination)

        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        print(f"[OK] Saved: {destination}")
        print(f"[ROWS] {rows}")
        print(f"[LABELS] {dict(counts)}")

    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description="Acquire PhreshPhish URL metadata")

    parser.add_argument("--split", choices=["train", "test", "all"], default="all")

    parser.add_argument(
        "--limit", type=int, default=10000, help="Maximum records per split"
    )

    parser.add_argument("--full", action="store_true")

    parser.add_argument(
        "--revision", default="main", help="Repository commit SHA or revision"
    )

    args = parser.parse_args()

    if args.limit <= 0:
        parser.error("--limit must be positive")

    revision = resolve_revision(args.revision)

    print(f"[PINNED REVISION] {revision}")

    splits = ["train", "test"] if args.split == "all" else [args.split]

    limit = None if args.full else args.limit

    for split in splits:
        download_split(split, revision, limit)


if __name__ == "__main__":
    main()
