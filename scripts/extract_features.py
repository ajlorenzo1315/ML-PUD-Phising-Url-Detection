import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from phishing.features import FEATURE_NAMES, FEATURE_SCHEMA_VERSION, extract_features

ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = ROOT / "data" / "interim"

OUTPUT_DIR = ROOT / "data" / "processed" / FEATURE_SCHEMA_VERSION

REPORT_DIR = ROOT / "results" / "features" / FEATURE_SCHEMA_VERSION


METADATA_COLUMNS = [
    "sample_id",
    "url_hash",
    "label",
    "source",
    "source_version",
    "source_split",
    "source_row",
    "source_id",
    "domain_group",
    "collected_at",
]


NORMALIZATION_COLUMNS = [
    "url_normalized",
    "hostname",
    "public_suffix",
    "subdomain",
    "scheme_missing",
]


FLOAT_FEATURES = {
    "ratio_digits_url",
    "ratio_digits_host",
    "entropy_url",
    "entropy_host",
}


OUTPUT_SCHEMA = pa.schema(
    [
        pa.field(
            name,
            pa.int8()
            if name == "label"
            else pa.int64()
            if name == "source_row"
            else pa.string(),
        )
        for name in METADATA_COLUMNS
    ]
    + [
        pa.field(name, pa.float64() if name in FLOAT_FEATURES else pa.int64())
        for name in FEATURE_NAMES
    ]
)


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(65536), b""):
            digest.update(chunk)

    return digest.hexdigest()


def process_dataset(name, batch_size):
    input_path = INPUT_DIR / name / "standardized.parquet"

    if not input_path.is_file():
        raise FileNotFoundError(input_path)

    output_dir = OUTPUT_DIR / name

    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "features.parquet"

    temporary = output_dir / "features.parquet.part"

    parquet_file = pq.ParquetFile(input_path)

    available_columns = set(parquet_file.schema_arrow.names)

    required_columns = set(METADATA_COLUMNS) | set(NORMALIZATION_COLUMNS) | {"url_raw"}

    # Older standardized schemas may lack source_id.
    required_columns.discard("source_id")

    missing = required_columns - available_columns

    if missing:
        raise ValueError(f"Missing input columns: {missing}")

    selected_columns = sorted(required_columns | ({"source_id"} & available_columns))

    total_rows = parquet_file.metadata.num_rows

    processed_rows = 0

    start = time.perf_counter()

    print(f"\n[DATASET] {name.upper()}")
    print(f"[ROWS] {total_rows}")
    print(f"[FEATURES] {len(FEATURE_NAMES)}")

    try:
        with pq.ParquetWriter(temporary, OUTPUT_SCHEMA, compression="zstd") as writer:
            for batch in parquet_file.iter_batches(
                batch_size=batch_size, columns=selected_columns
            ):
                df = batch.to_pandas()

                records = []

                for row in df.to_dict("records"):
                    metadata = {key: row[key] for key in NORMALIZATION_COLUMNS}

                    features = extract_features(row["url_raw"], normalized=metadata)

                    if not all(np.isfinite(value) for value in features.values()):
                        raise ValueError(
                            f"Non-finite feature detected at sample {row['sample_id']}"
                        )

                    record = {key: row.get(key) for key in METADATA_COLUMNS}

                    records.append({**record, **features})

                table = pa.Table.from_pylist(records, schema=OUTPUT_SCHEMA)

                writer.write_table(table)

                processed_rows += len(records)

                print(f"[PROGRESS] {processed_rows}/{total_rows}")

        if processed_rows != total_rows:
            raise RuntimeError("Input/output row count mismatch")

        temporary.replace(output_path)

    finally:
        temporary.unlink(missing_ok=True)

    elapsed = time.perf_counter() - start

    report = {
        "dataset": name,
        "feature_schema_version": (FEATURE_SCHEMA_VERSION),
        "input_rows": total_rows,
        "output_rows": processed_rows,
        "number_of_features": len(FEATURE_NAMES),
        "features": FEATURE_NAMES,
        "metadata_columns": METADATA_COLUMNS,
        "processing_seconds": elapsed,
        "rows_per_second": (processed_rows / elapsed if elapsed > 0 else None),
        "input_sha256": sha256_file(input_path),
        "output_sha256": sha256_file(output_path),
        "output_size_bytes": (output_path.stat().st_size),
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    report_path = REPORT_DIR / f"{name}.json"

    report_path.write_text(json.dumps(report, indent=4) + "\n", encoding="utf-8")

    print(f"[TIME] {elapsed:.2f} seconds")

    print(f"[OK] {output_path}")

    return report


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--dataset", default="all")

    parser.add_argument("--batch-size", type=int, default=25000)

    args = parser.parse_args()

    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")

    available = sorted(
        path.parent.name for path in INPUT_DIR.glob("*/standardized.parquet")
    )

    if not available:
        raise SystemExit("No standardized datasets found")

    selected = available if args.dataset == "all" else [args.dataset]

    reports = []

    failures = []

    for name in selected:
        try:
            report = process_dataset(name, args.batch_size)

            reports.append(report)

        except Exception as error:
            print(f"[ERROR] {name}: {error}")

            failures.append(name)

    summary = {
        "feature_schema_version": (FEATURE_SCHEMA_VERSION),
        "datasets": reports,
        "failed_datasets": failures,
        "total_samples": sum(report["output_rows"] for report in reports),
        "total_features": len(FEATURE_NAMES),
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    (REPORT_DIR / "summary.json").write_text(
        json.dumps(summary, indent=4) + "\n", encoding="utf-8"
    )

    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
