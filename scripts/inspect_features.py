import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from phishing.features import FEATURE_NAMES, FEATURE_SCHEMA_VERSION

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed" / FEATURE_SCHEMA_VERSION

REPORT_DIR = ROOT / "results" / "features" / FEATURE_SCHEMA_VERSION


def inspect_dataset(path):
    name = path.parent.name

    print(f"\n[DATASET] {name.upper()}")

    df = pd.read_parquet(path, columns=[*FEATURE_NAMES, "label"])

    X = df[FEATURE_NAMES]

    y = df["label"]

    if not y.isin([0, 1]).all():
        raise ValueError("Invalid classification labels")

    missing = X.isna().sum()

    infinite = np.isinf(X).sum()

    constant = [
        column for column in FEATURE_NAMES if X[column].nunique(dropna=False) <= 1
    ]

    description = X.describe().T

    description["missing"] = missing

    description["infinite"] = infinite

    description["unique_values"] = X.nunique()

    description["zero_ratio"] = X.eq(0).mean()

    description.to_csv(REPORT_DIR / f"{name}_statistics.csv")

    report = {
        "dataset": name,
        "samples": len(X),
        "features": len(X.columns),
        "legitimate": int(y.eq(0).sum()),
        "phishing": int(y.eq(1).sum()),
        "missing_values": int(missing.sum()),
        "infinite_values": int(infinite.sum()),
        "constant_features": constant,
    }

    print(json.dumps(report, indent=4))

    return report


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--dataset", default="all")

    args = parser.parse_args()

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    paths = sorted(DATA_DIR.glob("*/features.parquet"))

    if args.dataset != "all":
        paths = [path for path in paths if path.parent.name == args.dataset]

    if not paths:
        raise SystemExit("No feature matrices found")

    reports = [inspect_dataset(path) for path in paths]

    pd.DataFrame(reports).to_csv(REPORT_DIR / "quality_summary.csv", index=False)


if __name__ == "__main__":
    main()
