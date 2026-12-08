import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

INTERIM_DIR = ROOT / "data" / "interim"

REPORT_DIR = ROOT / "results" / "standardization"


def main():
    files = sorted(INTERIM_DIR.glob("*/standardized.parquet"))

    if not files:
        raise SystemExit("No standardized datasets found")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    columns = ["url_hash", "label", "source", "source_split", "domain_group"]

    df = pd.concat(
        [pd.read_parquet(file, columns=columns) for file in files], ignore_index=True
    )

    print("\n=== DATASET DISTRIBUTION ===")

    distribution = pd.crosstab(df["source"], df["label"]).reindex(
        columns=[0, 1], fill_value=0
    )

    distribution.columns = ["legitimate", "phishing"]

    distribution["total"] = distribution.sum(axis=1)

    print(distribution)

    distribution.to_csv(REPORT_DIR / "class_distribution.csv")

    labels_per_url = df.groupby("url_hash")["label"].nunique()

    conflicts = labels_per_url[labels_per_url > 1].index

    conflicting_rows = df[df["url_hash"].isin(conflicts)]

    conflicting_rows.to_parquet(REPORT_DIR / "label_conflicts.parquet", index=False)

    sources = sorted(df["source"].unique())

    url_sets = {name: set(df.loc[df["source"] == name, "url_hash"]) for name in sources}

    domain_sets = {
        name: set(df.loc[df["source"] == name, "domain_group"]) for name in sources
    }

    url_overlap = pd.DataFrame(index=sources, columns=sources, dtype="int64")

    domain_overlap = url_overlap.copy()

    for first in sources:
        for second in sources:
            url_overlap.loc[first, second] = len(url_sets[first] & url_sets[second])

            domain_overlap.loc[first, second] = len(
                domain_sets[first] & domain_sets[second]
            )

    url_overlap.astype("int64").to_csv(REPORT_DIR / "url_overlap.csv")

    domain_overlap.astype("int64").to_csv(REPORT_DIR / "domain_overlap.csv")

    official_split_overlap = {}

    for name in sources:
        subset = df[df["source"] == name]

        train = subset[subset["source_split"] == "train"]

        test = subset[subset["source_split"] == "test"]

        if not train.empty and not test.empty:
            official_split_overlap[name] = {
                "shared_urls": len(set(train["url_hash"]) & set(test["url_hash"])),
                "shared_domains": len(
                    set(train["domain_group"]) & set(test["domain_group"])
                ),
            }

    report = {
        "total_samples": len(df),
        "unique_urls": int(df["url_hash"].nunique()),
        "unique_domains": int(df["domain_group"].nunique()),
        "duplicate_url_rows": int(df["url_hash"].duplicated().sum()),
        "conflicting_urls": len(conflicts),
        "conflicting_rows": len(conflicting_rows),
        "legitimate_samples": int(df["label"].eq(0).sum()),
        "phishing_samples": int(df["label"].eq(1).sum()),
        "official_split_overlap": official_split_overlap,
    }

    (REPORT_DIR / "global_audit.json").write_text(
        json.dumps(report, indent=4) + "\n", encoding="utf-8"
    )

    print("\n=== URL OVERLAP ===")
    print(url_overlap)

    print("\n=== DOMAIN OVERLAP ===")
    print(domain_overlap)

    print("\n=== GLOBAL AUDIT ===")
    print(json.dumps(report, indent=4))


if __name__ == "__main__":
    main()
