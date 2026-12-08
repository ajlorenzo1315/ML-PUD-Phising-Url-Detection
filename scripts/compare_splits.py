import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

REPORT_DIR = ROOT / "results" / "splits"


def main():
    rows = []

    for path in sorted(REPORT_DIR.glob("*/summary.json")):
        report = json.loads(path.read_text(encoding="utf-8"))

        settings = report["settings"]

        partitions = {item["split"]: item for item in report["partitions"]}

        train = partitions["train"]
        validation = partitions["validation"]
        test = partitions["test"]

        overlap = next(
            item
            for item in report["overlap"]
            if (
                item["first_partition"] == "train"
                and item["second_partition"] == "test"
            )
        )

        total = report["total_samples"]

        global_ratio = sum(item["phishing"] for item in partitions.values()) / total

        rows.append(
            {
                "experiment": report["experiment_id"],
                "strategy": report["strategy"],
                "method": settings["method"],
                "dataset": settings["dataset"],
                "target": settings.get("target"),
                "seed": settings["seed"],
                "cleaning": settings["cleaning"],
                "fold": settings.get("fold"),
                "total_samples": total,
                "train_samples": train["samples"],
                "validation_samples": (validation["samples"]),
                "test_samples": test["samples"],
                "train_ratio": (train["samples"] / total),
                "validation_ratio": (validation["samples"] / total),
                "test_ratio": (test["samples"] / total),
                "train_phishing_ratio": (train["phishing_ratio"]),
                "test_phishing_ratio": (test["phishing_ratio"]),
                "class_balance_error": abs(test["phishing_ratio"] - global_ratio),
                "train_unique_domains": (train["unique_domains"]),
                "test_unique_domains": (test["unique_domains"]),
                "shared_samples": (overlap["shared_samples"]),
                "shared_urls": (overlap["shared_urls"]),
                "shared_hostnames": (overlap["shared_hostnames"]),
                "shared_domains": (overlap["shared_domains"]),
                "domain_jaccard": (overlap["domains_jaccard"]),
                "unseen_domain_ratio": (overlap["unseen_domain_ratio"]),
                "unseen_url_ratio": (overlap["unseen_url_ratio"]),
                "generation_seconds": report["generation_seconds"],
            }
        )

    if not rows:
        raise SystemExit("No split experiments found")

    comparison = pd.DataFrame(rows)

    comparison.to_csv(
        REPORT_DIR / "comparison.csv",
        index=False,
    )

    print("\n=== SPLIT COMPARISON ===")

    print(
        comparison[
            [
                "strategy",
                "dataset",
                "train_samples",
                "test_samples",
                "shared_urls",
                "shared_domains",
                "unseen_domain_ratio",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
