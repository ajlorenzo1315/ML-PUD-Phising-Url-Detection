import argparse
from datetime import UTC, datetime
import json
from pathlib import Path

import pandas as pd

from phishing.ml.legacy import (
    inspect_legacy_result,
)

ROOT = Path(__file__).resolve().parents[1]

RESULT_DIR = ROOT / "results/ml"

REPORT_DIR = ROOT / "results/migration"

CATALOG_PATH = ROOT / "results/registry/legacy_catalog.json"

CONFIG_PATH = ROOT / "configs/models.json"


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["audit", "legacy"],
        default="audit",
    )

    args = parser.parse_args()

    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    paths = sorted(RESULT_DIR.glob("*/metrics.json"))

    rows = []
    compatible = {}

    skipped_new = 0

    print("[MODE]", args.mode)
    print("[RESULTS FOUND]", len(paths))

    for index, path in enumerate(paths, start=1):
        print(f"[{index}/{len(paths)}] {path.parent.name}")

        try:
            report = json.loads(path.read_text(encoding="utf-8"))

            if report.get("fingerprint"):
                skipped_new += 1
                continue

            model_id = report["model_id"]

            candidate = inspect_legacy_result(
                path,
                config["models"][model_id],
            )

            compatible.setdefault(
                candidate["legacy_key"],
                [],
            ).append(candidate)

            rows.append(
                {
                    "run_id": candidate["run_id"],
                    "experiment_id": (candidate["experiment_id"]),
                    "model_id": model_id,
                    "status": "compatible",
                    "reason": None,
                    "historical_training_verified": False,
                }
            )

            print("[COMPATIBLE]")

        except Exception as error:
            rows.append(
                {
                    "run_id": path.parent.name,
                    "status": "rejected",
                    "reason": str(error),
                    "historical_training_verified": False,
                }
            )

            print(f"[REJECTED] {error}")

    frame = pd.DataFrame(
        rows,
        columns=[
            "run_id",
            "experiment_id",
            "model_id",
            "status",
            "reason",
            "historical_training_verified",
        ],
    )

    frame.to_csv(
        REPORT_DIR / "audit.csv",
        index=False,
    )

    summary = {
        "created_at": datetime.now(UTC).isoformat(),
        "mode": args.mode,
        "results_found": len(paths),
        "new_results_skipped": skipped_new,
        "legacy_results_inspected": len(frame),
        "compatible": int(frame["status"].eq("compatible").sum()),
        "rejected": int(frame["status"].eq("rejected").sum()),
        "historical_inputs_verified": False,
    }

    (REPORT_DIR / "summary.json").write_text(
        json.dumps(
            summary,
            indent=4,
        )
        + "\n",
        encoding="utf-8",
    )

    if args.mode == "legacy":
        CATALOG_PATH.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        catalog = {
            "schema_version": "1.0",
            "created_at": summary["created_at"],
            "verification": "legacy_compatible",
            "results": compatible,
        }

        temporary = CATALOG_PATH.with_suffix(".json.part")

        temporary.write_text(
            json.dumps(
                catalog,
                indent=4,
                allow_nan=False,
            )
            + "\n",
            encoding="utf-8",
        )

        temporary.replace(CATALOG_PATH)

        print(f"[CATALOG] {CATALOG_PATH}")

    print("\n=== MIGRATION SUMMARY ===")

    print(
        json.dumps(
            summary,
            indent=4,
        )
    )


if __name__ == "__main__":
    main()
