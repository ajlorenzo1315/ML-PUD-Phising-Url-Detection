import argparse
import json
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "datasets_legacy.json"
OUTPUT_DIR = ROOT / "results" / "datasets"

TIMEOUT = (15, 120)


def discover_mendeley(name, config):
    url = f"https://data.mendeley.com/public-api/datasets/{config['dataset_id']}/files"

    response = requests.get(
        url,
        params={"folder_id": "root", "version": config["version"]},
        headers={"Accept": "application/json", "User-Agent": "ML-PUD/1.0"},
        timeout=TIMEOUT,
    )

    response.raise_for_status()

    payload = response.json()

    if not isinstance(payload, list):
        raise RuntimeError(f"Unexpected API response: {payload}")

    files = []

    for item in payload:
        content = item.get("content_details") or {}

        metadata = {
            "filename": item.get("filename"),
            "file_id": item.get("id"),
            "size": content.get("size", item.get("size")),
            "sha256": content.get("sha256_hash"),
            "content_type": content.get("content_type"),
            "status": item.get("status"),
        }

        files.append(metadata)

        print(f"\n[FILE] {metadata['filename']}")
        print(f"  Size: {metadata['size']}")
        print(f"  SHA256: {metadata['sha256']}")
        print(f"  Type: {metadata['content_type']}")

    report = {
        "dataset": name,
        "version": config["version"],
        "repository": config["repository"],
        "files": files,
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output = OUTPUT_DIR / f"{name}_files.json"

    output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\n[OK] Report saved: {output}")


def main():
    configs = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))["datasets"]

    supported = {
        name: config
        for name, config in configs.items()
        if config["repository"] == "mendeley"
    }

    parser = argparse.ArgumentParser()

    parser.add_argument("--dataset", choices=["all", *supported.keys()], default="all")

    args = parser.parse_args()

    selected = supported.keys() if args.dataset == "all" else [args.dataset]

    failures = []

    for name in selected:
        print(f"\n[DATASET] {name.upper()}")

        try:
            discover_mendeley(name, supported[name])

        except Exception as error:
            print(f"[ERROR] {name}: {error}")
            failures.append(name)

    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
