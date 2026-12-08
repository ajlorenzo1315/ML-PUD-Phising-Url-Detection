import argparse
import hashlib
import json
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "datasets_legacy.json"

TIMEOUT = (15, 120)

LARGE_FILE_LIMIT = 100 * 1024 * 1024


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(65536), b""):
            digest.update(chunk)

    return digest.hexdigest()


def get_remote_files(config):
    endpoint = (
        f"https://data.mendeley.com/public-api/datasets/{config['dataset_id']}/files"
    )

    response = requests.get(
        endpoint,
        params={"folder_id": "root", "version": config["version"]},
        headers={"Accept": "application/json", "User-Agent": "ML-PUD/1.0"},
        timeout=TIMEOUT,
    )

    response.raise_for_status()

    files = response.json()

    if not isinstance(files, list):
        raise RuntimeError(f"Unexpected response: {files}")

    return files


def verify_file(path, expected_size, expected_hash):
    if path.stat().st_size != expected_size:
        raise ValueError(f"Invalid file size: {path.name}")

    if sha256_file(path) != expected_hash:
        raise ValueError(f"Invalid SHA-256: {path.name}")

    print(f"[OK] Integrity verified: {path.name}")


def download_resource(item, output_dir, local_dir=None):
    filename = item["filename"]

    if Path(filename).name != filename:
        raise ValueError("Invalid resource filename")

    metadata = item["content_details"]

    expected_hash = metadata["sha256_hash"]
    expected_size = metadata["size"]

    destination = output_dir / filename

    if destination.exists():
        verify_file(destination, expected_size, expected_hash)

        print(f"[SKIP] Existing file: {filename}")

        return

    temporary = output_dir / (filename + ".part")

    print(f"[RESOURCE] {filename}")
    print(f"[SIZE] {expected_size} bytes")

    try:
        if local_dir is not None:
            import shutil

            local_file = local_dir / filename

            shutil.copyfile(local_file, temporary)

        else:
            with requests.get(
                metadata["download_url"], stream=True, timeout=TIMEOUT
            ) as response:
                response.raise_for_status()

                with temporary.open("wb") as file:
                    for chunk in response.iter_content(chunk_size=65536):
                        if chunk:
                            file.write(chunk)

        verify_file(temporary, expected_size, expected_hash)

        temporary.replace(destination)

        print(f"[OK] Saved: {destination}")

    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description="ML-PUD research resource downloader")

    parser.add_argument("--dataset", required=True)

    parser.add_argument("--include-large", action="store_true")

    parser.add_argument("--file", help="Download only a specific resource")

    parser.add_argument(
        "--local-dir", type=Path, help="Import resources from a local directory"
    )

    args = parser.parse_args()

    configs = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))["datasets"]

    config = configs[args.dataset]

    if config["repository"] != "mendeley":
        raise ValueError("Only Mendeley repositories are supported.")

    files = get_remote_files(config)

    output_dir = ROOT / "data" / "resources" / args.dataset

    output_dir.mkdir(parents=True, exist_ok=True)

    failures = []
    matched = 0

    for item in files:
        filename = item["filename"]

        if args.file and filename != args.file:
            continue

        matched += 1

        if filename == config.get("filename"):
            print(f"[SKIP] Main dataset: {filename}")

            continue

        size = item["content_details"]["size"]

        if size > LARGE_FILE_LIMIT and not args.include_large:
            print(f"[SKIP] Large file: {filename}")

            continue

        try:
            download_resource(item, output_dir, local_dir=args.local_dir)

        except Exception as error:
            print(f"[ERROR] {filename}: {error}")

            failures.append(filename)

    if args.file and matched == 0:
        raise SystemExit("Resource not found.")

    if failures:
        print("\n[FAILED RESOURCES]")

        for filename in failures:
            print(filename)

        raise SystemExit(1)


if __name__ == "__main__":
    main()
