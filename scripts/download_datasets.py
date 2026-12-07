import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import zipfile

import requests

from phishing.datasets import read_dataset

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "datasets.json"
RAW_DIR = ROOT / "data" / "raw"

TIMEOUT = (15, 120)


def load_config():
    with CONFIG_PATH.open(encoding="utf-8") as file:
        return json.load(file)["datasets"]


def calculate_sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(65536), b""):
            digest.update(chunk)

    return digest.hexdigest()


def download_file(url, destination):
    print(f"[DOWNLOAD] {url}")

    with requests.get(url, stream=True, timeout=TIMEOUT) as response:
        response.raise_for_status()

        with destination.open("wb") as file:
            for chunk in response.iter_content(chunk_size=65536):
                if chunk:
                    file.write(chunk)


def verify_integrity(path, config):
    expected_size = config.get("expected_size")
    expected_hash = config.get("expected_sha256")

    if expected_size is not None:
        actual_size = path.stat().st_size

        if actual_size != expected_size:
            raise ValueError(
                f"Size mismatch: expected {expected_size}, obtained {actual_size}"
            )

        print("[OK] File size verified.")

    if expected_hash:
        actual_hash = calculate_sha256(path)

        if actual_hash.lower() != expected_hash.lower():
            raise ValueError("SHA-256 checksum mismatch.")

        print("[OK] Reference SHA-256 verified.")


def download_from_mirrors(config, destination):
    mirrors = config.get("mirrors", [])

    if not mirrors:
        raise RuntimeError("No alternative download sources configured.")

    if not config.get("expected_sha256"):
        raise RuntimeError("Mirror downloads require a reference SHA-256.")

    errors = []

    for url in mirrors:
        try:
            print(f"[MIRROR] Trying: {url}")

            download_file(url, destination)

            verify_integrity(destination, config)

            print("[OK] Mirror download verified.")

            return url

        except Exception as error:
            print(f"[WARNING] Mirror failed: {error}")

            errors.append(str(error))

            destination.unlink(missing_ok=True)

    raise RuntimeError("All alternative sources failed: " + "; ".join(errors))


def download_with_fallback(config, destination):
    repository = config["repository"]

    try:
        if repository == "mendeley":
            download_mendeley(config, destination)

        elif repository == "uci":
            download_uci(config, destination)

        else:
            raise ValueError(f"Unsupported repository: {repository}")

        verify_integrity(destination, config)

        return {"method": "official_download", "source": config["source_url"]}

    except Exception as error:
        print(f"[WARNING] Official download failed: {error}")

        destination.unlink(missing_ok=True)

        print("[INFO] Trying alternative sources...")

        mirror_url = download_from_mirrors(config, destination)

        return {"method": "mirror_download", "source": mirror_url}


def download_mendeley(config, destination):
    """
    Download a specific dataset version from Mendeley Data
    and verify its integrity using the official SHA-256 hash.
    """

    dataset_id = config["dataset_id"]

    api_url = f"https://data.mendeley.com/public-api/datasets/{dataset_id}/files"

    params = {"folder_id": "root", "version": config["version"]}

    response = requests.get(
        api_url,
        params=params,
        headers={"Accept": "application/json", "User-Agent": "ML-PUD/1.0"},
        timeout=TIMEOUT,
    )

    response.raise_for_status()

    files = response.json()

    if not isinstance(files, list):
        raise RuntimeError(f"Unexpected Mendeley response: {files}")

    print(f"[API] Files found: {len(files)}")

    for item in files:
        if item.get("filename") != config["filename"]:
            continue

        content = item["content_details"]

        download_url = content["download_url"]
        expected_hash = content["sha256_hash"]
        expected_size = content["size"]

        print(f"[FILE] {item['filename']}")
        print(f"[SIZE] {expected_size} bytes")

        # Download the dataset
        download_file(download_url, destination)

        # Verify file size
        actual_size = destination.stat().st_size

        if actual_size != expected_size:
            raise RuntimeError(
                f"File size mismatch: expected {expected_size}, obtained {actual_size}"
            )

        print("[OK] File size verified.")

        # Verify official SHA-256 checksum
        actual_hash = calculate_sha256(destination)

        if actual_hash.lower() != expected_hash.lower():
            raise RuntimeError("SHA-256 checksum mismatch.")

        print("[OK] Official SHA-256 verified.")
        print(f"[SHA256] {actual_hash}")

        return

    raise FileNotFoundError(f"Dataset file not found: {config['filename']}")


def download_uci(config, destination):
    with tempfile.TemporaryDirectory() as temp_dir:
        zip_path = Path(temp_dir) / "dataset.zip"

        download_file(config["download_url"], zip_path)

        with zipfile.ZipFile(zip_path) as archive:
            members = [
                name
                for name in archive.namelist()
                if Path(name).name == config["filename"]
            ]

            if len(members) != 1:
                raise RuntimeError("Expected exactly one matching CSV.")

            with archive.open(members[0]) as source:
                with destination.open("wb") as target:
                    shutil.copyfileobj(source, target)


def validate_dataset(path, config):
    verify_integrity(path, config)

    # Use the configured filename because temporary
    # downloads may have a .part extension.
    file_format = Path(config["filename"]).suffix.lstrip(".")

    df = read_dataset(path, file_format=file_format)

    url_column = config["url_column"]
    label_column = config["label_column"]

    required_columns = {url_column, label_column}

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    expected_rows = config.get("expected_rows")

    if expected_rows is not None:
        if len(df) != expected_rows:
            raise ValueError(f"Expected {expected_rows} rows, found {len(df)}.")

    labels = df[label_column].fillna("").astype(str).str.strip()

    unlabelled = labels.eq("")

    unlabelled_count = int(unlabelled.sum())

    allowed_unlabelled = config.get("allow_unlabelled", 0)

    if unlabelled_count > allowed_unlabelled:
        raise ValueError(f"Unexpected unlabelled records: {unlabelled_count}")

    valid_labels = labels[~unlabelled]

    expected_labels = set(config["label_mapping"])

    unexpected_labels = set(valid_labels.unique()) - expected_labels

    if unexpected_labels:
        raise ValueError(f"Unexpected labels: {unexpected_labels}")

    label_counts = valid_labels.value_counts().to_dict()

    reference_counts = config.get("expected_labels")

    if reference_counts is not None:
        if label_counts != reference_counts:
            raise ValueError(f"Unexpected class distribution: {label_counts}")

    information = {
        "rows": len(df),
        "columns": len(df.columns),
        "column_names": list(df.columns),
        "label_counts": label_counts,
        "unlabelled_rows": unlabelled_count,
        "empty_urls": int(
            df[url_column].fillna("").astype(str).str.strip().eq("").sum()
        ),
    }

    if unlabelled_count:
        print(f"[WARNING] Found {unlabelled_count} unlabelled records.")

    return information


def acquire_dataset(name, config, local_file=None, force=False):
    required_fields = ["filename", "url_column", "label_column"]

    missing_fields = [field for field in required_fields if not config.get(field)]

    if missing_fields:
        raise ValueError(
            f"Dataset {name} is not fully configured: "
            f"{missing_fields}. "
            "Run discover_datasets.py first."
        )

    directory = RAW_DIR / name
    directory.mkdir(parents=True, exist_ok=True)

    destination = directory / config["filename"]
    manifest_path = directory / "manifest.json"

    if destination.exists() and not force:
        print(f"[SKIP] Existing file: {destination.name}")

        validate_dataset(destination, config)

        if not manifest_path.exists():
            raise RuntimeError("Manifest missing. Reimport using --local and --force.")

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        if calculate_sha256(destination) != manifest["sha256"]:
            raise RuntimeError("SHA-256 mismatch.")

        print("[OK] Existing dataset verified.")
        return

    temporary = directory / (config["filename"] + ".part")

    try:
        if local_file:
            print("[IMPORT] Local dataset")

            shutil.copyfile(local_file, temporary)

            verify_integrity(temporary, config)

            acquisition = "local_import"
            acquisition_source = "local_file"

        else:
            download_info = download_with_fallback(config, temporary)

            acquisition = download_info["method"]
            acquisition_source = download_info["source"]

        information = validate_dataset(temporary, config)

        manifest = {
            "dataset": name,
            "version": config["version"],
            "authors": config["authors"],
            "source": config["source_url"],
            "license": config["license"],
            "filename": config["filename"],
            "acquisition": acquisition,
            "acquired_at": datetime.now(timezone.utc).isoformat(),
            "sha256": calculate_sha256(temporary),
            "size_bytes": temporary.stat().st_size,
            **information,
        }

        temporary.replace(destination)

        manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        print(f"[OK] {name}")
        print(f"     Rows: {information['rows']}")
        print(f"     Labels: {information['label_counts']}")
        print(f"     SHA256: {manifest['sha256']}")

    finally:
        temporary.unlink(missing_ok=True)


def main():
    configs = configs = {
        name: config
        for name, config in load_config().items()
        if config["repository"] in {"mendeley", "uci"}
    }

    parser = argparse.ArgumentParser(description="ML-PUD dataset acquisition")

    parser.add_argument("--dataset", choices=["all", *configs.keys()], default="all")

    parser.add_argument("--local", type=Path, help="Import a previously downloaded CSV")

    parser.add_argument("--force", action="store_true")

    args = parser.parse_args()

    if args.local and args.dataset == "all":
        parser.error("--local requires a specific dataset.")

    selected = configs.keys() if args.dataset == "all" else [args.dataset]

    failures = []

    for name in selected:
        try:
            acquire_dataset(
                name, configs[name], local_file=args.local, force=args.force
            )
        except Exception as error:
            print(f"[ERROR] {name}: {error}")
            failures.append(name)

    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
