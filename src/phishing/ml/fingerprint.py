from functools import lru_cache
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


@lru_cache(maxsize=512)
def cached_file_hash(path, size, modified_ns):
    digest = hashlib.sha256()

    with Path(path).open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def sha256_file(path):
    path = Path(path).resolve()

    stat = path.stat()

    return cached_file_hash(
        str(path),
        stat.st_size,
        stat.st_mtime_ns,
    )


def sha256_object(value):
    content = json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
    )

    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def dependency_versions():
    packages = [
        "numpy",
        "pandas",
        "pyarrow",
        "scipy",
        "scikit-learn",
        "joblib",
        "xgboost",
        "lightgbm",
        "catboost",
        "tldextract",
        "idna",
        "optuna",
        "cmaes",
        "torch",
    ]
    versions = {}

    for package in packages:
        try:
            versions[package] = version(package)

        except PackageNotFoundError:
            versions[package] = None

    return versions


def code_fingerprint():
    source_dir = ROOT / "src/phishing"

    files = sorted(
        [
            *source_dir.rglob("*.py"),
            *source_dir.rglob("*.txt"),
        ]
    )

    return {str(path.relative_to(ROOT)): sha256_file(path) for path in files}


def experiment_fingerprint(
    experiment_id,
    model_id,
    model_config,
    seed,
    n_jobs,
    sources,
    allow_subsampling=False,
    storage=None,
):
    manifest = ROOT / "data/processed/splits" / experiment_id / "manifest.parquet"

    representation_config = model_config.get(
        "representation",
        {"id": "R01"},
    )

    url_files = {}

    if representation_config["id"] != "R01":
        for source in sorted(sources):
            url_path = ROOT / "data/interim" / source / "standardized.parquet"

            url_files[source] = sha256_file(url_path)

    feature_files = {}

    for source in sorted(sources):
        path = ROOT / "data/processed/url_v1" / source / "features.parquet"

        feature_files[source] = sha256_file(path)

    identity = {
        "experiment_id": experiment_id,
        "model_id": model_id,
        "model_config": model_config,
        "seed": seed,
        "n_jobs": n_jobs,
        "allow_subsampling": allow_subsampling,
        "storage": storage or {},
        "manifest_sha256": sha256_file(manifest),
        "feature_files": feature_files,
        "code": code_fingerprint(),
        "dependencies": dependency_versions(),
        "standardized_url_files": url_files,
    }

    return sha256_object(identity), identity
