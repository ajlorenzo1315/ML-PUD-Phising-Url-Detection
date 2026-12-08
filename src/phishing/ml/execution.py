import json
from pathlib import Path
import shutil
import time

import pandas as pd

from phishing.ml.fingerprint import experiment_fingerprint
from phishing.ml.legacy import (
    find_compatible_legacy,
)
from phishing.ml.resource_monitor import ResourceMonitor
from phishing.ml.trainer import train_experiment

ROOT = Path(__file__).resolve().parents[3]


def check_disk_space(minimum_gb=10):
    usage = shutil.disk_usage(ROOT)

    free_gb = usage.free / 1024**3

    if free_gb < minimum_gb:
        raise RuntimeError(f"Insufficient disk space: {free_gb:.2f} GB available")

    return free_gb


def valid_completed_result(
    record,
    fingerprint,
    storage,
):
    if not record:
        return False

    if record["status"] != "completed":
        return False

    if not record["result_path"]:
        return False

    path = Path(record["result_path"])

    if not path.is_file():
        return False

    try:
        report = json.loads(path.read_text(encoding="utf-8"))

        valid = (
            report.get("fingerprint") == fingerprint
            and "test_metrics" in report
            and "resources" in report
        )

        if not valid:
            return False

        if storage["save_predictions"]:
            predictions_path = path.parent / "predictions.parquet"

            if not predictions_path.is_file():
                return False

        if storage["save_models"]:
            model_path = (
                ROOT / "models/classical" / report["run_id"] / "pipeline.joblib"
            )

            if not model_path.is_file():
                return False

        return True

    except (OSError, ValueError, KeyError):
        return False


def prepare_experiment(
    registry,
    experiment_id,
    model_id,
    model_config,
    seed=42,
    n_jobs=4,
    allow_subsampling=False,
    storage=None,
):
    storage = storage or {
        "save_models": False,
        "save_predictions": False,
    }

    manifest_path = ROOT / "data/processed/splits" / experiment_id / "manifest.parquet"

    sources = (
        pd.read_parquet(
            manifest_path,
            columns=["source"],
        )["source"]
        .unique()
        .tolist()
    )

    fingerprint, identity = experiment_fingerprint(
        experiment_id=experiment_id,
        model_id=model_id,
        model_config=model_config,
        seed=seed,
        n_jobs=n_jobs,
        sources=sources,
        allow_subsampling=allow_subsampling,
        storage=storage,
    )

    registry.register(
        fingerprint=fingerprint,
        experiment_id=experiment_id,
        model_id=model_id,
        seed=seed,
        identity=identity,
    )

    return fingerprint


def execute_experiment(
    registry,
    experiment_id,
    model_id,
    model_config,
    seed=42,
    n_jobs=4,
    allow_subsampling=False,
    storage=None,
    resume=True,
    force=False,
    retry_failed=True,
    maximum_attempts=3,
    monitor_interval=0.5,
    minimum_disk_gb=10,
    fingerprint=None,
    trust_legacy=False,
):
    storage = storage or {
        "save_models": False,
        "save_predictions": False,
    }

    if fingerprint is None:
        fingerprint = prepare_experiment(
            registry=registry,
            experiment_id=experiment_id,
            model_id=model_id,
            model_config=model_config,
            seed=seed,
            n_jobs=n_jobs,
            allow_subsampling=allow_subsampling,
            storage=storage,
        )

    previous = registry.get(fingerprint)

    if resume and not force:
        if valid_completed_result(
            previous,
            fingerprint,
            storage,
        ):
            print(f"[SKIP] Already completed: {experiment_id}/{model_id}")

            return {
                "status": "skipped",
                "fingerprint": fingerprint,
            }

        if previous["status"] in {
            "failed",
            "interrupted",
        }:
            if not retry_failed:
                return {
                    "status": "deferred",
                    "fingerprint": fingerprint,
                }

            if previous["attempts"] >= maximum_attempts:
                print("[SKIP] Maximum attempts reached")

                return {
                    "status": "deferred",
                    "fingerprint": fingerprint,
                }

    if resume and trust_legacy and not force:
        candidate = find_compatible_legacy(
            experiment_id=experiment_id,
            model_id=model_id,
            model_config=model_config,
            seed=seed,
            n_jobs=n_jobs,
            storage=storage,
        )

        if candidate is not None:
            registry.mark_legacy_reused(
                fingerprint,
                candidate["metrics_path"],
            )

            print(f"[LEGACY REUSED] {experiment_id}/{model_id}")

            return {
                "status": "legacy_reused",
                "fingerprint": fingerprint,
                "legacy_run_id": candidate["run_id"],
            }

    check_disk_space(minimum_disk_gb)

    registry.start(fingerprint)

    started = time.perf_counter()

    try:
        with ResourceMonitor(interval=monitor_interval) as monitor:
            report = train_experiment(
                experiment_id=experiment_id,
                model_id=model_id,
                model_config=model_config,
                seed=seed,
                n_jobs=n_jobs,
                allow_subsampling=allow_subsampling,
                fingerprint=fingerprint,
                save_model=storage["save_models"],
                save_predictions=storage["save_predictions"],
            )

        duration = time.perf_counter() - started

        report["resources"] = monitor.summary()

        report["total_execution_seconds"] = duration

        result_path = ROOT / "results/ml" / report["run_id"] / "metrics.json"

        temporary = result_path.with_suffix(".json.part")

        temporary.write_text(
            json.dumps(
                report,
                indent=4,
                allow_nan=False,
            )
            + "\n",
            encoding="utf-8",
        )

        temporary.replace(result_path)

        registry.complete(
            fingerprint,
            duration,
            result_path,
        )

        return {
            "status": "completed",
            "fingerprint": fingerprint,
        }

    except KeyboardInterrupt:
        registry.fail(
            fingerprint,
            "Interrupted by user",
            time.perf_counter() - started,
            status="interrupted",
        )

        raise

    except Exception as error:
        registry.fail(
            fingerprint,
            error,
            time.perf_counter() - started,
        )

        raise
