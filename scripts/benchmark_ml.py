import argparse
from collections import Counter
import fcntl
import json
from pathlib import Path
import time

from phishing.ml.execution import (
    execute_experiment,
    prepare_experiment,
)
from phishing.ml.experiment_registry import ExperimentRegistry

ROOT = Path(__file__).resolve().parents[1]

CONFIG_PATH = ROOT / "configs/models.json"

EXECUTION_CONFIG = ROOT / "configs/execution.json"

SPLIT_DIR = ROOT / "data/processed/splits"

REPORT_DIR = ROOT / "results/splits"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        default="all",
    )

    parser.add_argument(
        "--strategies",
        nargs="+",
        default=[f"S{i:02d}" for i in range(1, 19)],
    )

    parser.add_argument(
        "--profile",
        default="all",
    )

    parser.add_argument(
        "--models",
        nargs="+",
    )

    parser.add_argument(
        "--cleaning",
        choices=[
            "all",
            "raw",
            "conflict_free",
            "deduplicated",
        ],
        default="all",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--jobs",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--allow-subsampling",
        action="store_true",
    )

    parser.add_argument(
        "--force",
        action="store_true",
    )

    parser.add_argument(
        "--no-resume",
        action="store_true",
    )

    parser.add_argument(
        "--no-retry",
        action="store_true",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
    )

    parser.add_argument(
        "--storage",
        choices=[
            "metrics_only",
            "research",
            "full",
        ],
        default=None,
    )

    parser.add_argument(
        "--priority",
        choices=[
            "smallest",
            "largest",
            "alphabetical",
        ],
        default="smallest",
    )

    parser.add_argument(
        "--trust-legacy",
        action="store_true",
        help=(
            "Reuse compatible historical results "
            "without verified historical input hashes"
        ),
    )

    parser.add_argument(
        "--feature-config",
        type=json.loads,
        default=None,
        help="Feature selection configuration as JSON",
    )

    parser.add_argument(
        "--representation-config",
        type=json.loads,
        default=None,
    )

    parser.add_argument(
        "--optimization-config",
        type=json.loads,
        default=None,
    )

    return parser.parse_args()


def find_experiments(args):
    experiments = []

    for path in sorted(SPLIT_DIR.glob("*/manifest.parquet")):
        experiment_id = path.parent.name

        report_path = REPORT_DIR / experiment_id / "summary.json"

        summary = read_json(report_path)

        settings = summary["settings"]

        if summary["strategy"] not in args.strategies:
            continue

        if args.dataset != "all" and settings["dataset"] != args.dataset:
            continue

        if args.cleaning != "all" and settings["cleaning"] != args.cleaning:
            continue

        experiments.append(
            {
                "experiment_id": experiment_id,
                "samples": summary["total_samples"],
                "strategy": summary["strategy"],
                "cleaning": settings["cleaning"],
                "dataset": settings["dataset"],
            }
        )

    if args.priority == "smallest":
        experiments.sort(
            key=lambda item: (
                item["samples"],
                item["experiment_id"],
            )
        )

    elif args.priority == "largest":
        experiments.sort(
            key=lambda item: (
                -item["samples"],
                item["experiment_id"],
            )
        )

    else:
        experiments.sort(key=lambda item: item["experiment_id"])

    return experiments


def storage_policy(name, config):
    policies = {
        "metrics_only": {
            "save_models": False,
            "save_predictions": False,
        },
        "research": {
            "save_models": False,
            "save_predictions": True,
        },
        "full": {
            "save_models": True,
            "save_predictions": True,
        },
    }

    if name:
        return policies[name]

    return {
        "save_models": config["storage"]["save_models"],
        "save_predictions": config["storage"]["save_predictions"],
    }


def run_benchmark(args):
    config = read_json(CONFIG_PATH)

    execution = read_json(EXECUTION_CONFIG)

    jobs = args.jobs or execution["resources"]["n_jobs"]

    models = args.models or config["profiles"][args.profile]

    for model_id in models:
        if model_id not in config["models"]:
            raise ValueError(f"Unknown model: {model_id}")

    if args.feature_config is not None:
        for model_config in config["models"].values():
            model_config["feature_selection"] = args.feature_config.copy()

    if args.representation_config is not None:
        for model_config in config["models"].values():
            model_config["representation"] = args.representation_config.copy()

    if args.optimization_config is not None:
        for model_config in config["models"].values():
            model_config["optimization"] = args.optimization_config.copy()

    storage = storage_policy(
        args.storage,
        execution,
    )

    experiments = find_experiments(args)

    if not experiments:
        raise SystemExit("No matching experiments found")

    total_runs = len(experiments) * len(models)

    print(f"[EXPERIMENTS] {len(experiments)}")
    print(f"[MODELS] {len(models)}")
    print(f"[RUNS] {total_runs}")
    print(f"[STORAGE] {storage}")
    print(f"[CLEANING] {args.cleaning}")

    if args.dry_run:
        for experiment in experiments:
            print(
                "[PLAN]",
                experiment["experiment_id"],
                models,
            )

        return

    registry = ExperimentRegistry()

    recovered = registry.recover_interrupted()

    print(f"[RECOVERED] {recovered} interrupted runs")

    queue = []

    print("[REGISTER] Preparing experiment queue")

    for experiment in experiments:
        experiment_id = experiment["experiment_id"]

        for model_id in models:
            model_config = config["models"][model_id]

            fingerprint = prepare_experiment(
                registry=registry,
                experiment_id=experiment_id,
                model_id=model_id,
                model_config=model_config,
                seed=args.seed,
                n_jobs=jobs,
                allow_subsampling=args.allow_subsampling,
                storage=storage,
            )

            queue.append(
                (
                    experiment_id,
                    model_id,
                    fingerprint,
                )
            )

    counters = Counter()

    failures = []

    started = time.perf_counter()

    for index, item in enumerate(
        queue,
        start=1,
    ):
        experiment_id, model_id, fingerprint = item

        print(f"\n[PROGRESS] {index}/{total_runs}")

        print(f"[EXPERIMENT] {experiment_id}")

        print(f"[MODEL] {model_id}")

        try:
            result = execute_experiment(
                registry=registry,
                experiment_id=experiment_id,
                model_id=model_id,
                model_config=config["models"][model_id],
                seed=args.seed,
                n_jobs=jobs,
                allow_subsampling=args.allow_subsampling,
                storage=storage,
                resume=(execution["resume"] and not args.no_resume),
                force=args.force,
                retry_failed=(execution["retry_failed"] and not args.no_retry),
                maximum_attempts=execution["maximum_attempts"],
                monitor_interval=execution["resources"]["sampling_interval_seconds"],
                minimum_disk_gb=execution["storage"]["minimum_free_disk_gb"],
                fingerprint=fingerprint,
                trust_legacy=args.trust_legacy,
            )

            counters[result["status"]] += 1

        except KeyboardInterrupt:
            print("\n[INTERRUPTED] Progress saved")

            raise SystemExit(130) from None

        except Exception as error:
            counters["failed"] += 1

            failures.append(
                {
                    "experiment": experiment_id,
                    "model": model_id,
                    "error": str(error),
                }
            )

            print(f"[ERROR] {error}")

            if not execution["execution"]["continue_on_error"]:
                raise

        elapsed = time.perf_counter() - started

        print(
            "[STATUS]",
            dict(counters),
            f"Elapsed: {elapsed / 60:.2f} min",
        )

    print("\n=== BENCHMARK SUMMARY ===")

    print(
        json.dumps(
            dict(counters),
            indent=4,
        )
    )

    if failures:
        print(
            json.dumps(
                failures,
                indent=4,
            )
        )

    if failures or counters["deferred"]:
        raise SystemExit(1)


def main():
    args = parse_args()

    lock_dir = ROOT / "results/registry"

    lock_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    with (lock_dir / "benchmark.lock").open("a") as lock:
        try:
            fcntl.flock(
                lock.fileno(),
                fcntl.LOCK_EX | fcntl.LOCK_NB,
            )

        except BlockingIOError:
            raise SystemExit("Another benchmark is running") from None

        run_benchmark(args)


if __name__ == "__main__":
    main()
