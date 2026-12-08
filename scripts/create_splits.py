import argparse
import json
from pathlib import Path
import time

import pandas as pd

from phishing.features import FEATURE_NAMES
from phishing.splitting.cleaning import (
    clean_dataset,
)
from phishing.splitting.diagnostics import (
    describe_split,
    feature_distribution_shift,
)
from phishing.splitting.external import (
    cross_dataset,
    leave_one_dataset_out,
    official_split,
    protect_official_test,
)
from phishing.splitting.strategies import (
    create_holdout,
    create_kfold,
)
from phishing.splitting.temporal import (
    rolling_temporal,
    temporal_holdout,
)

ROOT = Path(__file__).resolve().parents[1]

CONFIG_PATH = ROOT / "configs" / "experiments.json"

FEATURE_DIR = ROOT / "data" / "processed" / "url_v1"

INTERIM_DIR = ROOT / "data" / "interim"

OUTPUT_DIR = ROOT / "data" / "processed" / "splits"

REPORT_DIR = ROOT / "results" / "splits"


HOLDOUT_METHODS = {
    "S01",
    "S02",
    "S03",
    "S04",
    "S05",
    "S06",
}

CV_METHODS = {
    "S07",
    "S08",
    "S09",
    "S10",
}


def load_config():
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def load_dataset(name):
    features = pd.read_parquet(
        FEATURE_DIR / name / "features.parquet",
        columns=[
            "sample_id",
            "url_hash",
            "label",
            "source",
            "source_split",
            "domain_group",
            "collected_at",
        ],
    )

    metadata = pd.read_parquet(
        INTERIM_DIR / name / "standardized.parquet",
        columns=[
            "sample_id",
            "hostname",
        ],
    )

    result = features.merge(
        metadata,
        on="sample_id",
        how="left",
        validate="one_to_one",
    )

    if result["hostname"].isna().any():
        raise RuntimeError(f"Missing hostname metadata: {name}")

    return result


def save_feature_shift(
    manifest,
    report_dir,
):
    frames = []

    for source in manifest["source"].unique():
        frame = pd.read_parquet(
            FEATURE_DIR / source / "features.parquet",
            columns=[
                "sample_id",
                *FEATURE_NAMES,
            ],
        )

        frames.append(frame)

    feature_matrix = pd.concat(
        frames,
        ignore_index=True,
    )

    selected = manifest[["sample_id", "split"]].merge(
        feature_matrix,
        on="sample_id",
        how="left",
        validate="one_to_one",
    )

    if selected[FEATURE_NAMES].isna().any().any():
        raise ValueError("Missing features in experiment")

    training = selected[selected["split"] == "train"]

    testing = selected[selected["split"] == "test"]

    feature_distribution_shift(
        training,
        testing,
        FEATURE_NAMES,
    ).to_csv(
        report_dir / "feature_shift.csv",
        index=False,
    )


def save_experiment(
    manifest,
    experiment_id,
    strategy,
    elapsed,
    settings,
    feature_shift=False,
):
    output = OUTPUT_DIR / experiment_id
    reports = REPORT_DIR / experiment_id

    output.mkdir(
        parents=True,
        exist_ok=True,
    )

    reports.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest.to_parquet(
        output / "manifest.parquet",
        index=False,
    )

    statistics, overlaps = describe_split(manifest)

    statistics.to_csv(
        reports / "statistics.csv",
        index=False,
    )

    overlaps.to_csv(
        reports / "overlap.csv",
        index=False,
    )

    if feature_shift:
        save_feature_shift(
            manifest,
            reports,
        )

    summary = {
        "experiment_id": experiment_id,
        "strategy": strategy,
        "settings": settings,
        "total_samples": len(manifest),
        "generation_seconds": elapsed,
        "partitions": statistics.to_dict("records"),
        "overlap": overlaps.to_dict("records"),
    }

    (reports / "summary.json").write_text(
        json.dumps(
            summary,
            indent=4,
        )
        + "\n",
        encoding="utf-8",
    )

    print(f"[OK] {experiment_id}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        required=True,
    )

    parser.add_argument(
        "--strategy",
        required=True,
        choices=[f"S{i:02d}" for i in range(1, 19)],
    )

    parser.add_argument(
        "--target",
        default=None,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--ratios",
        nargs=3,
        type=float,
        default=[
            0.70,
            0.15,
            0.15,
        ],
    )

    parser.add_argument(
        "--folds",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--cleaning",
        choices=[
            "raw",
            "conflict_free",
            "deduplicated",
        ],
        default="deduplicated",
    )

    parser.add_argument(
        "--feature-shift",
        action="store_true",
    )

    parser.add_argument(
        "--allow-domain-overlap",
        action="store_true",
    )

    args = parser.parse_args()
    config = load_config()

    strategy = args.strategy

    method = config["strategies"][strategy]

    candidates = config["candidate_splits"]

    names = config["datasets"]

    if args.dataset not in [
        *names,
        "combined",
    ]:
        parser.error("Unknown dataset")

    datasets = {}

    if args.dataset == "combined" or strategy in {"S17", "S18"}:
        datasets = {name: load_dataset(name) for name in names}

    if args.dataset == "combined":
        data = pd.concat(
            datasets.values(),
            ignore_index=True,
        )
    else:
        data = datasets.get(args.dataset)

        if data is None:
            data = load_dataset(args.dataset)

    cleaning_report = None

    # Reserve the official test for its
    # corresponding evaluation protocols.
    if strategy not in {
        "S16",
        "S17",
        "S18",
    }:
        data = protect_official_test(data)

    # Do not deduplicate temporal samples
    # using information from future labels.
    if strategy in {
        *HOLDOUT_METHODS,
        *CV_METHODS,
        "S11",
        "S12",
    }:
        data, cleaning_report = clean_dataset(
            data,
            args.cleaning,
        )

    ratios = tuple(args.ratios)

    ratio_name = "-".join(str(round(value * 100)) for value in ratios)

    experiment_id = (
        f"{strategy}_{args.dataset}"
        f"_{args.cleaning}"
        f"_{ratio_name}"
        f"_k{args.folds}"
        f"_seed{args.seed}"
    )

    settings = {
        "dataset": args.dataset,
        "method": method,
        "seed": args.seed,
        "ratios": ratios,
        "folds": args.folds,
        "cleaning": args.cleaning,
        "cleaning_report": cleaning_report,
    }

    start = time.perf_counter()

    if strategy in HOLDOUT_METHODS:
        manifest = create_holdout(
            data,
            method,
            ratios,
            args.seed,
            candidates,
        )

    elif strategy in CV_METHODS:
        for fold, manifest in create_kfold(
            data,
            method,
            folds=args.folds,
            seed=args.seed,
            candidates=candidates,
        ):
            save_experiment(
                manifest,
                f"{experiment_id}_fold{fold}",
                strategy,
                time.perf_counter() - start,
                {
                    **settings,
                    "fold": fold,
                },
                args.feature_shift,
            )

        return

    elif strategy in {"S11", "S12"}:
        base_method = "stratified" if strategy == "S11" else "domain_grouped"

        for seed in config["random_seeds"]:
            manifest = create_holdout(
                data,
                base_method,
                ratios,
                seed,
                candidates,
            )

            save_experiment(
                manifest,
                f"{experiment_id}_repeat{seed}",
                strategy,
                time.perf_counter() - start,
                {
                    **settings,
                    "seed": seed,
                },
                args.feature_shift,
            )

        return

    elif strategy in {"S13", "S15"}:
        manifest = temporal_holdout(
            data,
            ratios=ratios,
            gap_days=config["temporal"]["gap_days"],
            minimum_coverage=config["temporal"]["minimum_date_coverage"],
            independent_domains=(strategy == "S15"),
        )

    elif strategy == "S14":
        for fold, manifest in rolling_temporal(
            data,
            folds=config["temporal"]["rolling_folds"],
            gap_days=config["temporal"]["gap_days"],
            minimum_coverage=config["temporal"]["minimum_date_coverage"],
        ):
            save_experiment(
                manifest,
                f"{experiment_id}_fold{fold}",
                strategy,
                time.perf_counter() - start,
                {
                    **settings,
                    "fold": fold,
                },
                args.feature_shift,
            )

        return

    elif strategy == "S16":
        manifest = official_split(
            data,
            seed=args.seed,
            validation_ratio=config["official_benchmark"]["validation_ratio"],
            clean=not args.allow_domain_overlap,
            candidates=candidates,
        )

    elif strategy in {"S17", "S18"}:
        if args.target not in names:
            parser.error("Valid --target required")

        settings["target"] = args.target

        experiment_id += f"_target-{args.target}"

        kwargs = {
            "seed": args.seed,
            "cleaning": args.cleaning,
            "independent_domains": (not args.allow_domain_overlap),
            "candidates": candidates,
        }

        if strategy == "S17":
            manifest = cross_dataset(
                datasets,
                args.dataset,
                args.target,
                **kwargs,
            )
        else:
            manifest = leave_one_dataset_out(
                datasets,
                args.target,
                **kwargs,
            )

    else:
        raise ValueError(f"Unsupported strategy: {strategy}")

    if strategy in {"S16", "S17", "S18"}:
        overlap_policy = (
            "overlap_allowed" if args.allow_domain_overlap else "independent"
        )

        experiment_id += f"_{overlap_policy}"

        settings["overlap_policy"] = overlap_policy

    save_experiment(
        manifest,
        experiment_id,
        strategy,
        time.perf_counter() - start,
        settings,
        args.feature_shift,
    )


if __name__ == "__main__":
    main()
