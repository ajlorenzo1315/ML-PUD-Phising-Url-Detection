import pandas as pd

from phishing.splitting.cleaning import (
    remove_overlap,
)
from phishing.splitting.strategies import (
    build_manifest,
)


def prepare_dates(
    df,
    minimum_coverage=0.90,
):
    data = df.copy()

    data["_date"] = pd.to_datetime(
        data["collected_at"],
        errors="coerce", format="mixed",
        utc=True,
    ).dt.normalize()

    coverage = data["_date"].notna().mean()

    if coverage < minimum_coverage:
        raise ValueError(f"Insufficient date coverage: {coverage:.2%}")

    data = data.dropna(subset=["_date"]).sort_values(["_date", "sample_id"])

    return data


def temporal_holdout(
    df,
    ratios=(0.70, 0.15, 0.15),
    gap_days=7,
    minimum_coverage=0.90,
    independent_domains=False,
):
    data = prepare_dates(
        df,
        minimum_coverage,
    )

    dates = sorted(data["_date"].unique())

    if len(dates) < 3:
        raise ValueError("Insufficient collection dates")

    _, val_ratio, test_ratio = ratios

    n_dates = len(dates)

    train_end = int(n_dates * (1 - val_ratio - test_ratio))

    val_end = int(n_dates * (1 - test_ratio))

    if not 0 < train_end < val_end < n_dates:
        raise ValueError("Invalid temporal boundaries")

    val_start = pd.Timestamp(dates[train_end])

    test_start = pd.Timestamp(dates[val_end])

    gap = pd.Timedelta(days=gap_days)

    train = data[data["_date"] < val_start - gap]

    validation = data[(data["_date"] >= val_start) & (data["_date"] < test_start - gap)]

    test = data[data["_date"] >= test_start]

    if independent_domains:
        validation, _ = remove_overlap(
            validation,
            test,
        )

        train, _ = remove_overlap(
            train,
            pd.concat([validation, test]),
        )

    return build_manifest(
        train.drop(columns="_date"),
        validation.drop(columns="_date"),
        test.drop(columns="_date"),
    )


def rolling_temporal(
    df,
    folds=5,
    gap_days=7,
    minimum_coverage=0.90,
):
    data = prepare_dates(
        df,
        minimum_coverage,
    )

    dates = sorted(data["_date"].unique())

    block_size = len(dates) // (folds + 2)

    if block_size < 1:
        raise ValueError("Insufficient dates for rolling split")

    gap = pd.Timedelta(days=gap_days)

    for fold in range(folds):
        val_start = dates[(fold + 1) * block_size]

        test_start = dates[(fold + 2) * block_size]

        end_index = (fold + 3) * block_size

        train = data[data["_date"] < val_start - gap]

        validation = data[
            (data["_date"] >= val_start) & (data["_date"] < test_start - gap)
        ]

        test = data[data["_date"] >= test_start]

        if fold < folds - 1:
            if end_index < len(dates):
                test = test[test["_date"] < dates[end_index]]

        manifest = build_manifest(
            train.drop(columns="_date"),
            validation.drop(columns="_date"),
            test.drop(columns="_date"),
        )

        yield fold + 1, manifest
