import numpy as np
import pandas as pd
from sklearn.model_selection import (
    KFold,
    StratifiedGroupKFold,
    StratifiedKFold,
)

TEMPORAL_STRATEGIES = {
    "S13",
    "S14",
    "S15",
}


def temporal_cv(
    metadata,
    labels,
    folds=3,
    gap_days=7,
    independent_domains=False,
):
    dates = pd.to_datetime(
        metadata["collected_at"],
        errors="raise", format="mixed",
        utc=True,
    ).dt.normalize()

    if dates.isna().any():
        raise ValueError("Missing timestamps in temporal CV")

    unique_dates = sorted(dates.unique())

    blocks = np.array_split(
        unique_dates,
        folds + 1,
    )

    if any(len(block) == 0 for block in blocks):
        raise ValueError("Insufficient dates for temporal CV")

    gap = pd.Timedelta(days=gap_days)

    partitions = []

    for index in range(1, len(blocks)):
        validation_dates = blocks[index]

        start = pd.Timestamp(validation_dates[0])

        train_mask = dates < start - gap

        validation_mask = dates.isin(validation_dates)

        if independent_domains:
            validation_domains = metadata.loc[
                validation_mask,
                "domain_group",
            ]

            train_mask &= ~metadata["domain_group"].isin(validation_domains)

        train_idx = np.flatnonzero(train_mask.to_numpy())

        val_idx = np.flatnonzero(validation_mask.to_numpy())

        partitions.append(
            (
                train_idx,
                val_idx,
            )
        )

    return partitions


def build_internal_cv(
    features,
    labels,
    metadata,
    strategy,
    folds=3,
    seed=42,
    gap_days=7,
):
    metadata = metadata.reset_index(drop=True)

    labels = labels.reset_index(drop=True)

    if strategy in TEMPORAL_STRATEGIES:
        partitions = temporal_cv(
            metadata,
            labels,
            folds=folds,
            gap_days=gap_days,
            independent_domains=(strategy == "S15"),
        )

    elif strategy in {"S01", "S07"}:
        splitter = KFold(
            n_splits=folds,
            shuffle=True,
            random_state=seed,
        )

        partitions = list(splitter.split(features))

    elif strategy in {"S02", "S08", "S11"}:
        splitter = StratifiedKFold(
            n_splits=folds,
            shuffle=True,
            random_state=seed,
        )

        partitions = list(
            splitter.split(
                features,
                labels,
            )
        )

    else:
        group_column = {
            "S03": "url_hash",
            "S04": "hostname",
        }.get(
            strategy,
            "domain_group",
        )

        groups = metadata[group_column]

        if groups.isna().any():
            raise ValueError("Missing grouping values")

        splitter = StratifiedGroupKFold(
            n_splits=folds,
            shuffle=True,
            random_state=seed,
        )

        partitions = list(
            splitter.split(
                features,
                labels,
                groups,
            )
        )

    for train_idx, val_idx in partitions:
        if not len(train_idx) or not len(val_idx):
            raise ValueError("Empty internal partition")

        if labels.iloc[train_idx].nunique() != 2 or labels.iloc[val_idx].nunique() != 2:
            raise ValueError("Single-class internal partition")

        if np.intersect1d(
            train_idx,
            val_idx,
        ).size:
            raise ValueError("Internal sample overlap")

    return partitions
