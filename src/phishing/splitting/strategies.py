import numpy as np
import pandas as pd
from sklearn.model_selection import (
    GroupKFold,
    GroupShuffleSplit,
    KFold,
    StratifiedGroupKFold,
    StratifiedKFold,
    train_test_split,
)

GROUP_COLUMNS = {
    "url_grouped": "url_hash",
    "hostname_grouped": "hostname",
    "domain_grouped": "domain_group",
    "stratified_grouped": "domain_group",
    "repeated_group": "domain_group",
    "group_kfold": "domain_group",
    "stratified_group_kfold": "domain_group",
}


def validate_frame(df):
    required = {
        "sample_id",
        "url_hash",
        "label",
        "domain_group",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if df.empty:
        raise ValueError("Empty dataset")

    if not df["sample_id"].is_unique:
        raise ValueError("Sample IDs must be unique")

    if not df["label"].isin([0, 1]).all():
        raise ValueError("Invalid labels")

    if df["label"].nunique() != 2:
        raise ValueError("Both classes are required")


def validate_groups(df, group_column):
    groups = df[group_column]

    if groups.isna().any() or groups.eq("").any():
        raise ValueError(f"Missing groups in {group_column}")


def group_candidates(
    df,
    fraction,
    seed,
    group_column,
    candidates=20,
    stratified=False,
):
    validate_groups(df, group_column)

    labels = df["label"].to_numpy()
    groups = df[group_column].to_numpy()

    splitter = GroupShuffleSplit(
        n_splits=candidates,
        test_size=fraction,
        random_state=seed,
    )

    best_score = float("inf")
    best_indices = None

    for train_idx, test_idx in splitter.split(
        df,
        labels,
        groups,
    ):
        train_labels = labels[train_idx]
        test_labels = labels[test_idx]

        if np.unique(train_labels).size != 2:
            continue

        if np.unique(test_labels).size != 2:
            continue

        size_error = abs(len(test_idx) / len(df) - fraction)

        score = 2 * size_error

        if stratified:
            global_ratio = labels.mean()

            score += abs(train_labels.mean() - global_ratio)

            score += abs(test_labels.mean() - global_ratio)

        if score < best_score:
            best_score = score
            best_indices = (
                train_idx,
                test_idx,
            )

    if best_indices is None:
        raise RuntimeError("No valid grouped partition found")

    train_idx, test_idx = best_indices

    return (
        df.iloc[train_idx].copy(),
        df.iloc[test_idx].copy(),
    )


def holdout_once(
    df,
    method,
    fraction,
    seed,
    candidates=20,
):
    if method in {"random", "stratified"}:
        stratify = df["label"] if method == "stratified" else None

        return train_test_split(
            df,
            test_size=fraction,
            random_state=seed,
            stratify=stratify,
        )

    if method not in GROUP_COLUMNS:
        raise ValueError(f"Unsupported holdout method: {method}")

    return group_candidates(
        df=df,
        fraction=fraction,
        seed=seed,
        group_column=GROUP_COLUMNS[method],
        candidates=candidates,
        stratified=(method == "stratified_grouped"),
    )


def build_manifest(train, validation, test):
    frames = [
        train.assign(split="train"),
        validation.assign(split="validation"),
        test.assign(split="test"),
    ]

    manifest = pd.concat(
        frames,
        ignore_index=True,
    )

    if not manifest["sample_id"].is_unique:
        raise RuntimeError("Sample leakage between partitions")

    for split in [
        "train",
        "validation",
        "test",
    ]:
        subset = manifest[manifest["split"] == split]

        if subset.empty:
            raise ValueError(f"Empty partition: {split}")

        if subset["label"].nunique() != 2:
            raise ValueError(f"Single-class partition: {split}")

    return manifest


def create_holdout(
    df,
    method,
    ratios=(0.70, 0.15, 0.15),
    seed=42,
    candidates=20,
):
    validate_frame(df)

    train_ratio, val_ratio, test_ratio = ratios

    if not np.isclose(sum(ratios), 1.0):
        raise ValueError("Ratios must sum to one")

    if min(ratios) <= 0:
        raise ValueError("Ratios must be positive")

    remaining, test = holdout_once(
        df,
        method,
        test_ratio,
        seed,
        candidates,
    )

    relative_val = val_ratio / (train_ratio + val_ratio)

    train, validation = holdout_once(
        remaining,
        method,
        relative_val,
        seed + 1,
        candidates,
    )

    return build_manifest(
        train,
        validation,
        test,
    )


def create_kfold(
    df,
    method,
    folds=5,
    seed=42,
    validation_ratio=0.15,
    candidates=20,
):
    validate_frame(df)

    labels = df["label"].to_numpy()

    groups = None

    if method == "kfold":
        splitter = KFold(
            n_splits=folds,
            shuffle=True,
            random_state=seed,
        )

        inner_method = "random"

    elif method == "stratified_kfold":
        splitter = StratifiedKFold(
            n_splits=folds,
            shuffle=True,
            random_state=seed,
        )

        inner_method = "stratified"

    elif method == "group_kfold":
        splitter = GroupKFold(
            n_splits=folds,
        )

        groups = df["domain_group"].to_numpy()
        inner_method = "domain_grouped"

    elif method == "stratified_group_kfold":
        splitter = StratifiedGroupKFold(
            n_splits=folds,
            shuffle=True,
            random_state=seed,
        )

        groups = df["domain_group"].to_numpy()
        inner_method = "stratified_grouped"

    else:
        raise ValueError(f"Unknown CV strategy: {method}")

    if groups is not None:
        validate_groups(
            df,
            "domain_group",
        )

    for fold, (train_idx, test_idx) in enumerate(
        splitter.split(df, labels, groups),
        start=1,
    ):
        remaining = df.iloc[train_idx].copy()
        test = df.iloc[test_idx].copy()

        train, validation = holdout_once(
            remaining,
            inner_method,
            validation_ratio,
            seed + fold,
            candidates,
        )

        manifest = build_manifest(
            train,
            validation,
            test,
        )

        yield fold, manifest
