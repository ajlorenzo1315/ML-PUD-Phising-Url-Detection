import pandas as pd

from phishing.splitting.cleaning import (
    clean_dataset,
    remove_overlap,
)
from phishing.splitting.strategies import (
    build_manifest,
    holdout_once,
)


def protect_official_test(df):
    mask = df["source"].eq("phreshphish") & df["source_split"].eq("test")

    return df.loc[~mask].copy()


def official_split(
    df,
    seed=42,
    validation_ratio=0.15,
    clean=False,
    candidates=20,
):
    train_pool = df[df["source_split"] == "train"].copy()

    test = df[df["source_split"] == "test"].copy()

    if train_pool.empty or test.empty:
        raise ValueError("Official partitions unavailable")

    if clean:
        train_pool, _ = remove_overlap(
            train_pool,
            test,
        )

        train_pool, _ = clean_dataset(
            train_pool,
            "deduplicated",
        )

    train, validation = holdout_once(
        train_pool,
        "stratified_grouped",
        validation_ratio,
        seed,
        candidates,
    )

    return build_manifest(
        train,
        validation,
        test,
    )


def external_split(
    training,
    evaluation,
    seed=42,
    validation_ratio=0.15,
    cleaning="deduplicated",
    independent_domains=True,
    candidates=20,
):
    training = protect_official_test(training)

    training, _ = clean_dataset(
        training,
        cleaning,
    )

    if independent_domains:
        training, _ = remove_overlap(
            training,
            evaluation,
        )

    train, validation = holdout_once(
        training,
        "stratified_grouped",
        validation_ratio,
        seed,
        candidates,
    )

    return build_manifest(
        train,
        validation,
        evaluation.copy(),
    )


def cross_dataset(
    datasets,
    source,
    target,
    **kwargs,
):
    if source == target:
        raise ValueError("Source and target must differ")

    evaluation = datasets[target].copy()

    if target == "phreshphish":
        evaluation = evaluation[evaluation["source_split"] == "test"]

    return external_split(
        datasets[source],
        evaluation,
        **kwargs,
    )


def leave_one_dataset_out(
    datasets,
    target,
    **kwargs,
):
    training = pd.concat(
        [frame for name, frame in datasets.items() if name != target],
        ignore_index=True,
    )

    evaluation = datasets[target].copy()

    if target == "phreshphish":
        evaluation = evaluation[evaluation["source_split"] == "test"]

    return external_split(
        training,
        evaluation,
        **kwargs,
    )
