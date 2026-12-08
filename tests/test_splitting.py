import pandas as pd
import pytest

from phishing.splitting.cleaning import (
    clean_dataset,
)
from phishing.splitting.strategies import (
    create_holdout,
    create_kfold,
)


@pytest.fixture
def sample_data():
    rows = []

    for domain_id in range(100):
        for sample in range(4):
            rows.append(
                {
                    "sample_id": (f"s-{domain_id}-{sample}"),
                    "url_hash": (f"url-{domain_id}-{sample}"),
                    "hostname": (f"host-{domain_id}.example"),
                    "domain_group": (f"domain-{domain_id}.example"),
                    "label": sample % 2,
                    "source": "synthetic",
                    "source_split": "unspecified",
                    "collected_at": None,
                }
            )

    return pd.DataFrame(rows)


@pytest.mark.parametrize(
    "method",
    [
        "random",
        "stratified",
        "url_grouped",
        "hostname_grouped",
        "domain_grouped",
        "stratified_grouped",
    ],
)
def test_holdout_coverage(
    sample_data,
    method,
):
    manifest = create_holdout(
        sample_data,
        method,
    )

    assert len(manifest) == len(sample_data)

    assert manifest["sample_id"].is_unique

    assert set(manifest["split"]) == {
        "train",
        "validation",
        "test",
    }


def test_domain_independence(
    sample_data,
):
    manifest = create_holdout(
        sample_data,
        "domain_grouped",
    )

    groups = manifest.groupby("domain_group")["split"].nunique()

    assert groups.max() == 1


def test_reproducibility(
    sample_data,
):
    first = create_holdout(
        sample_data,
        "stratified_grouped",
        seed=42,
    )

    second = create_holdout(
        sample_data,
        "stratified_grouped",
        seed=42,
    )

    pd.testing.assert_frame_equal(
        first,
        second,
    )


def test_deduplication(sample_data):
    duplicated = pd.concat(
        [
            sample_data,
            sample_data.iloc[[0]].assign(sample_id="duplicate"),
        ],
        ignore_index=True,
    )

    cleaned, report = clean_dataset(duplicated)

    assert cleaned["url_hash"].is_unique

    assert report["duplicates_removed"] == 1


def test_conflicting_labels(
    sample_data,
):
    conflicting = pd.concat(
        [
            sample_data,
            sample_data.iloc[[0]].assign(
                sample_id="conflict",
                label=1,
            ),
        ],
        ignore_index=True,
    )

    cleaned, report = clean_dataset(conflicting)

    assert report["conflicting_rows_removed"] == 2

    assert len(cleaned) == (len(sample_data) - 1)


def test_group_cross_validation(
    sample_data,
):
    tests = []

    for _, manifest in create_kfold(
        sample_data,
        "stratified_group_kfold",
        folds=5,
    ):
        groups = manifest.groupby("domain_group")["split"].nunique()

        assert groups.max() == 1

        tests.extend(
            manifest.loc[
                manifest["split"] == "test",
                "sample_id",
            ]
        )

    assert len(tests) == len(sample_data)

    assert len(set(tests)) == len(sample_data)
