from pathlib import Path

import numpy as np
import pandas as pd

from phishing.features import FEATURE_NAMES

ROOT = Path(__file__).resolve().parents[3]

FEATURE_DIR = ROOT / "data/processed/url_v1"

SPLIT_DIR = ROOT / "data/processed/splits"


def load_experiment(
    experiment_id,
    include_urls=False,
):
    manifest_path = SPLIT_DIR / experiment_id / "manifest.parquet"

    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)

    manifest = pd.read_parquet(manifest_path)

    if not manifest["sample_id"].is_unique:
        raise ValueError("Duplicate sample IDs")

    if set(manifest["split"]) != {
        "train",
        "validation",
        "test",
    }:
        raise ValueError("Invalid experiment partitions")

    frames = []

    for source in manifest["source"].unique():
        path = FEATURE_DIR / source / "features.parquet"

        frame = pd.read_parquet(
            path,
            columns=[
                "sample_id",
                "label",
                *FEATURE_NAMES,
            ],
        )

        frame = frame.rename(
            columns={
                "label": "feature_label",
            }
        )

        frames.append(frame)

    feature_matrix = pd.concat(
        frames,
        ignore_index=True,
    )

    merged = manifest.merge(
        feature_matrix,
        on="sample_id",
        how="left",
        validate="one_to_one",
    )

    if len(merged) != len(manifest):
        raise RuntimeError("Experiment row count mismatch")

    if not merged["label"].eq(merged["feature_label"]).all():
        raise ValueError("Manifest and feature labels differ")

    if merged[FEATURE_NAMES].isna().any().any():
        raise ValueError("Missing feature values")

    if not np.isfinite(merged[FEATURE_NAMES].to_numpy()).all():
        raise ValueError("Non-finite features")

    if include_urls:
        url_frames = []

        for source in manifest["source"].unique():
            url_path = ROOT / "data/interim" / source / "standardized.parquet"

            url_frame = pd.read_parquet(
                url_path,
                columns=[
                    "sample_id",
                    "url_raw",
                ],
            )

            url_frames.append(url_frame)

        url_matrix = pd.concat(
            url_frames,
            ignore_index=True,
        )

        merged = merged.merge(
            url_matrix,
            on="sample_id",
            how="left",
            validate="one_to_one",
        )

        if merged["url_raw"].isna().any():
            raise ValueError("Missing URL records")

        if (
            not merged["url_raw"]
            .map(lambda value: isinstance(value, str) and bool(value.strip()))
            .all()
        ):
            raise ValueError("Invalid URL strings")

    input_columns = list(FEATURE_NAMES)

    if include_urls:
        input_columns.append("url_raw")
        partitions = {}

    for name in [
        "train",
        "validation",
        "test",
    ]:
        subset = merged.loc[merged["split"] == name].reset_index(drop=True)

        if set(subset["label"]) != {0, 1}:
            raise ValueError(f"Invalid class coverage: {name}")

        partitions[name] = {
            "X": subset[FEATURE_NAMES],
            "y": subset["label"],
            "metadata": subset[
                [
                    "sample_id",
                    "source",
                    "domain_group",
                    "hostname",
                    "url_hash",
                    "collected_at",
                ]
            ],
        }

    return partitions
