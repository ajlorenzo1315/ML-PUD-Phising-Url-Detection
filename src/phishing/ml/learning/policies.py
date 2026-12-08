"""Advanced and reproducible training sampling policies."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd

from phishing.ml.learning.sampling import (
    IncompatibleLearningSize,
    LearningConfiguration,
    resolve_training_size,
    stratified_nested_order,
)

SAMPLING_VERSION = "1.0"


class IncompatibleSamplingPolicy(ValueError):
    """Raised when a sampling policy cannot be applied."""


@dataclass(frozen=True)
class SamplingPolicy:
    """Sampling policy definition."""

    id: str
    name: str
    description: str
    required_columns: tuple[str, ...]
    nested: bool = True


def load_sampling_policies(
    path: str | Path,
) -> dict[str, SamplingPolicy]:
    """Load sampling policy definitions."""

    with Path(path).open(encoding="utf-8") as file:
        data = json.load(file)

    policies = {}

    for item in data["policies"]:
        policy = SamplingPolicy(
            id=item["id"],
            name=item["name"],
            description=item["description"],
            required_columns=tuple(item["required_columns"]),
            nested=item.get("nested", True),
        )

        if policy.id in policies:
            raise ValueError(f"Duplicated policy: {policy.id}")

        policies[policy.id] = policy

    return policies


def validate_sampling_input(
    dataframe: pd.DataFrame,
    policy: SamplingPolicy,
) -> None:
    """Validate metadata required by a sampling policy."""

    if dataframe.empty:
        raise IncompatibleSamplingPolicy("Empty training partition")

    required = set(policy.required_columns) | {"label"}

    missing = required.difference(dataframe.columns)

    if missing:
        raise IncompatibleSamplingPolicy(
            f"{policy.id}: missing columns {sorted(missing)}"
        )

    for column in required:
        if dataframe[column].isna().any():
            raise IncompatibleSamplingPolicy(f"{policy.id}: missing values in {column}")

        if dataframe[column].astype(str).str.strip().eq("").any():
            raise IncompatibleSamplingPolicy(f"{policy.id}: empty values in {column}")

    if not dataframe["label"].isin([0, 1]).all():
        raise IncompatibleSamplingPolicy("Expected binary labels 0 and 1")

    if dataframe["label"].nunique() != 2:
        raise IncompatibleSamplingPolicy("Both classification labels are required")


def build_groups(
    dataframe: pd.DataFrame,
    columns: list[str],
    seed: int,
) -> list[np.ndarray]:
    """Build reproducibly shuffled positional groups."""

    rng = np.random.default_rng(seed)

    grouped = dataframe.groupby(
        columns,
        sort=True,
        observed=True,
    ).indices

    groups = []

    for positions in grouped.values():
        positions = np.asarray(
            positions,
            dtype=np.int64,
        ).copy()

        rng.shuffle(positions)

        groups.append(positions)

    if not groups:
        return []

    permutation = rng.permutation(len(groups))

    return [groups[index] for index in permutation]


def proportional_group_order(
    groups: list[np.ndarray],
) -> np.ndarray:
    """Create an approximately proportional nested order."""

    if not groups:
        return np.empty(
            0,
            dtype=np.int64,
        )

    positions = np.concatenate(groups)

    priorities = np.concatenate(
        [
            (np.arange(len(group), dtype=float) + 0.5) / len(group)
            for group in groups
            if len(group) > 0
        ]
    )

    order = np.argsort(
        priorities,
        kind="stable",
    )

    return positions[order]


def balanced_group_order(
    groups: list[np.ndarray],
) -> np.ndarray:
    """Prioritize equal representation of available groups."""

    if not groups:
        return np.empty(
            0,
            dtype=np.int64,
        )

    positions = np.concatenate(groups)

    priorities = np.concatenate(
        [
            np.arange(
                len(group),
                dtype=np.int64,
            )
            for group in groups
        ]
    )

    order = np.argsort(
        priorities,
        kind="stable",
    )

    return positions[order]


def temporal_order(
    dataframe: pd.DataFrame,
    ascending: bool,
    seed: int,
    date_column: str = "collection_date",
) -> np.ndarray:
    """Generate a deterministic chronological order."""

    dates = pd.to_datetime(
        dataframe[date_column],
        errors="coerce",
        utc=True,
        format="mixed",
    )

    if dates.isna().any():
        raise IncompatibleSamplingPolicy("Temporal sampling requires valid timestamps")

    rng = np.random.default_rng(seed)

    random_order = rng.permutation(len(dataframe))

    ordered_dates = pd.DataFrame(
        {
            "position": random_order,
            "date": dates.iloc[random_order].to_numpy(),
        }
    )

    ordered_dates = ordered_dates.sort_values(
        "date",
        ascending=ascending,
        kind="stable",
    )

    return ordered_dates["position"].to_numpy(dtype=np.int64)


def grouped_domain_order(
    dataframe: pd.DataFrame,
    seed: int,
    frequent_first: bool = False,
) -> list[np.ndarray]:
    """Generate complete domain blocks."""

    groups = build_groups(
        dataframe,
        ["domain_group"],
        seed,
    )

    if frequent_first:
        groups = sorted(
            groups,
            key=len,
            reverse=True,
        )

    return groups


def complete_group_subset(
    groups: list[np.ndarray],
    requested_size: int,
) -> np.ndarray:
    """Select complete groups within a strict sample budget."""

    selected = []
    current_size = 0

    for group in groups:
        next_size = current_size + len(group)

        if next_size > requested_size:
            break

        selected.append(group)

        current_size = next_size

    if not selected:
        raise IncompatibleSamplingPolicy(
            "No complete domain group fits the nested sample budget"
        )

    return np.concatenate(selected)


def class_domain_diverse_order(
    dataframe: pd.DataFrame,
    seed: int,
) -> np.ndarray:
    """Prioritize domain diversity within each class."""

    class_orders = []

    labels = dataframe["label"].to_numpy()

    for index, label in enumerate(np.unique(labels)):
        class_positions = np.flatnonzero(labels == label)

        class_frame = dataframe.iloc[class_positions]

        groups = build_groups(
            class_frame,
            ["domain_group"],
            seed + index,
        )

        local_order = balanced_group_order(groups)

        class_orders.append(class_positions[local_order])

    return balanced_group_order(class_orders)


def build_sampling_order(
    dataframe: pd.DataFrame,
    policy: SamplingPolicy,
    seed: int,
    minimum_samples_per_class: int = 2,
) -> np.ndarray:
    """Create a positional order for a sampling policy."""

    policy_id = policy.id

    rng = np.random.default_rng(seed)

    if policy_id == "P00":
        return np.arange(
            len(dataframe),
            dtype=np.int64,
        )

    if policy_id == "P01":
        return rng.permutation(len(dataframe))

    if policy_id == "P02":
        return stratified_nested_order(
            dataframe["label"].to_numpy(),
            seed=seed,
            minimum_samples_per_class=(minimum_samples_per_class),
        )

    if policy_id == "P03":
        return balanced_group_order(
            build_groups(
                dataframe,
                ["label"],
                seed,
            )
        )

    if policy_id == "P04":
        return np.concatenate(
            grouped_domain_order(
                dataframe,
                seed,
            )
        )

    if policy_id == "P05":
        return temporal_order(
            dataframe,
            ascending=True,
            seed=seed,
        )

    if policy_id == "P06":
        return temporal_order(
            dataframe,
            ascending=False,
            seed=seed,
        )

    if policy_id == "P07":
        return proportional_group_order(
            build_groups(
                dataframe,
                ["source"],
                seed,
            )
        )

    if policy_id == "P08":
        return proportional_group_order(
            build_groups(
                dataframe,
                ["source", "label"],
                seed,
            )
        )

    if policy_id == "P09":
        return balanced_group_order(
            build_groups(
                dataframe,
                ["domain_group"],
                seed,
            )
        )

    if policy_id == "P10":
        return balanced_group_order(
            build_groups(
                dataframe,
                ["source"],
                seed,
            )
        )

    if policy_id == "P11":
        return class_domain_diverse_order(
            dataframe,
            seed,
        )

    if policy_id == "P12":
        return balanced_group_order(
            build_groups(
                dataframe,
                ["source", "label"],
                seed,
            )
        )

    if policy_id == "P13":
        return np.concatenate(
            grouped_domain_order(
                dataframe,
                seed,
                frequent_first=True,
            )
        )

    raise ValueError(f"Unknown sampling policy: {policy_id}")


def sample_training_partition(
    dataframe: pd.DataFrame,
    learning: LearningConfiguration,
    policy: SamplingPolicy,
    seed: int = 42,
    minimum_samples_per_class: int = 2,
) -> tuple[pd.DataFrame, dict]:
    """Apply a learning budget and sampling policy."""

    validate_sampling_input(
        dataframe,
        policy,
    )

    if minimum_samples_per_class < 1:
        raise ValueError("Minimum class size must be positive")

    total_samples = len(dataframe)

    requested_size = resolve_training_size(
        total_samples,
        learning,
    )

    if policy.id == "P00" and requested_size != total_samples:
        raise IncompatibleSamplingPolicy("P00 requires the full training partition")

    if requested_size < (2 * minimum_samples_per_class):
        raise IncompatibleLearningSize(
            "Requested size is insufficient for binary classification"
        )

    if policy.id == "P04":
        indices = complete_group_subset(
            grouped_domain_order(
                dataframe,
                seed,
            ),
            requested_size,
        )
    else:
        order = build_sampling_order(
            dataframe,
            policy,
            seed,
            minimum_samples_per_class,
        )

        indices = order[:requested_size]

    subset = dataframe.iloc[indices].copy()

    distribution = (
        subset["label"]
        .value_counts()
        .reindex(
            [0, 1],
            fill_value=0,
        )
    )

    if (distribution < minimum_samples_per_class).any():
        raise IncompatibleSamplingPolicy(
            f"{policy.id}: subset does not meet minimum class coverage"
        )

    metadata = {
        "sampling_version": SAMPLING_VERSION,
        "sampling_id": policy.id,
        "sampling_name": policy.name,
        "learning_id": learning.id,
        "requested_type": learning.type,
        "requested_value": learning.value,
        "requested_train_size": requested_size,
        "original_train_size": total_samples,
        "effective_train_size": len(subset),
        "effective_fraction": (len(subset) / total_samples),
        "budget_utilization": (len(subset) / requested_size),
        "sampling_seed": seed,
        "minimum_samples_per_class": (minimum_samples_per_class),
        "nested": policy.nested,
        "class_distribution": {
            str(label): int(count) for label, count in distribution.items()
        },
    }

    return subset, metadata
