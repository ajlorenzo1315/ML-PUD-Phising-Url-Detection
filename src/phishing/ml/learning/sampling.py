"""Reproducible training subset generation."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class LearningConfiguration:
    """Training size configuration."""

    id: str
    type: str
    value: int | float


class IncompatibleLearningSize(ValueError):
    """Raised when a requested training size is infeasible."""


def load_learning_configurations(
    path: str | Path,
) -> dict[str, LearningConfiguration]:
    """Load learning curve configurations."""

    path = Path(path)

    with path.open(encoding="utf-8") as file:
        data = json.load(file)

    configurations = {}

    for item in data["configurations"]:
        configuration = LearningConfiguration(
            id=item["id"],
            type=item["type"],
            value=item["value"],
        )

        if configuration.id in configurations:
            raise ValueError(f"Duplicated configuration: {configuration.id}")

        configurations[configuration.id] = configuration

    return configurations


def resolve_training_size(
    total_samples: int,
    configuration: LearningConfiguration,
) -> int:
    """Resolve fractional or absolute training sizes."""

    if total_samples <= 0:
        raise IncompatibleLearningSize("Empty training partition")

    if configuration.type == "fraction":
        fraction = float(configuration.value)

        if not 0 < fraction <= 1:
            raise ValueError("Fraction must be between 0 and 1")

        requested_size = math.floor(total_samples * fraction)

    elif configuration.type == "absolute":
        value = float(configuration.value)

        if not value.is_integer() or value <= 0:
            raise ValueError("Absolute size must be a positive integer")

        requested_size = int(value)

    else:
        raise ValueError(f"Unknown learning type: {configuration.type}")

    if requested_size <= 0:
        raise IncompatibleLearningSize("Requested training subset is empty")

    if requested_size > total_samples:
        raise IncompatibleLearningSize(
            f"Requested {requested_size} samples, "
            f"but only {total_samples} are available"
        )

    return requested_size


def stratified_nested_order(
    labels,
    seed: int = 42,
    minimum_samples_per_class: int = 2,
) -> np.ndarray:
    """Create one reproducible class-aware sampling order."""

    labels = np.asarray(labels)

    if labels.ndim != 1:
        raise ValueError("Labels must be one-dimensional")

    if pd.isna(labels).any():
        raise ValueError("Missing labels")

    if minimum_samples_per_class < 1:
        raise ValueError("Minimum class size must be positive")

    classes, counts = np.unique(
        labels,
        return_counts=True,
    )

    if len(classes) < 2:
        raise IncompatibleLearningSize("At least two classes are required")

    if np.any(counts < minimum_samples_per_class):
        raise IncompatibleLearningSize("Insufficient samples in one or more classes")

    rng = np.random.default_rng(seed)

    initial = []
    remaining_indices = []
    remaining_priorities = []

    for label, count in zip(
        classes,
        counts,
        strict=True,
    ):
        indices = np.flatnonzero(labels == label)

        rng.shuffle(indices)

        initial.extend(indices[:minimum_samples_per_class])

        remaining = indices[minimum_samples_per_class:]

        if len(remaining) == 0:
            continue

        positions = (np.arange(len(remaining)) + 1) / count

        remaining_indices.extend(remaining)
        remaining_priorities.extend(positions)

    rng.shuffle(initial)

    remaining_indices = np.asarray(
        remaining_indices,
        dtype=np.int64,
    )

    priorities = np.asarray(
        remaining_priorities,
        dtype=float,
    )

    order = np.argsort(
        priorities,
        kind="stable",
    )

    return np.concatenate(
        [
            np.asarray(
                initial,
                dtype=np.int64,
            ),
            remaining_indices[order],
        ]
    )


def select_training_subset(
    dataframe: pd.DataFrame,
    configuration: LearningConfiguration,
    label_column: str = "label",
    seed: int = 42,
    minimum_samples_per_class: int = 2,
) -> tuple[pd.DataFrame, dict]:
    """Select a reproducible nested training subset."""

    if label_column not in dataframe.columns:
        raise ValueError(f"Missing label column: {label_column}")

    total_samples = len(dataframe)

    requested_size = resolve_training_size(
        total_samples,
        configuration,
    )

    number_classes = dataframe[label_column].nunique()

    minimum_size = number_classes * minimum_samples_per_class

    if requested_size < minimum_size:
        raise IncompatibleLearningSize(
            f"Requested {requested_size} samples; at least {minimum_size} are required"
        )

    order = stratified_nested_order(
        dataframe[label_column].to_numpy(),
        seed=seed,
        minimum_samples_per_class=(minimum_samples_per_class),
    )

    indices = order[:requested_size]

    subset = dataframe.iloc[indices].copy()

    distribution = subset[label_column].value_counts().to_dict()

    metadata = {
        "learning_id": configuration.id,
        "sampling_method": "nested_stratified",
        "requested_type": configuration.type,
        "requested_value": configuration.value,
        "original_train_size": total_samples,
        "effective_train_size": len(subset),
        "effective_fraction": (len(subset) / total_samples),
        "seed": seed,
        "class_distribution": {
            str(label): int(count) for label, count in distribution.items()
        },
    }

    return subset, metadata
