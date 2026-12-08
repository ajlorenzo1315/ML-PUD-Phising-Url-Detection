"""Training budget definitions and nested stratified sampling."""
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


class IncompatibleLearningSize(ValueError):
    pass


@dataclass(frozen=True)
class LearningConfiguration:
    id: str
    type: str
    value: int | float


def load_learning_configurations(path):
    result = {}
    for item in json.loads(Path(path).read_text())["configurations"]:
        config = LearningConfiguration(**item)
        if config.id in result:
            raise ValueError(f"Duplicate configuration: {config.id}")
        result[config.id] = config
    return result


def resolve_training_size(total_samples, configuration):
    value = float(configuration.value)
    if configuration.type == "fraction" and 0 < value <= 1:
        size = math.floor(total_samples * value)
    elif configuration.type == "absolute" and value > 0 and value.is_integer():
        size = int(value)
    else:
        raise ValueError("Invalid training budget")
    if not 0 < size <= total_samples:
        raise IncompatibleLearningSize(f"Requested {size}; available {total_samples}")
    return size


def stratified_nested_order(labels, seed=42, minimum_samples_per_class=2):
    labels = np.asarray(labels)
    if labels.ndim != 1 or pd.isna(labels).any() or minimum_samples_per_class < 1:
        raise ValueError("Invalid labels or minimum class size")
    classes, counts = np.unique(labels, return_counts=True)
    if len(classes) < 2 or min(counts) < minimum_samples_per_class:
        raise IncompatibleLearningSize("Insufficient class coverage")
    rng = np.random.default_rng(seed)
    first, rest, priorities = [], [], []
    for label, count in zip(classes, counts):
        indices = rng.permutation(np.flatnonzero(labels == label))
        first.extend(indices[:minimum_samples_per_class])
        remaining = indices[minimum_samples_per_class:]
        rest.extend(remaining)
        priorities.extend((np.arange(len(remaining)) + 1) / count)
    rng.shuffle(first)
    return np.concatenate([np.asarray(first, dtype=int), np.asarray(rest, dtype=int)[np.argsort(priorities, kind="stable")]])


def select_training_subset(dataframe, configuration, label_column="label", seed=42, minimum_samples_per_class=2):
    size = resolve_training_size(len(dataframe), configuration)
    order = stratified_nested_order(dataframe[label_column], seed, minimum_samples_per_class)
    subset = dataframe.iloc[order[:size]].copy()
    counts = subset[label_column].value_counts()
    if len(counts) < dataframe[label_column].nunique() or min(counts) < minimum_samples_per_class:
        raise IncompatibleLearningSize("Insufficient subset class coverage")
    return subset, {"learning_id": configuration.id, "sampling_method": "nested_stratified", "requested_type": configuration.type, "requested_value": configuration.value, "original_train_size": len(dataframe), "effective_train_size": len(subset), "effective_fraction": len(subset)/len(dataframe), "seed": seed, "class_distribution": {str(k): int(v) for k,v in counts.items()}}
