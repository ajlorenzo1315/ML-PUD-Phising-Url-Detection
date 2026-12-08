"""Advanced nested sampling policies."""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .sampling import IncompatibleLearningSize, resolve_training_size, stratified_nested_order

SAMPLING_VERSION = "1.0"


class IncompatibleSamplingPolicy(ValueError):
    pass


@dataclass(frozen=True)
class SamplingPolicy:
    id: str
    name: str
    description: str
    required_columns: tuple[str, ...]
    nested: bool = True


def load_sampling_policies(path):
    result = {}
    for item in json.loads(Path(path).read_text())["policies"]:
        item["required_columns"] = tuple(item["required_columns"])
        policy = SamplingPolicy(**item)
        if policy.id in result:
            raise ValueError(f"Duplicate policy: {policy.id}")
        result[policy.id] = policy
    return result


def validate_sampling_input(dataframe, policy):
    for column in set(policy.required_columns) | {"label"}:
        if column not in dataframe or dataframe[column].isna().any() or dataframe[column].astype(str).str.strip().eq("").any():
            raise IncompatibleSamplingPolicy(f"Missing or invalid column: {column}")
    if not dataframe["label"].isin([0, 1]).all() or dataframe["label"].nunique() != 2:
        raise IncompatibleSamplingPolicy("Both binary classes required")


def build_groups(dataframe, columns, seed):
    rng = np.random.default_rng(seed)
    groups = [rng.permutation(v) for v in dataframe.groupby(columns, sort=True, observed=True).indices.values()]
    return [groups[i] for i in rng.permutation(len(groups))]


def proportional_group_order(groups):
    return np.concatenate(groups)[np.argsort(np.concatenate([(np.arange(len(g))+.5)/len(g) for g in groups]), kind="stable")]


def balanced_group_order(groups):
    return np.concatenate(groups)[np.argsort(np.concatenate([np.arange(len(g)) for g in groups]), kind="stable")]


def temporal_order(dataframe, ascending, seed, date_column="collection_date"):
    dates = pd.to_datetime(dataframe[date_column], errors="coerce", utc=True, format="mixed")
    if dates.isna().any():
        raise IncompatibleSamplingPolicy("Temporal sampling requires valid timestamps")
    order = np.random.default_rng(seed).permutation(len(dataframe))
    return pd.DataFrame({"position": order, "date": dates.iloc[order].to_numpy()}).sort_values("date", ascending=ascending, kind="stable")["position"].to_numpy()


def grouped_domain_order(dataframe, seed, frequent_first=False):
    groups = build_groups(dataframe, ["domain_group"], seed)
    return sorted(groups, key=len, reverse=True) if frequent_first else groups


def complete_group_subset(groups, requested_size):
    selected, size = [], 0
    for group in groups:
        if size + len(group) > requested_size:
            break
        selected.append(group)
        size += len(group)
    if not selected:
        raise IncompatibleSamplingPolicy("No complete group fits the nested budget")
    return np.concatenate(selected)


def class_domain_diverse_order(dataframe, seed):
    orders = []
    for i, label in enumerate([0, 1]):
        positions = np.flatnonzero(dataframe["label"].to_numpy() == label)
        groups = build_groups(dataframe.iloc[positions], ["domain_group"], seed+i)
        orders.append(positions[balanced_group_order(groups)])
    return balanced_group_order(orders)


def build_sampling_order(dataframe, policy, seed, minimum_samples_per_class=2):
    p = policy.id
    if p == "P00":
        return np.arange(len(dataframe))
    if p == "P01":
        return np.random.default_rng(seed).permutation(len(dataframe))
    if p == "P02":
        return stratified_nested_order(dataframe["label"], seed, minimum_samples_per_class)
    if p in {"P04", "P13"}:
        return np.concatenate(grouped_domain_order(dataframe, seed, p == "P13"))
    if p in {"P05", "P06"}:
        return temporal_order(dataframe, p == "P05", seed)
    if p == "P11":
        return class_domain_diverse_order(dataframe, seed)
    columns = {"P03":["label"], "P07":["source"], "P08":["source","label"], "P09":["domain_group"], "P10":["source"], "P12":["source","label"]}
    if p not in columns:
        raise ValueError(f"Unknown policy: {p}")
    groups = build_groups(dataframe, columns[p], seed)
    return proportional_group_order(groups) if p in {"P07", "P08"} else balanced_group_order(groups)


def sample_training_partition(dataframe, learning, policy, seed=42, minimum_samples_per_class=2):
    validate_sampling_input(dataframe, policy)
    if minimum_samples_per_class < 1:
        raise ValueError("Minimum class size must be positive")
    n = len(dataframe)
    size = resolve_training_size(n, learning)
    if policy.id == "P00" and size != n:
        raise IncompatibleSamplingPolicy("P00 requires full training")
    if size < 2 * minimum_samples_per_class:
        raise IncompatibleLearningSize("Insufficient requested class coverage")
    if policy.id == "P04":
        indices = complete_group_subset(grouped_domain_order(dataframe, seed), size)
    else:
        indices = build_sampling_order(dataframe, policy, seed, minimum_samples_per_class)[:size]
    subset = dataframe.iloc[indices].copy()
    counts = subset["label"].value_counts().reindex([0,1], fill_value=0)
    if (counts < minimum_samples_per_class).any():
        raise IncompatibleSamplingPolicy("Insufficient subset class coverage")
    return subset, {"sampling_version": SAMPLING_VERSION, "sampling_id": policy.id, "sampling_name": policy.name, "learning_id": learning.id, "requested_type": learning.type, "requested_value": learning.value, "requested_train_size": size, "original_train_size": n, "effective_train_size": len(subset), "effective_fraction": len(subset)/n, "budget_utilization": len(subset)/size, "sampling_seed": seed, "minimum_samples_per_class": minimum_samples_per_class, "nested": policy.nested, "class_distribution": {str(k):int(v) for k,v in counts.items()}}
