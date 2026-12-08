"""Outer partition integration."""
from dataclasses import dataclass
from time import perf_counter
import pandas as pd
from .diagnostics import describe_training_subset
from .policies import sample_training_partition

LEARNING_INTEGRATION_VERSION = "1.0"


class InvalidPartitionError(ValueError):
    pass


@dataclass
class LearningPartitions:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    metadata: dict


def validate_partition(dataframe, name, sample_id_column="sample_id"):
    if dataframe.empty or not {sample_id_column,"label"}.issubset(dataframe.columns):
        raise InvalidPartitionError(f"{name}: empty or missing columns")
    ids = dataframe[sample_id_column]
    if ids.isna().any() or ids.astype(str).str.strip().eq("").any() or not ids.astype(str).is_unique:
        raise InvalidPartitionError(f"{name}: invalid or duplicate identifiers")
    if not dataframe["label"].isin([0,1]).all():
        raise InvalidPartitionError(f"{name}: invalid labels")


def validate_outer_partitions(train, validation, test, sample_id_column="sample_id"):
    seen = set()
    for name,frame in zip(["train","validation","test"],[train,validation,test]):
        validate_partition(frame,name,sample_id_column)
        ids = set(frame[sample_id_column].astype(str))
        if seen & ids:
            raise InvalidPartitionError(f"{name}: overlapping sample IDs")
        seen.update(ids)


def prepare_learning_partitions(train, validation, test, experiment, minimum_samples_per_class=2, sample_id_column="sample_id", validate_partitions=True, preserve_original_order=True):
    if validate_partitions:
        validate_outer_partitions(train,validation,test,sample_id_column)
    start = perf_counter()
    subset, metadata = sample_training_partition(train,experiment.learning,experiment.sampling,experiment.sampling_seed,minimum_samples_per_class)
    if preserve_original_order:
        subset = train.loc[train[sample_id_column].astype(str).isin(subset[sample_id_column].astype(str))].copy()
    elapsed = perf_counter()-start
    metadata.update(describe_training_subset(train,subset))
    metadata.update(learning_integration_version=LEARNING_INTEGRATION_VERSION,learning_experiment_id=experiment.id,sampling_time_s=elapsed,validation_size=len(validation),test_size=len(test),preserve_original_order=preserve_original_order,training_order="original" if preserve_original_order else "sampling")
    return LearningPartitions(subset,validation.copy(),test.copy(),metadata)
