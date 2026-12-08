"""Configuration and partition fingerprints."""
import hashlib
import json
from .integration import LEARNING_INTEGRATION_VERSION
from .policies import SAMPLING_VERSION

FINGERPRINT_VERSION = "1.0"


def stable_fingerprint(payload):
    return hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()).hexdigest()


def partition_fingerprint(dataframe, sample_id_column="sample_id", order_sensitive=True):
    rows = [(str(i),int(y)) for i,y in zip(dataframe[sample_id_column],dataframe["label"])]
    if not order_sensitive:
        rows.sort()
    digest = hashlib.sha256()
    for row in rows:
        encoded = json.dumps(row,ensure_ascii=False,separators=(",",":")).encode()
        digest.update(len(encoded).to_bytes(8,"big"))
        digest.update(encoded)
    return digest.hexdigest()


def build_learning_fingerprints(base_config, experiment, partitions):
    train = partition_fingerprint(partitions.train)
    membership = partition_fingerprint(partitions.train,order_sensitive=False)
    validation = partition_fingerprint(partitions.validation)
    test = partition_fingerprint(partitions.test)
    effective = {"fingerprint_version":FINGERPRINT_VERSION,"base_config":base_config,"train_partition_hash":train,"validation_partition_hash":validation,"test_partition_hash":test}
    config = {**effective,"learning_integration_version":LEARNING_INTEGRATION_VERSION,"sampling_version":SAMPLING_VERSION,"learning_id":experiment.learning.id,"learning_type":experiment.learning.type,"learning_value":experiment.learning.value,"sampling_id":experiment.sampling.id,"sampling_seed":experiment.sampling_seed,"minimum_samples_per_class":partitions.metadata["minimum_samples_per_class"],"preserve_original_order":partitions.metadata["preserve_original_order"]}
    return {"configuration_fingerprint":stable_fingerprint(config),"effective_fingerprint":stable_fingerprint(effective),"training_subset_fingerprint":train,"training_membership_fingerprint":membership,"validation_partition_fingerprint":validation,"test_partition_fingerprint":test}
