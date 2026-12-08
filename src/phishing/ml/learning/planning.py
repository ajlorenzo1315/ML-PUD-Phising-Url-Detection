"""Learning experiment planning."""
from dataclasses import dataclass
from itertools import product
import pandas as pd
from .sampling import LearningConfiguration, IncompatibleLearningSize, resolve_training_size
from .policies import SamplingPolicy, IncompatibleSamplingPolicy, validate_sampling_input


@dataclass(frozen=True)
class LearningExperiment:
    learning: LearningConfiguration
    sampling: SamplingPolicy
    sampling_seed: int = 42

    @property
    def id(self):
        return f"{self.learning.id}_{self.sampling.id}_seed{self.sampling_seed}"


@dataclass(frozen=True)
class PlannedExperiment:
    experiment: LearningExperiment
    status: str
    requested_size: int | None = None
    reason: str | None = None


def select_configurations(configurations, selected):
    if not selected or selected == ["all"]:
        return list(configurations.values())
    unknown = set(selected) - configurations.keys()
    if unknown:
        raise ValueError(f"Unknown configurations: {sorted(unknown)}")
    return [configurations[k] for k in dict.fromkeys(selected)]


def build_learning_experiments(learning_configurations, sampling_policies, sampling_seeds):
    return [LearningExperiment(*items) for items in product(learning_configurations,sampling_policies,dict.fromkeys(sampling_seeds))]


def check_experiment_compatibility(training, experiment, minimum_samples_per_class=2):
    if minimum_samples_per_class < 1:
        raise ValueError("Minimum class size must be positive")
    size = None
    try:
        size = resolve_training_size(len(training), experiment.learning)
        validate_sampling_input(training, experiment.sampling)
        if experiment.sampling.id == "P00" and size != len(training):
            raise IncompatibleSamplingPolicy("P00 requires full training")
        if size < 2*minimum_samples_per_class or (training["label"].value_counts() < minimum_samples_per_class).any():
            raise IncompatibleLearningSize("Insufficient class coverage")
        if experiment.sampling.id in {"P05","P06"} and pd.to_datetime(training["collection_date"], errors="coerce", utc=True, format="mixed").isna().any():
            raise IncompatibleSamplingPolicy("Invalid timestamps")
        return PlannedExperiment(experiment,"eligible",size)
    except (IncompatibleLearningSize,IncompatibleSamplingPolicy) as exc:
        return PlannedExperiment(experiment,"skipped",size,str(exc))


def plan_learning_experiments(training, experiments, minimum_samples_per_class=2):
    return [check_experiment_compatibility(training,e,minimum_samples_per_class) for e in experiments]


def planning_dataframe(plan):
    return pd.DataFrame([{"experiment_id":p.experiment.id,"learning_id":p.experiment.learning.id,"learning_type":p.experiment.learning.type,"learning_value":p.experiment.learning.value,"sampling_id":p.experiment.sampling.id,"sampling_name":p.experiment.sampling.name,"sampling_seed":p.experiment.sampling_seed,"requested_train_size":p.requested_size,"status":p.status,"reason":p.reason} for p in plan])
