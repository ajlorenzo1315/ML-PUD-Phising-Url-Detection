"""Functional checks for the reconstructed benchmark."""
import numpy as np
import pandas as pd
import pytest
from phishing.data import synthetic, clean
from phishing.ml.splits import outer_splits
from phishing.ml.models import make_pipeline
from phishing.ml.evaluation import scores, choose_threshold, evaluate
from phishing.ml.learning import load_learning_configurations, load_sampling_policies, prepare_learning_partitions
from phishing.ml.learning.planning import LearningExperiment
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

@pytest.mark.parametrize('strategy', ['S02', 'S05', 'S06', 'S09', 'S10'])
def test_split_isolation(strategy):
    data = synthetic(600)
    if strategy != 'S10':
        data = data[data.source_split.ne('test')]
    train, val, test = next(outer_splits(clean(data, 'baseline'), strategy, 42))
    assert set(train.sample_id).isdisjoint(test.sample_id)
    assert set(train.sample_id).isdisjoint(val.sample_id)
    assert set(val.sample_id).isdisjoint(test.sample_id)
    group = {'S05': 'url_hash', 'S06': 'domain_group'}.get(strategy)
    if group:
        assert set(train[group]).isdisjoint(test[group])
        assert set(train[group]).isdisjoint(val[group])
        assert set(val[group]).isdisjoint(test[group])


def test_nested_training_and_fixed_evaluation():
    data = synthetic(600)
    train, val, test = next(outer_splits(data[data.source_split.ne('test')], 'S02', 42))
    learning = load_learning_configurations(ROOT / 'configs/learning_curves.json')
    policies = load_sampling_policies(ROOT / 'configs/sampling.json')
    small = prepare_learning_partitions(train, val, test, LearningExperiment(learning['L06'], policies['P02']))
    big = prepare_learning_partitions(train, val, test, LearningExperiment(learning['L00'], policies['P00']))
    assert set(small.train.sample_id).issubset(big.train.sample_id)
    pd.testing.assert_frame_equal(small.validation, val)
    pd.testing.assert_frame_equal(small.test, test)
    pd.testing.assert_frame_equal(big.train, train)


def test_offline_training():
    data = synthetic(600)
    train, val, test = next(outer_splits(data[data.source_split.ne('test')], 'S06', 42))
    model = make_pipeline('M00', 'baseline', 'F00', 42)
    model.fit(train.url.to_numpy(), train.label.to_numpy())
    v, kind = scores(model, val.url.to_numpy())
    threshold = choose_threshold(val.label.to_numpy(), v, kind, 'validation_f1')
    t, _ = scores(model, test.url.to_numpy())
    metrics = evaluate(test.label.to_numpy(), t, threshold)
    assert np.isfinite(metrics['f1'])
    assert sum(metrics[k] for k in ('tn','fp','fn','tp')) == len(test)
