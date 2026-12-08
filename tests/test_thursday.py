"""Tests for deadline-campaign sampling, matching and validation-only selection."""
import importlib.util
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('thursday_benchmark', ROOT / 'scripts/thursday_benchmark.py')
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


def test_quota():
    q = mod.quota({'0|train': 100, '1|train': 20, '1|test': 1}, 30)
    assert sum(q.values()) == 30
    assert q['1|test'] == 1
    assert q['1|train'] >= 2


def test_pilot_reproducibility(tmp_path):
    rows = []
    for i in range(100):
        rows.append(dict(sample_id=f'id{i}', url=f'https://example.invalid/{i}', label=i % 2, source='fixture', source_split='train' if i < 80 else 'test', domain_group='example.invalid', url_hash=f'url{i}', collection_date='2025-01-01', hostname='example.invalid'))
    source = tmp_path / 'fixture.csv'
    pd.DataFrame(rows).to_csv(source, index=False)
    before = mod.digest(source)
    a = mod.sample_csv(source, tmp_path / 'a.csv', 40, 42)
    b = mod.sample_csv(source, tmp_path / 'b.csv', 40, 42)
    assert a['pilot_sha256'] == b['pilot_sha256']
    assert a['pilot_rows'] == 40
    assert mod.digest(source) == before
    assert a['pilot_strata'] == {'0|test': 4, '0|train': 16, '1|test': 4, '1|train': 16}


def record(mid, fingerprint, validation, test):
    return dict(model=mid, fingerprint=fingerprint, dataset='hannousse', strategy='S06', cleaning='deduplicated', seed=42, outer_fold=0, ratio='70-15-15', target=None, learning_id='L00', sampling_id='P00', threshold_policy='validation_f1', subsampled=False, validation_f1=validation, f1=test, actual_train_hash='train', validation_partition_fingerprint='validation', test_partition_fingerprint='test', cohort_fingerprint='cohort', jobs=4, epochs=1, trials=3, folds=3, scoring='f1', sampling_seed=42, **mod.BASE)


def test_validation_only_and_partition_matching():
    anchor = record('M01', 'a', 0.7, 0.9)
    better = record('M05', 'b', 0.8, 0.5)
    unrelated = record('M13', 'c', 1.0, 1.0)
    unrelated['test_partition_fingerprint'] = 'different'
    nlp = record('N04', 'd', 0.85, 0.3)
    rows = [anchor, better, unrelated, nlp]
    assert mod.best_candidate(rows, 'hannousse', 'S06', 42)['model'] == 'M05'
    assert mod.choose_demo(rows, 'hannousse', 'S06', 42)['model'] == 'N04'


def test_changed_pilot_refused(tmp_path):
    data = tmp_path / 'data'
    data.mkdir()
    rows = [dict(sample_id=f'id{i}', url=f'https://example.invalid/{i}', label=i % 2, source='fixture', source_split='train', domain_group='example.invalid', url_hash=f'url{i}', collection_date='2025-01-01', hostname='example.invalid') for i in range(50)]
    pd.DataFrame(rows).to_csv(data / 'fixture.csv', index=False)
    mod.prepare_pilot(data, tmp_path / 'pilot', ['fixture'], 20, 42)
    with pytest.raises(ValueError, match='changed'):
        mod.prepare_pilot(data, tmp_path / 'pilot', ['fixture'], 30, 42)
