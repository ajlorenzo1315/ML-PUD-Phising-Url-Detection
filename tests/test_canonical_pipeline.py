from pathlib import Path
import json
import numpy as np
import pandas as pd
import pytest
from phishing.data import synthetic
from phishing.ml.canonical import build_model, MODELS
from phishing.ml.protocols import outer_protocol
from phishing.ml.retrieval import RetrievalClassifier
from phishing.ml.evaluation import scores
from phishing.url_utils import normalize_url
from phishing.ml.optimization.cross_validation import build_internal_cv
from phishing.features import FEATURE_NAMES, extract_features
ROOT = Path(__file__).resolve().parents[1]

def sample(n=600):
    frame = synthetic(n)
    frame['hostname'] = [normalize_url(u)['hostname'] for u in frame.url]
    frame['collected_at'] = frame.collection_date
    return frame

@pytest.mark.parametrize('sid', ['S01', 'S02', 'S03', 'S04', 'S05', 'S06', 'S07', 'S08', 'S09', 'S10', 'S11', 'S12', 'S16'])
def test_canonical_protocol(sid):
    data = sample()
    _, _, m = next(outer_protocol({'synthetic': data}, 'synthetic', sid, 'raw', 42))
    assert m.sample_id.is_unique
    assert set(m.split) == {'train', 'validation', 'test'}
    if sid != 'S16':
        assert not m.source_split.eq('test').any()
    else:
        assert set(m.loc[m.split.eq('test'), 'sample_id']) == set(data.loc[data.source_split.eq('test'), 'sample_id'])
    col = {'S03': 'url_hash', 'S04': 'hostname', 'S05': 'domain_group', 'S06': 'domain_group', 'S09': 'domain_group', 'S10': 'domain_group', 'S12': 'domain_group', 'S16': 'domain_group'}.get(sid)
    if col:
        assert m.groupby(col).split.nunique().max() == 1

def test_canonical_catalog_ids():
    assert MODELS['M00']['name'] == 'Dummy Classifier'
    assert MODELS['M05']['name'] == 'Random Forest'
    assert len(MODELS) == 20

@pytest.mark.parametrize('rid', ['R01', 'R07', 'R17', 'R20'])
def test_raw_and_cached_features(rid):
    df = sample(100)
    config = json.loads((ROOT / 'configs/representations.json').read_text())['representations'][rid]
    config = {**config, 'id': rid, 'min_df': 1, 'max_features': 500, 'svd_components': 8}
    estimator = build_model('M01', {'params': {'max_iter': 500}, 'representation': config}, n_jobs=1).fit(df.url.to_numpy(), df.label)
    assert np.isfinite(scores(estimator, df.url.to_numpy())[0]).all()
    if rid == 'R01':
        x = pd.DataFrame([extract_features(u) for u in df.url], columns=FEATURE_NAMES)
        np.testing.assert_allclose(scores(estimator, x)[0], scores(estimator, df.url.to_numpy())[0])

def test_retrieval_train_only():
    model = RetrievalClassifier(2).fit(['https://shop.example/home', 'http://account.example/login'], [0, 1])
    assert len(model.urls_) == 2
    assert model.predict_proba(['https://new.example/home']).shape == (1, 2)

def test_fold_local_resampling():
    pytest.importorskip('imblearn')
    df = sample(100)
    model = build_model('M01', {'params': {'max_iter': 500}, 'balance': 'B05'}, n_jobs=1)
    model.fit(df.url.to_numpy(), df.label)
    assert 'resampling' in model.named_steps


def test_catboost_sklearn_compatibility():
    pytest.importorskip('catboost')
    from sklearn.base import clone, is_classifier
    frame = sample(80)
    model = build_model('M15', {'params': {'iterations': 5, 'verbose': False, 'allow_writing_files': False}}, n_jobs=1)
    assert is_classifier(model)
    trained = clone(model).fit(frame.url.to_numpy(), frame.label)
    assert np.isfinite(scores(trained, frame.url.to_numpy())[0]).all()
