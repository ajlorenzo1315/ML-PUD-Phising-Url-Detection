"""Canonical model IDs from configs/models.json; historical IDs must not be mixed."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression, SGDClassifier, RidgeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.naive_bayes import GaussianNB, BernoulliNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, AdaBoostClassifier, HistGradientBoostingClassifier, GradientBoostingClassifier, BaggingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC, SVC
from phishing.features import FEATURE_NAMES, extract_features
from phishing.ml.feature_selection import build_selector
from phishing.ml.representations import build_representation, SafeDenseTransformer
ROOT = Path(__file__).resolve().parents[3]
MODELS = json.loads((ROOT / 'configs/models.json').read_text())['models']

class URLInput(TransformerMixin, BaseEstimator):

    def __init__(self, numeric=True, textual=False):
        self.numeric = numeric
        self.textual = textual

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if isinstance(X, pd.DataFrame) and set(FEATURE_NAMES).issubset(X.columns):
            return X.loc[:, FEATURE_NAMES + (['url_raw'] if self.textual else [])]
        if isinstance(X, pd.DataFrame):
            X = X['url_raw']
        if isinstance(X, np.ndarray) and X.ndim == 2:
            return X
        urls = list(map(str, X))
        frame = pd.DataFrame([extract_features(u) for u in urls], columns=FEATURE_NAMES) if self.numeric else pd.DataFrame(index=range(len(urls)))
        if self.textual:
            frame['url_raw'] = urls
        return frame

def build_model(model_id, config, seed=42, n_jobs=4, inner_cv=None):
    params = config.get('params', {}).copy()
    classes = [DummyClassifier, LogisticRegression, GaussianNB, BernoulliNB, DecisionTreeClassifier, RandomForestClassifier, ExtraTreesClassifier, KNeighborsClassifier, LinearSVC, SVC, SGDClassifier, AdaBoostClassifier, HistGradientBoostingClassifier]
    if model_id in {'M13', 'M14', 'M15'}:
        if model_id == 'M13':
            from xgboost import XGBClassifier as cls
            params.setdefault('n_jobs', n_jobs)
            params.setdefault('random_state', seed)
        elif model_id == 'M14':
            from lightgbm import LGBMClassifier as cls
            params.setdefault('n_jobs', n_jobs)
            params.setdefault('random_state', seed)
        else:
            from phishing.ml.catboost_compat import CompatibleCatBoostClassifier as cls
            params.setdefault('thread_count', n_jobs)
            params.setdefault('random_seed', seed)
            params.setdefault('verbose', False)
            params.setdefault('allow_writing_files', False)
    else:
        cls = {'M16': GradientBoostingClassifier, 'M17': BaggingClassifier, 'M18': RidgeClassifier, 'M19': MLPClassifier}.get(model_id) or classes[int(model_id[1:])]
        defaults = cls().get_params()
        if model_id == 'M19' and 'hidden_layer_sizes' in params:
            params['hidden_layer_sizes'] = tuple(params['hidden_layer_sizes'])
        for key, value in [('random_state', seed), ('n_jobs', n_jobs)]:
            if key in defaults and (not (cls is LogisticRegression and key == 'n_jobs')):
                params.setdefault(key, value)
    rep = config.get('representation', {'id': 'R01'})
    textual = rep['id'] != 'R01'
    selection = config.get('feature_selection', {'method': 'all'})
    if textual and selection['method'] != 'all':
        raise ValueError('F01–F26 require R01')
    selector = build_selector(selection, seed, n_jobs, inner_cv)
    scaler = StandardScaler(with_mean=not textual) if model_id in {'M01', 'M07', 'M08', 'M09', 'M10', 'M18', 'M19'} else 'passthrough'
    steps = [('input', URLInput(not textual or rep.get('numeric', False), textual)), ('representation', build_representation(rep, seed)), ('selection', selector), ('preprocessing', scaler), ('dense_conversion', SafeDenseTransformer() if textual and model_id in {'M02', 'M12'} else 'passthrough')]
    if config.get('balance', 'B00') not in {'B00', 'B18', 'B19'}:
        from phishing.ml.balance import attach_balance
        return attach_balance(steps, cls(**params), config['balance'], seed)
    return Pipeline(steps + [('classifier', cls(**params))])
