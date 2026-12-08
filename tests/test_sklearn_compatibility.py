"""Regression tests for sklearn 1.8+ deprecations and ANOVA constant features."""
import warnings

import numpy as np
import pandas as pd

from phishing.ml.feature_selection import SafeAnovaSelector, l1_logistic_regression


def test_anova_ignores_constant_features_without_warnings():
    x = pd.DataFrame({'a': [0, 0, 1, 1, 2, 2],
                      'b': [1, 1, 1, 1, 1, 1],
                      'c': [0, 1, 0, 1, 0, 1],
                      'd': [0, 0, 0, 0, 0, 0]})
    y = np.array([0, 0, 0, 1, 1, 1])
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter('always')
        f = SafeAnovaSelector(k=3).fit(x, y)
    assert f.constant_features_ == ['b', 'd']
    assert f.effective_k_ == 2
    assert f.transform(x).shape == (6, 2)
    assert len(f.get_support()) == 4
    assert not [w for w in captured if 'Features' in str(w.message) or 'invalid value' in str(w.message)]


def test_l1_logistic_avoids_deprecation_warnings():
    x = np.array([[0, 1], [1, 0], [1, 1], [2, 2], [3, 2], [2, 3]], dtype=float)
    y = np.array([0, 0, 0, 1, 1, 1])
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter('always')
        model = l1_logistic_regression(seed=42).fit(x, y)
    assert model.coef_.shape == (1, 2)
    assert not [w for w in captured if 'penalty' in str(w.message)]
