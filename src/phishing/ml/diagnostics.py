"""Offline validation-only explanations and format-invariance tests."""
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score
from phishing.features import FEATURE_NAMES
from phishing.ml.evaluation import scores

def robustness(estimator, urls, labels, threshold, max_rows=128, seed=42):
    rng = np.random.default_rng(seed)
    ix = rng.choice(len(urls), min(max_rows, len(urls)), replace=False)
    values = np.asarray(urls, dtype=str)[ix]
    y = np.asarray(labels)[ix]
    original, _ = scores(estimator, values)

    def scheme_case(url):
        scheme, sep, rest = url.partition('://')
        return scheme.upper() + sep + rest if sep else url
    transformed = np.asarray([scheme_case(u) for u in values])
    changed, _ = scores(estimator, transformed)
    a = original >= threshold
    b = changed >= threshold
    return {'scheme_case': {'samples': len(y), 'changed_inputs': int(np.sum(values != transformed)), 'prediction_change_rate': float(np.mean(a != b)), 'mean_absolute_score_change': float(np.mean(np.abs(original - changed))), 'original_f1': float(f1_score(y, a, zero_division=0)), 'transformed_f1': float(f1_score(y, b, zero_division=0))}}

def explain_numeric(estimator, X_train, X_val, y_val, threshold, seed=42, methods=('permutation',), max_rows=128):
    rng = np.random.default_rng(seed)
    ix = rng.choice(len(X_val), min(max_rows, len(X_val)), replace=False)
    val = X_val.iloc[ix].loc[:, FEATURE_NAMES]
    y = np.asarray(y_val)[ix]

    def predict(data):
        return scores(estimator, pd.DataFrame(data, columns=FEATURE_NAMES))[0]
    result = {}
    if 'permutation' in methods:

        def scorer(model, data, labels):
            return f1_score(labels, scores(model, data)[0] >= threshold, zero_division=0)
        importance = permutation_importance(estimator, val, y, scoring=scorer, n_repeats=2, random_state=seed, n_jobs=1)
        result['permutation'] = [{'feature': name, 'mean': float(mean), 'std': float(std)} for name, mean, std in zip(FEATURE_NAMES, importance.importances_mean, importance.importances_std)]
    if 'shap' in methods:
        import shap
        background = X_train.loc[:, FEATURE_NAMES].sample(min(32, len(X_train)), random_state=seed)
        explainer = shap.Explainer(predict, background, algorithm='permutation', seed=seed)
        values = explainer(val.iloc[:min(8, len(val))], max_evals=2 * len(FEATURE_NAMES) + 1).values
        result['shap_mean_abs'] = [{'feature': name, 'mean': float(v)} for name, v in zip(FEATURE_NAMES, np.abs(values).mean(axis=0))]
    if 'lime' in methods:
        from lime.lime_tabular import LimeTabularExplainer
        ex = LimeTabularExplainer(X_train.loc[:, FEATURE_NAMES].to_numpy(), feature_names=FEATURE_NAMES, mode='regression', random_state=seed)
        result['lime_local_score'] = ex.explain_instance(val.iloc[0].to_numpy(), predict, num_features=10, num_samples=500).as_list()
    return result
