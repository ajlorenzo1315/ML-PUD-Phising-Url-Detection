"""Resampling occurs inside fit, including every inner CV fold."""
from sklearn.base import clone
BALANCE = {f'B{i:02d}': n for i, n in enumerate(['original', 'balanced weights', 'custom weights', 'random undersampling', 'random oversampling', 'SMOTE', 'Borderline SMOTE', 'ADASYN', 'KMeans SMOTE', 'Tomek links', 'ENN', 'NearMiss', 'SMOTE Tomek', 'SMOTE ENN', 'Balanced Random Forest', 'EasyEnsemble', 'RUSBoost', 'cost sensitive', 'validation FPR threshold', 'prevalence simulation'])}

def attach_balance(steps, estimator, method, seed):
    from imblearn.pipeline import Pipeline
    from imblearn.under_sampling import RandomUnderSampler, TomekLinks, EditedNearestNeighbours, NearMiss
    from imblearn.over_sampling import RandomOverSampler, SMOTE, BorderlineSMOTE, ADASYN, KMeansSMOTE
    from imblearn.combine import SMOTETomek, SMOTEENN
    from imblearn.ensemble import BalancedRandomForestClassifier, EasyEnsembleClassifier, RUSBoostClassifier
    if method in {'B01', 'B02', 'B17'}:
        if 'class_weight' not in estimator.get_params():
            raise ValueError('Classifier has no class_weight parameter')
        estimator = clone(estimator).set_params(class_weight='balanced' if method == 'B01' else {0: 1, 1: 3 if method == 'B02' else 5})
    elif method in {'B14', 'B15', 'B16'}:
        if type(estimator).__name__ != 'RandomForestClassifier':
            raise ValueError('Ensemble replacement uses M05 as anchor only')
        estimator = {'B14': BalancedRandomForestClassifier, 'B15': EasyEnsembleClassifier, 'B16': RUSBoostClassifier}[method](random_state=seed)
    else:
        sampler = {'B03': RandomUnderSampler(random_state=seed), 'B04': RandomOverSampler(random_state=seed), 'B05': SMOTE(random_state=seed, k_neighbors=3), 'B06': BorderlineSMOTE(random_state=seed, k_neighbors=3), 'B07': ADASYN(random_state=seed, n_neighbors=3), 'B08': KMeansSMOTE(random_state=seed, k_neighbors=3), 'B09': TomekLinks(), 'B10': EditedNearestNeighbours(), 'B11': NearMiss(), 'B12': SMOTETomek(random_state=seed), 'B13': SMOTEENN(random_state=seed)}[method]
        steps = steps + [('resampling', sampler)]
    return Pipeline(steps + [('classifier', estimator)])
