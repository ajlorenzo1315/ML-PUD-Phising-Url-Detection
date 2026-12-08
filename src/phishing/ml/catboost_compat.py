"""CatBoost adapter for the scikit-learn estimator tag protocol."""
from catboost import CatBoostClassifier
from sklearn.base import BaseEstimator, ClassifierMixin


class CompatibleCatBoostClassifier(ClassifierMixin, CatBoostClassifier, BaseEstimator):
    """Keep CatBoost parameters and fit implementation; supply sklearn tags."""
