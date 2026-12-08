from functools import partial
from packaging.version import Version
import sklearn

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis,
)
from sklearn.ensemble import (
    ExtraTreesClassifier,
    RandomForestClassifier,
)
from sklearn.feature_selection import (
    RFE,
    SelectFromModel,
    SelectKBest,
    SequentialFeatureSelector,
    VarianceThreshold,
    chi2,
    f_classif,
    mutual_info_classif,
)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

from phishing.features import FEATURE_NAMES
from phishing.ml.feature_groups import get_feature_subset

CONTINUOUS_FEATURES = {
    "ratio_digits_url",
    "ratio_digits_host",
    "entropy_url",
    "entropy_host",
}


def describe_fitted_selector(
    model,
    features,
):
    selector = model.named_steps["selection"]

    if isinstance(selector, str):
        if selector == "passthrough":
            return {
                "input_features": len(FEATURE_NAMES),
                "output_features": len(FEATURE_NAMES),
                "selected_features": list(FEATURE_NAMES),
                "representation_type": "original",
            }

    probe = features.iloc[:1]

    transformed = selector.transform(probe)

    final_selector = selector

    if isinstance(selector, Pipeline):
        final_selector = selector.steps[-1][1]

    if hasattr(final_selector, "get_support"):
        support = final_selector.get_support()

        selected = [
            name
            for name, keep in zip(
                FEATURE_NAMES,
                support,
                strict=True,
            )
            if keep
        ]

        representation = "selected"

    else:
        selected = None
        representation = "projection"

    result = {
        "input_features": len(FEATURE_NAMES),
        "output_features": int(transformed.shape[1]),
        "selected_features": selected,
        "representation_type": representation,
    }

    if isinstance(final_selector, SafeAnovaSelector):
        result["constant_features_removed"] = final_selector.constant_features_
        result["effective_k"] = final_selector.effective_k_

    if hasattr(
        final_selector,
        "explained_variance_ratio_",
    ):
        explained = final_selector.explained_variance_ratio_

        if np.isfinite(explained).all():
            result["explained_variance_ratio"] = explained.tolist()

            result["total_explained_variance"] = float(explained.sum())

    return result


class SafeAnovaSelector(TransformerMixin, BaseEstimator):
    """Fit-time filtering of constant inputs before ANOVA, with original-column support.

    This is fitted separately in every training fold. Validation/test sets never
    influence the variance filter or the chosen features.
    """

    def __init__(self, k=10):
        self.k = k

    def fit(self, X, y):
        array = np.asarray(X, dtype=np.float64)
        if array.ndim != 2 or array.shape[1] == 0:
            raise ValueError("ANOVA expects a nonempty two-dimensional feature matrix")
        if not np.isfinite(array).all():
            raise ValueError("ANOVA requires finite numeric features")
        self.n_features_in_ = array.shape[1]
        self.feature_names_in_ = (
            np.asarray(X.columns, dtype=object)
            if hasattr(X, "columns") else np.asarray([f"x{i}" for i in range(array.shape[1])])
        )
        self.variance_filter_ = VarianceThreshold(threshold=0.0)
        reduced = self.variance_filter_.fit_transform(array)
        self.constant_features_ = self.feature_names_in_[~self.variance_filter_.get_support()].tolist()
        self.effective_k_ = min(int(self.k), reduced.shape[1])
        if self.effective_k_ < 1:
            raise ValueError("ANOVA needs at least one nonconstant feature")
        self.anova_ = SelectKBest(score_func=f_classif, k=self.effective_k_)
        self.anova_.fit(reduced, y)
        self.support_ = np.zeros(self.n_features_in_, dtype=bool)
        self.support_[np.flatnonzero(self.variance_filter_.get_support())[self.anova_.get_support()]] = True
        self.scores_ = np.full(self.n_features_in_, np.nan)
        self.scores_[self.variance_filter_.get_support()] = self.anova_.scores_
        return self

    def transform(self, X):
        check_is_fitted(self, "support_")
        if hasattr(X, "iloc"):
            return X.iloc[:, self.support_]
        return np.asarray(X)[:, self.support_]

    def get_support(self, indices=False):
        check_is_fitted(self, "support_")
        return np.flatnonzero(self.support_) if indices else self.support_.copy()

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "support_")
        names = self.feature_names_in_ if input_features is None else np.asarray(input_features)
        return names[self.support_]


def l1_logistic_regression(seed=42):
    """Keep the intended L1 feature selection on both sklearn 1.7 and >=1.8."""
    options = dict(solver="liblinear", C=0.1, max_iter=2000, random_state=seed)
    if Version(sklearn.__version__) >= Version("1.8"):
        return LogisticRegression(l1_ratio=1.0, **options)
    return LogisticRegression(penalty="l1", **options)


class FixedFeatureSelector(
    TransformerMixin,
    BaseEstimator,
):
    def __init__(self, features):
        self.features = features

    def fit(self, features, labels=None):
        self.feature_names_in_ = np.asarray(
            features.columns,
            dtype=object,
        )

        self.n_features_in_ = len(self.feature_names_in_)

        missing = set(self.features) - set(self.feature_names_in_)

        if missing:
            raise ValueError(f"Missing features: {missing}")

        self.support_ = np.isin(
            self.feature_names_in_,
            self.features,
        )

        return self

    def transform(self, features):
        check_is_fitted(self, "support_")

        return features.loc[:, self.get_feature_names_out()]

    def get_support(self):
        check_is_fitted(self, "support_")

        return self.support_.copy()

    def get_feature_names_out(
        self,
        input_features=None,
    ):
        check_is_fitted(self, "support_")

        return self.feature_names_in_[self.support_]


class CorrelationSelector(
    TransformerMixin,
    BaseEstimator,
):
    def __init__(self, threshold=0.95):
        self.threshold = threshold

    def fit(self, features, labels=None):
        if not 0 < self.threshold <= 1:
            raise ValueError("Invalid correlation threshold")

        self.feature_names_in_ = np.asarray(
            features.columns,
            dtype=object,
        )

        self.n_features_in_ = len(self.feature_names_in_)

        correlation = features.corr(method="pearson").abs()

        selected = []

        for feature in self.feature_names_in_:
            if not selected:
                selected.append(feature)
                continue

            redundant = (
                correlation.loc[
                    feature,
                    selected,
                ]
                .ge(self.threshold)
                .any()
            )

            if not redundant:
                selected.append(feature)

        self.support_ = np.isin(
            self.feature_names_in_,
            selected,
        )

        return self

    def transform(self, features):
        check_is_fitted(self, "support_")

        return features.loc[:, self.get_feature_names_out()]

    def get_support(self):
        check_is_fitted(self, "support_")

        return self.support_.copy()

    def get_feature_names_out(
        self,
        input_features=None,
    ):
        check_is_fitted(self, "support_")

        return self.feature_names_in_[self.support_]


def mutual_information_scores(
    features,
    labels,
    seed=42,
):
    discrete_mask = [name not in CONTINUOUS_FEATURES for name in FEATURE_NAMES]

    return mutual_info_classif(
        features,
        labels,
        discrete_features=discrete_mask,
        random_state=seed,
    )


def build_selector(
    config,
    seed=42,
    n_jobs=4,
    inner_cv=None,
):
    method = config.get("method", "all")
    k = config.get("k", 10)

    if config.get("uses_k") and not (1 <= k <= len(FEATURE_NAMES)):
        raise ValueError(f"Invalid feature count: {k}")

    if method == "all":
        return "passthrough"

    if method in {"group", "exclude_group"}:
        selected = get_feature_subset(
            group=config["group"],
            exclude=method == "exclude_group",
        )

        return FixedFeatureSelector(
            features=selected,
        )

    if method == "variance":
        return VarianceThreshold(
            threshold=config.get(
                "threshold",
                0.0,
            )
        )

    if method == "anova":
        return SafeAnovaSelector(k=k)

    if method == "mutual_information":
        return SelectKBest(
            score_func=partial(
                mutual_information_scores,
                seed=seed,
            ),
            k=k,
        )

    if method == "chi2":
        return SelectKBest(
            score_func=chi2,
            k=k,
        )

    if method == "correlation":
        return CorrelationSelector(
            threshold=config.get(
                "threshold",
                0.95,
            )
        )

    if method == "rfe":
        estimator = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=2000,
                        random_state=seed,
                    ),
                ),
            ]
        )

        return RFE(
            estimator=estimator,
            n_features_to_select=k,
            step=0.20,
            importance_getter=("named_steps.classifier.coef_"),
        )

    if method in {
        "sequential_forward",
        "sequential_backward",
    }:
        if inner_cv is None:
            raise ValueError("Explicit inner CV is required")

        estimator = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=1000,
                        random_state=seed,
                    ),
                ),
            ]
        )

        direction = "forward" if method == "sequential_forward" else "backward"

        return SequentialFeatureSelector(
            estimator=estimator,
            n_features_to_select=k,
            direction=direction,
            scoring="f1",
            cv=inner_cv,
            n_jobs=n_jobs,
        )

    if method == "l1":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "selection",
                    SelectFromModel(
                        estimator=l1_logistic_regression(seed),
                        threshold=-np.inf,
                        max_features=k,
                    ),
                ),
            ]
        )

    if method in {
        "random_forest",
        "extra_trees",
    }:
        estimator_class = (
            RandomForestClassifier
            if method == "random_forest"
            else ExtraTreesClassifier
        )

        estimator = estimator_class(
            n_estimators=100,
            max_depth=15,
            random_state=seed,
            n_jobs=n_jobs,
        )

        return SelectFromModel(
            estimator=estimator,
            threshold=-np.inf,
            max_features=k,
        )

    if method == "pca":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "projection",
                    PCA(
                        n_components=k,
                        random_state=seed,
                    ),
                ),
            ]
        )

    if method == "svd":
        return Pipeline(
            [
                (
                    "scaler",
                    StandardScaler(
                        with_mean=False,
                    ),
                ),
                (
                    "projection",
                    TruncatedSVD(
                        n_components=k,
                        random_state=seed,
                    ),
                ),
            ]
        )

    if method == "lda":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "projection",
                    LinearDiscriminantAnalysis(
                        n_components=1,
                    ),
                ),
            ]
        )

    raise ValueError(f"Unknown selection method: {method}")
