from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import (
    LogisticRegression,
    SGDClassifier,
)
from sklearn.naive_bayes import (
    BernoulliNB,
    GaussianNB,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier

from phishing.ml.feature_selection import build_selector
from phishing.ml.representations import (
    SafeDenseTransformer,
    build_representation,
)

SCALED_MODELS = {
    "M01",
    "M07",
    "M08",
    "M09",
    "M10",
}


def build_model(
    model_id,
    config,
    seed=42,
    n_jobs=4,
    inner_cv=None,
):
    params = config.get("params", {}).copy()

    if model_id == "M00":
        estimator = DummyClassifier(
            **params,
        )

    elif model_id == "M01":
        estimator = LogisticRegression(
            random_state=seed,
            **params,
        )

    elif model_id == "M02":
        estimator = GaussianNB(
            **params,
        )

    elif model_id == "M03":
        estimator = BernoulliNB(
            **params,
        )

    elif model_id == "M04":
        estimator = DecisionTreeClassifier(
            random_state=seed,
            **params,
        )

    elif model_id == "M05":
        estimator = RandomForestClassifier(
            random_state=seed,
            n_jobs=n_jobs,
            **params,
        )

    elif model_id == "M06":
        estimator = ExtraTreesClassifier(
            random_state=seed,
            n_jobs=n_jobs,
            **params,
        )

    elif model_id == "M07":
        estimator = KNeighborsClassifier(
            n_jobs=n_jobs,
            **params,
        )

    elif model_id == "M08":
        estimator = LinearSVC(
            random_state=seed,
            **params,
        )

    elif model_id == "M09":
        estimator = SVC(
            random_state=seed,
            **params,
        )

    elif model_id == "M10":
        estimator = SGDClassifier(
            random_state=seed,
            **params,
        )

    elif model_id == "M11":
        estimator = AdaBoostClassifier(
            random_state=seed,
            **params,
        )

    elif model_id == "M12":
        estimator = HistGradientBoostingClassifier(
            random_state=seed,
            **params,
        )

    elif model_id == "M13":
        from xgboost import XGBClassifier

        estimator = XGBClassifier(
            random_state=seed,
            n_jobs=n_jobs,
            **params,
        )

    elif model_id == "M14":
        from lightgbm import LGBMClassifier

        estimator = LGBMClassifier(
            random_state=seed,
            n_jobs=n_jobs,
            **params,
        )

    elif model_id == "M15":
        from catboost import CatBoostClassifier

        estimator = CatBoostClassifier(
            random_seed=seed,
            thread_count=n_jobs,
            **params,
        )

    else:
        raise ValueError(f"Unknown model: {model_id}")

    preprocessing = StandardScaler() if model_id in SCALED_MODELS else "passthrough"

    selection_config = config.get(
        "feature_selection",
        {"method": "all"},
    )

    selector = build_selector(
        config=selection_config,
        seed=seed,
        n_jobs=n_jobs,
        inner_cv=inner_cv,
    )

    representation_config = config.get(
        "representation",
        {"id": "R01"},
    )

    representation_id = representation_config["id"]

    selection_config = config.get(
        "feature_selection",
        {"method": "all"},
    )

    is_textual = representation_id != "R01"

    if is_textual and (selection_config["method"] != "all"):
        raise ValueError(
            "URL-v1 feature selection cannot be applied to textual representations"
        )

    representation = build_representation(
        config=representation_config,
        seed=seed,
    )

    if is_textual:
        selector = "passthrough"

        preprocessing = (
            StandardScaler(with_mean=False)
            if model_id in SCALED_MODELS
            else "passthrough"
        )

    else:
        selector = build_selector(
            config=selection_config,
            seed=seed,
            n_jobs=n_jobs,
            inner_cv=inner_cv,
        )

        preprocessing = StandardScaler() if model_id in SCALED_MODELS else "passthrough"

    dense_transformer = (
        SafeDenseTransformer(maximum_mb=512)
        if is_textual and model_id in {"M02", "M12"}
        else "passthrough"
    )

    return Pipeline(
        [
            ("representation", representation),
            ("selection", selector),
            ("preprocessing", preprocessing),
            ("dense_conversion", dense_transformer),
            ("classifier", estimator),
        ]
    )
