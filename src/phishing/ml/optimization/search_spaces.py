from sklearn.model_selection import ParameterGrid

SEARCH_SPACES = {
    "M00": {
        "strategy": ["prior", "most_frequent", "stratified"],
    },
    "M01": {
        "C": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0],
        "class_weight": [None, "balanced"],
    },
    "M02": {
        "var_smoothing": [
            1e-12,
            1e-11,
            1e-10,
            1e-9,
            1e-8,
            1e-7,
            1e-6,
        ],
    },
    "M03": {
        "alpha": [0.01, 0.1, 0.5, 1.0, 5.0],
        "binarize": [0.0, 0.1, 0.5, 1.0],
    },
    "M04": {
        "max_depth": [5, 10, 20, 30, None],
        "min_samples_leaf": [1, 2, 5, 10],
        "min_samples_split": [2, 5, 10],
        "criterion": ["gini", "entropy"],
    },
    "M05": {
        "n_estimators": [100, 200, 300, 500],
        "max_depth": [10, 20, 30, None],
        "min_samples_leaf": [1, 2, 5],
        "max_features": ["sqrt", "log2", 0.5],
    },
    "M06": {
        "n_estimators": [100, 200, 300, 500],
        "max_depth": [10, 20, 30, None],
        "min_samples_leaf": [1, 2, 5],
        "max_features": ["sqrt", "log2", 0.5],
    },
    "M07": {
        "n_neighbors": [3, 5, 7, 11, 21],
        "weights": ["uniform", "distance"],
        "p": [1, 2],
    },
    "M08": {
        "C": [0.001, 0.01, 0.1, 1.0, 10.0],
        "class_weight": [None, "balanced"],
    },
    "M09": {
        "C": [0.1, 1.0, 10.0, 100.0],
        "gamma": ["scale", "auto", 0.001, 0.01],
        "class_weight": [None, "balanced"],
    },
    "M10": {
        "alpha": [1e-6, 1e-5, 1e-4, 1e-3],
        "penalty": ["l2", "l1", "elasticnet"],
        "l1_ratio": [0.15, 0.5, 0.85],
    },
    "M11": {
        "n_estimators": [50, 100, 200, 300],
        "learning_rate": [0.01, 0.1, 0.5, 1.0],
    },
    "M12": {
        "max_iter": [100, 200, 300],
        "learning_rate": [0.01, 0.05, 0.1],
        "max_leaf_nodes": [15, 31, 63],
        "l2_regularization": [0.0, 0.1, 1.0],
    },
    "M13": {
        "n_estimators": [100, 200, 300, 500],
        "max_depth": [3, 5, 7, 9],
        "learning_rate": [0.01, 0.05, 0.1],
        "subsample": [0.7, 0.85, 1.0],
        "colsample_bytree": [0.7, 0.85, 1.0],
        "reg_lambda": [0.1, 1.0, 10.0],
    },
    "M14": {
        "n_estimators": [100, 200, 300, 500],
        "num_leaves": [15, 31, 63, 127],
        "learning_rate": [0.01, 0.05, 0.1],
        "min_child_samples": [10, 20, 50],
        "reg_lambda": [0.1, 1.0, 10.0],
    },
    "M15": {
        "iterations": [100, 200, 300, 500],
        "depth": [4, 6, 8, 10],
        "learning_rate": [0.01, 0.05, 0.1],
        "l2_leaf_reg": [1.0, 3.0, 10.0],
    },
}


RESOURCE_PARAMETERS = {
    "M05": "n_estimators",
    "M06": "n_estimators",
    "M11": "n_estimators",
    "M12": "max_iter",
    "M13": "n_estimators",
    "M14": "n_estimators",
    "M15": "iterations",
}


CONTINUOUS_SPACES = {
    "M01": {
        "C": (0.001, 100.0, True),
    },
    "M02": {
        "var_smoothing": (1e-12, 1e-6, True),
    },
    "M03": {
        "alpha": (0.001, 10.0, True),
        "binarize": (0.0, 1.0, False),
    },
    "M08": {
        "C": (0.001, 100.0, True),
    },
    "M09": {
        "C": (0.01, 100.0, True),
        "gamma": (1e-5, 1.0, True),
    },
    "M10": {
        "alpha": (1e-7, 1e-2, True),
    },
    "M13": {
        "learning_rate": (0.005, 0.3, True),
        "subsample": (0.5, 1.0, False),
        "colsample_bytree": (0.5, 1.0, False),
        "reg_lambda": (0.001, 100.0, True),
    },
    "M14": {
        "learning_rate": (0.005, 0.3, True),
        "reg_lambda": (0.001, 100.0, True),
    },
    "M15": {
        "learning_rate": (0.005, 0.3, True),
        "l2_leaf_reg": (0.1, 100.0, True),
    },
}


def get_search_space(model_id, prefix=True):
    space = SEARCH_SPACES[model_id]

    if prefix:
        return {f"classifier__{name}": values for name, values in space.items()}

    return space.copy()


def count_grid(model_id):
    return len(ParameterGrid(get_search_space(model_id)))


def suggest_parameters(
    trial,
    model_id,
    continuous_only=False,
    exclude=None,
):
    exclude = set(exclude or [])

    parameters = {}

    if continuous_only:
        for name, bounds in CONTINUOUS_SPACES.get(model_id, {}).items():
            if name in exclude:
                continue

            low, high, logarithmic = bounds

            parameters[name] = trial.suggest_float(
                name,
                low,
                high,
                log=logarithmic,
            )

    else:
        for name, values in SEARCH_SPACES[model_id].items():
            if name in exclude:
                continue

            parameters[name] = trial.suggest_categorical(
                name,
                values,
            )

    return parameters

SEARCH_SPACES.update({'M16':{'n_estimators':[50,100,200],'max_depth':[2,3,5],'learning_rate':[.03,.1]},'M17':{'n_estimators':[20,50,100],'max_samples':[.5,.8,1.]},'M18':{'alpha':[.01,.1,1.,10.]},'M19':{'alpha':[.0001,.001,.01],'learning_rate_init':[.0005,.001,.005]}})
RESOURCE_PARAMETERS.update({'M16':'n_estimators','M17':'n_estimators'})
CONTINUOUS_SPACES['M19']={'alpha':(.00001,.1,True),'learning_rate_init':(.0001,.01,True)}
