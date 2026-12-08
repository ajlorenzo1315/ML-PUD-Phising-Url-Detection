import time

import numpy as np
import optuna
from sklearn.base import clone
from sklearn.experimental import (
    enable_halving_search_cv,  # noqa: F401
)
from sklearn.metrics import (
    fbeta_score,
    get_scorer,
    make_scorer,
    matthews_corrcoef,
)
from sklearn.model_selection import (
    GridSearchCV,
    HalvingGridSearchCV,
    HalvingRandomSearchCV,
    ParameterGrid,
    RandomizedSearchCV,
    cross_val_score,
)

from phishing.ml.optimization.search_spaces import (
    CONTINUOUS_SPACES,
    RESOURCE_PARAMETERS,
    count_grid,
    get_search_space,
    suggest_parameters,
)


def resolve_scoring(name):
    if name == "mcc":
        return make_scorer(matthews_corrcoef)

    if name == "f2":
        return make_scorer(
            fbeta_score,
            beta=2,
            zero_division=0,
        )

    return get_scorer(name)


def evaluate_candidate(
    model,
    features,
    labels,
    cv,
    scoring,
):
    scores = cross_val_score(
        model,
        features,
        labels,
        cv=cv,
        scoring=scoring,
        n_jobs=1,
        error_score="raise",
    )

    return float(scores.mean())


def prefix_parameters(parameters):
    return {f"classifier__{name}": value for name, value in parameters.items()}


def manual_search(
    model,
    model_id,
    features,
    labels,
    cv,
    scoring,
):
    grid = list(ParameterGrid(get_search_space(model_id)))

    positions = np.unique(
        np.linspace(
            0,
            len(grid) - 1,
            min(5, len(grid)),
            dtype=int,
        )
    )

    candidates = [
        {},
        *[grid[index] for index in positions],
    ]

    records = []

    for parameters in candidates:
        candidate = clone(model)

        candidate.set_params(**parameters)

        score = evaluate_candidate(
            candidate,
            features,
            labels,
            cv,
            scoring,
        )

        records.append(
            {
                "params": parameters,
                "score": score,
            }
        )

    best = max(
        records,
        key=lambda item: item["score"],
    )

    return {
        "best_params": best["params"],
        "best_cv_score": best["score"],
        "candidate_count": len(records),
        "history": records,
    }


def sklearn_search(
    model,
    model_id,
    method,
    features,
    labels,
    cv,
    scoring,
    trials,
    seed,
):
    space = get_search_space(model_id)

    common = {
        "estimator": model,
        "cv": cv,
        "scoring": scoring,
        "n_jobs": 1,
        "refit": False,
        "error_score": "raise",
        "return_train_score": False,
    }

    if method == "grid":
        search = GridSearchCV(
            param_grid=space,
            **common,
        )

    elif method == "random":
        search = RandomizedSearchCV(
            param_distributions=space,
            n_iter=min(
                trials,
                count_grid(model_id),
            ),
            random_state=seed,
            **common,
        )

    elif method in {
        "halving_grid",
        "halving_random",
    }:
        if model_id not in RESOURCE_PARAMETERS:
            raise ValueError("Unsupported halving resource")

        resource = "classifier__" + RESOURCE_PARAMETERS[model_id]

        space.pop(resource)

        halving = {
            "resource": resource,
            "factor": 3,
            "min_resources": 30,
            "max_resources": 270,
            "random_state": seed,
            **common,
        }

        if method == "halving_grid":
            search = HalvingGridSearchCV(
                param_grid=space,
                **halving,
            )

        else:
            search = HalvingRandomSearchCV(
                param_distributions=space,
                n_candidates=min(
                    trials,
                    len(ParameterGrid(space)),
                ),
                **halving,
            )

    else:
        raise ValueError(f"Unknown search method: {method}")

    search.fit(
        features,
        labels,
    )

    history = []

    results = search.cv_results_

    for index, parameters in enumerate(results["params"]):
        score = float(results["mean_test_score"][index])

        record = {
            "params": parameters,
            "score": (score if np.isfinite(score) else None),
        }

        if "iter" in results:
            record["iteration"] = int(results["iter"][index])

            record["resources"] = int(results["n_resources"][index])

        history.append(record)

    return {
        "best_params": search.best_params_,
        "best_cv_score": float(search.best_score_),
        "candidate_count": len(history),
        "history": history,
    }


def optuna_search(
    model,
    model_id,
    method,
    features,
    labels,
    cv,
    scoring,
    trials,
    seed,
    timeout_seconds,
):
    multiobjective = method == "multiobjective"

    if method == "gp":
        sampler = optuna.samplers.GPSampler(
            seed=seed,
        )

    elif method == "cmaes":
        if model_id not in CONTINUOUS_SPACES:
            raise ValueError("No continuous search space")

        if len(CONTINUOUS_SPACES[model_id]) < 2:
            raise ValueError("CMA-ES requires at least two tunable dimensions")

        sampler = optuna.samplers.CmaEsSampler(
            seed=seed,
        )

    elif multiobjective:
        sampler = optuna.samplers.NSGAIISampler(
            seed=seed,
        )

    else:
        sampler = optuna.samplers.TPESampler(
            seed=seed,
        )

    study = optuna.create_study(
        sampler=sampler,
        **(
            {"directions": ["maximize", "minimize"]}
            if multiobjective
            else {"direction": "maximize"}
        ),
    )

    def objective(trial):
        parameters = suggest_parameters(
            trial,
            model_id,
            continuous_only=(method == "cmaes"),
        )

        candidate = clone(model)

        candidate.set_params(**prefix_parameters(parameters))

        started = time.perf_counter()

        score = evaluate_candidate(
            candidate,
            features,
            labels,
            cv,
            scoring,
        )

        duration = time.perf_counter() - started

        trial.set_user_attr(
            "evaluation_seconds",
            duration,
        )

        if multiobjective:
            return score, duration

        return score

    study.optimize(
        objective,
        n_trials=trials,
        timeout=timeout_seconds,
        n_jobs=1,
    )

    if multiobjective:
        frontier = study.best_trials

        best_score = max(trial.values[0] for trial in frontier)

        eligible = [
            trial for trial in frontier if trial.values[0] >= (best_score - 0.005)
        ]

        best = min(
            eligible,
            key=lambda trial: trial.values[1],
        )

        score = best.values[0]

    else:
        best = study.best_trial
        score = best.value

    return {
        "best_params": prefix_parameters(best.params),
        "best_cv_score": float(score),
        "candidate_count": len(study.trials),
        "history": [
            {
                "trial": trial.number,
                "params": trial.params,
                "values": trial.values,
                "state": trial.state.name,
                "duration_seconds": (
                    trial.duration.total_seconds() if trial.duration else None
                ),
            }
            for trial in study.trials
        ],
    }


def hyperband_search(
    model,
    model_id,
    features,
    labels,
    cv,
    scoring,
    trials,
    seed,
    timeout_seconds,
):
    if model_id not in RESOURCE_PARAMETERS:
        raise ValueError("Unsupported Hyperband resource")

    resource = RESOURCE_PARAMETERS[model_id]

    pruner = optuna.pruners.HyperbandPruner(
        min_resource=30,
        max_resource=270,
        reduction_factor=3,
    )

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(
            seed=seed,
        ),
        pruner=pruner,
        study_name="ml-pud-hyperband",
    )

    def objective(trial):
        parameters = suggest_parameters(
            trial,
            model_id,
            exclude={resource},
        )

        for budget in [30, 90, 270]:
            candidate = clone(model)

            candidate.set_params(
                **prefix_parameters(
                    {
                        **parameters,
                        resource: budget,
                    }
                )
            )

            score = evaluate_candidate(
                candidate,
                features,
                labels,
                cv,
                scoring,
            )

            trial.report(
                score,
                step=budget,
            )

            if budget < 270 and trial.should_prune():
                raise optuna.TrialPruned()

        return score

    study.optimize(
        objective,
        n_trials=trials,
        timeout=timeout_seconds,
        n_jobs=1,
    )

    best = study.best_trial

    return {
        "best_params": prefix_parameters(
            {
                **best.params,
                resource: 270,
            }
        ),
        "best_cv_score": float(best.value),
        "candidate_count": len(study.trials),
        "history": [
            {
                "trial": trial.number,
                "params": trial.params,
                "state": trial.state.name,
                "value": trial.value,
                "intermediate_values": (trial.intermediate_values),
            }
            for trial in study.trials
        ],
    }


def optimize_model(
    model,
    model_id,
    features,
    labels,
    cv,
    config,
    seed=42,
):
    method = config.get(
        "method",
        "baseline",
    )

    if method == "baseline":
        return model, {
            "method": "baseline",
            "best_params": {},
            "candidate_count": 0,
            "optimization_seconds": 0.0,
            "history": [],
        }

    scoring = resolve_scoring(config.get("scoring", "f1"))

    trials = config.get("trials", 30)

    timeout = config.get(
        "timeout_seconds",
        3600,
    )

    started = time.perf_counter()

    if method == "manual":
        result = manual_search(
            model,
            model_id,
            features,
            labels,
            cv,
            scoring,
        )

    elif method in {
        "grid",
        "random",
        "halving_grid",
        "halving_random",
    }:
        result = sklearn_search(
            model,
            model_id,
            method,
            features,
            labels,
            cv,
            scoring,
            trials,
            seed,
        )

    elif method in {
        "gp",
        "tpe",
        "cmaes",
        "multiobjective",
    }:
        result = optuna_search(
            model,
            model_id,
            method,
            features,
            labels,
            cv,
            scoring,
            trials,
            seed,
            timeout,
        )

    elif method == "hyperband":
        result = hyperband_search(
            model,
            model_id,
            features,
            labels,
            cv,
            scoring,
            trials,
            seed,
            timeout,
        )

    else:
        raise ValueError(f"Unknown optimization method: {method}")

    optimized = clone(model)

    optimized.set_params(**result["best_params"])

    result["method"] = method

    result["optimization_seconds"] = time.perf_counter() - started

    return optimized, result
