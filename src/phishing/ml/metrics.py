import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def safe_divide(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def get_scores(model, features):
    if hasattr(model, "predict_proba"):
        positive_index = list(model.classes_).index(1)

        return (
            model.predict_proba(features)[:, positive_index],
            "probability",
        )

    if hasattr(model, "decision_function"):
        return (
            model.decision_function(features),
            "decision_function",
        )

    raise ValueError("Continuous prediction scores unavailable")


def tpr_at_fpr(labels, scores, target=0.01):
    fpr, tpr, _ = roc_curve(
        labels,
        scores,
        drop_intermediate=False,
    )

    valid = fpr <= target

    return float(tpr[valid].max()) if valid.any() else 0.0


def evaluate_predictions(
    labels,
    predictions,
    scores,
):
    tn, fp, fn, tp = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1],
    ).ravel()

    specificity = safe_divide(
        tn,
        tn + fp,
    )

    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "precision": float(
            precision_score(
                labels,
                predictions,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                labels,
                predictions,
                zero_division=0,
            )
        ),
        "f1": float(
            f1_score(
                labels,
                predictions,
                zero_division=0,
            )
        ),
        "f2": float(
            fbeta_score(
                labels,
                predictions,
                beta=2,
                zero_division=0,
            )
        ),
        "specificity": float(specificity),
        "fpr": float(safe_divide(fp, fp + tn)),
        "fnr": float(safe_divide(fn, fn + tp)),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "average_precision": float(average_precision_score(labels, scores)),
        "mcc": float(
            matthews_corrcoef(
                labels,
                predictions,
            )
        ),
        "tpr_at_fpr_1pct": tpr_at_fpr(
            labels,
            scores,
            target=0.01,
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def select_threshold(
    labels,
    scores,
    target_fpr=0.01,
):
    """
    Select an operating threshold using
    validation data only.
    """

    fpr, tpr, thresholds = roc_curve(
        labels,
        scores,
        drop_intermediate=False,
    )

    valid = np.flatnonzero(fpr <= target_fpr)

    if not len(valid):
        raise ValueError("No valid threshold found")

    best = valid[np.argmax(tpr[valid])]

    threshold = float(thresholds[best])

    return {
        "threshold": threshold,
        "validation_fpr": float(fpr[best]),
        "validation_tpr": float(tpr[best]),
        "target_fpr": target_fpr,
    }
