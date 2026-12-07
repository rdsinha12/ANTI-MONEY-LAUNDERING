"""Model evaluation (proposal section 7.10).

Five core metrics - PR-AUC (primary), MCC, F2, F1, ROC-AUC - plus precision,
recall and the confusion matrix.

PR-AUC definition
-----------------
``pr_auc_ap``    : average precision (step-wise area, ``sklearn.metrics.
                   average_precision_score``).  This is the proposal-aligned
                   selection metric: it is what scikit-learn's
                   ``"average_precision"`` scorer optimises in a randomised
                   search and it is not optimistically biased by interpolation.
``pr_auc_trapz`` : trapezoidal area under the precision-recall curve, reported
                   separately and never used for selection.

Threshold metrics use an operating threshold chosen exclusively from pooled
inner out-of-fold predictions (``select_threshold``); it is frozen before the
outer test fold is scored.  Undefined metrics are returned as ``None`` together
with the reason - they are never replaced by a manufactured score.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_auc_score

THRESHOLD_FREE_METRICS = ("pr_auc_ap", "pr_auc_trapz", "roc_auc")
THRESHOLD_METRICS = ("precision", "recall", "f1", "f2", "mcc")
CORE_METRICS = ("pr_auc_ap", "mcc", "f2", "f1", "roc_auc")
ALL_METRICS = THRESHOLD_FREE_METRICS + THRESHOLD_METRICS


def threshold_free_metrics(y_true: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
    """PR-AUC (both definitions) and ROC-AUC from prediction scores."""
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=np.float64)
    out: dict[str, Any] = {"undefined": {}}
    n_pos = int(y_true.sum())
    n_neg = int(len(y_true) - n_pos)
    if not np.all(np.isfinite(scores)):
        reason = "prediction scores contain non-finite values"
        for name in THRESHOLD_FREE_METRICS:
            out[name] = None
            out["undefined"][name] = reason
        return out
    if n_pos == 0:
        for name in ("pr_auc_ap", "pr_auc_trapz"):
            out[name] = None
            out["undefined"][name] = "no positive observations in the evaluation partition"
    else:
        out["pr_auc_ap"] = float(average_precision_score(y_true, scores))
        precision, recall, _ = precision_recall_curve(y_true, scores)
        out["pr_auc_trapz"] = float(auc(recall, precision))
    if n_pos == 0 or n_neg == 0:
        out["roc_auc"] = None
        out["undefined"]["roc_auc"] = "ROC-AUC needs both classes in the evaluation partition"
    else:
        out["roc_auc"] = float(roc_auc_score(y_true, scores))
    return out


def confusion_counts(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, int]:
    """Confusion matrix at ``scores >= threshold``."""
    y_true = np.asarray(y_true).astype(bool)
    predicted = np.asarray(scores) >= threshold
    tp = int(np.sum(predicted & y_true))
    fp = int(np.sum(predicted & ~y_true))
    fn = int(np.sum(~predicted & y_true))
    tn = int(np.sum(~predicted & ~y_true))
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn}


def metrics_from_confusion(tp: int, fp: int, tn: int, fn: int) -> dict[str, Any]:
    """Precision, recall, F1, F2 and MCC from confusion counts, with explicit undefined cases."""
    out: dict[str, Any] = {"undefined": {}}

    def undefined(name: str, reason: str) -> None:
        out[name] = None
        out["undefined"][name] = reason

    if tp + fp == 0:
        undefined("precision", "no positive predictions at the operating threshold (TP + FP = 0)")
    else:
        out["precision"] = tp / (tp + fp)
    if tp + fn == 0:
        undefined("recall", "no positive observations in the evaluation partition (TP + FN = 0)")
    else:
        out["recall"] = tp / (tp + fn)
    for name, beta in (("f1", 1.0), ("f2", 2.0)):
        denominator = (1 + beta**2) * tp + beta**2 * fn + fp
        if denominator == 0:
            undefined(name, "no positive observations and no positive predictions")
        else:
            out[name] = (1 + beta**2) * tp / denominator
    product = float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn)
    if product == 0.0:
        undefined("mcc", "a confusion-matrix marginal is zero (single predicted or observed class)")
    else:
        out["mcc"] = (float(tp) * tn - float(fp) * fn) / float(np.sqrt(product))
    return out


def threshold_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, Any]:
    counts = confusion_counts(y_true, scores, threshold)
    return {**metrics_from_confusion(**counts), **counts, "threshold": float(threshold)}


def evaluate_predictions(y_true: np.ndarray, scores: np.ndarray, threshold: float,
                         reference_threshold: float = 0.5) -> dict[str, Any]:
    """Full metric record for one evaluation partition."""
    y_true = np.asarray(y_true).astype(int)
    free = threshold_free_metrics(y_true, scores)
    at_threshold = threshold_metrics(y_true, scores, threshold)
    at_reference = threshold_metrics(y_true, scores, reference_threshold)
    undefined = {**free.pop("undefined"), **at_threshold.pop("undefined")}
    reference_undefined = at_reference.pop("undefined")
    record: dict[str, Any] = {**free, **at_threshold}
    record["undefined"] = undefined
    record["n_evaluated"] = int(len(y_true))
    record["n_positive"] = int(y_true.sum())
    record["n_negative"] = int(len(y_true) - y_true.sum())
    record["prevalence"] = float(y_true.mean()) if len(y_true) else None
    record["at_reference_threshold"] = {**at_reference, "undefined": reference_undefined}
    return record


def select_threshold(y_true: np.ndarray, scores: np.ndarray, policy: str, fixed_threshold: float = 0.5
                     ) -> dict[str, Any]:
    """Choose the operating threshold from (inner out-of-fold) predictions only.

    ``inner_oof_max_f2`` / ``inner_oof_max_mcc`` scan every distinct score as a
    candidate cut-off (prediction = ``score >= threshold``) and maximise F2 or
    MCC; ties are resolved towards the highest threshold (fewest alerts).
    """
    if policy == "fixed":
        return {"threshold": float(fixed_threshold), "policy": policy, "objective_value": None,
                "source": "configuration (evaluation.fixed_threshold)"}
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=np.float64)
    n_pos = int(y_true.sum())
    if n_pos == 0 or n_pos == len(y_true) or not np.all(np.isfinite(scores)):
        return {"threshold": float(fixed_threshold), "policy": policy, "objective_value": None,
                "source": "fallback to evaluation.fixed_threshold (inner out-of-fold predictions unusable: "
                          "single class or non-finite scores)"}
    order = np.argsort(-scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_true = y_true[order]
    last_of_group = np.r_[sorted_scores[1:] != sorted_scores[:-1], True]
    tp = np.cumsum(sorted_true)[last_of_group].astype(np.float64)
    predicted = (np.nonzero(last_of_group)[0] + 1).astype(np.float64)
    thresholds = sorted_scores[last_of_group]
    fp = predicted - tp
    fn = n_pos - tp
    tn = (len(y_true) - n_pos) - fp
    if policy == "inner_oof_max_f2":
        objective = 5.0 * tp / (5.0 * tp + 4.0 * fn + fp)
    elif policy == "inner_oof_max_mcc":
        denominator = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        objective = np.where(denominator > 0, (tp * tn - fp * fn) / np.where(denominator > 0, denominator, 1.0), -np.inf)
    else:
        raise ValueError(f"Unknown threshold policy '{policy}'")
    best = int(np.argmax(objective))  # thresholds are descending -> first maximum = highest threshold
    return {"threshold": float(thresholds[best]), "policy": policy, "objective_value": float(objective[best]),
            "source": "pooled inner out-of-fold predictions", "n_oof_rows": int(len(y_true)),
            "n_oof_positive": n_pos}


def percentile_bootstrap_ci(values: np.ndarray, n_resamples: int, seed: int, level: float = 0.95
                            ) -> tuple[float | None, float | None]:
    """Percentile-bootstrap confidence interval of the mean of ``values``."""
    values = np.asarray([v for v in values if v is not None], dtype=np.float64)
    values = values[np.isfinite(values)]
    if len(values) < 2:
        return None, None
    rng = np.random.default_rng(seed)
    index = rng.integers(0, len(values), size=(int(n_resamples), len(values)))
    means = values[index].mean(axis=1)
    alpha = (1.0 - level) / 2.0
    low, high = np.quantile(means, [alpha, 1.0 - alpha])
    return float(low), float(high)


def summarise_metric(values: list[float | None], n_resamples: int, seed: int, level: float = 0.95) -> dict[str, Any]:
    """Mean, sample SD and bootstrap CI over the outer evaluations where the metric is defined."""
    defined = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=np.float64)
    out: dict[str, Any] = {"n_folds": len(values), "n_defined": int(len(defined))}
    if len(defined) == 0:
        out.update({"mean": None, "sd": None, "ci_low": None, "ci_high": None, "min": None, "max": None})
        return out
    low, high = percentile_bootstrap_ci(defined, n_resamples, seed, level)
    out.update({
        "mean": float(defined.mean()),
        "sd": float(defined.std(ddof=1)) if len(defined) > 1 else None,
        "ci_low": low, "ci_high": high,
        "min": float(defined.min()), "max": float(defined.max()),
    })
    return out
