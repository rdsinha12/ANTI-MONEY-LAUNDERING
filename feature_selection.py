"""Feature sets, selection diagnostics and graph-family ablation sets (proposal section 7.6).

Three diagnostics are computed on the *inner training folds* of each outer
iteration and recorded per outer fold - never on an outer test fold:

* correlation analysis (pairs of features that move together);
* variance-inflation factors on the centrality (graph) columns;
* a tree-ensemble (Random Forest) first pass, fitted and scored on the inner
  training fold, whose impurity importances isolate near-zero contributors.

The proposal's objective is "principled retention", not aggressive reduction,
and it gives no numeric cut-offs; the thresholds are configurable defaults and
by default the diagnostics are recorded without dropping features
(``feature_selection.apply_exclusions: false``).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score

from aml_pipeline.config import FEATURE_SET_CONVENTIONAL, FEATURE_SET_GRAPH, GRAPH_FAMILIES
from aml_pipeline.graph_features import family_feature_names, graph_feature_names


def feature_set_names(feature_set: str, conventional: list[str], graph: list[str], indicators: list[str]) -> list[str]:
    """Ordered column names of a feature set.

    ``conventional``          : transaction features only - no graph-derived column;
    ``graph``                 : conventional + 12 graph columns + history indicator(s);
    ``graph_minus_<family>``  : ``graph`` without BOTH endpoint variants of one family.
    """
    if feature_set == FEATURE_SET_CONVENTIONAL:
        return list(conventional)
    full = list(conventional) + list(graph) + list(indicators)
    if feature_set == FEATURE_SET_GRAPH:
        return full
    prefix = "graph_minus_"
    if feature_set.startswith(prefix) and feature_set[len(prefix):] in GRAPH_FAMILIES:
        removed = set(family_feature_names(feature_set[len(prefix):]))
        return [name for name in full if name not in removed]
    raise ValueError(f"Unknown feature set '{feature_set}'")


def assert_no_graph_leak(feature_set: str, names: list[str]) -> None:
    """The conventional branch must not contain any graph-derived column."""
    if feature_set == FEATURE_SET_CONVENTIONAL:
        graph_like = [n for n in names if n in set(graph_feature_names()) or "graph_history" in n]
        if graph_like:
            raise AssertionError(f"Graph-derived columns leaked into the conventional feature set: {graph_like}")


def correlation_diagnostics(matrix: np.ndarray, names: list[str], threshold: float) -> dict[str, Any]:
    """Pearson correlation matrix and the feature pairs whose |r| exceeds ``threshold``."""
    data = np.asarray(matrix, dtype=np.float64)
    constant = data.std(axis=0) == 0
    with np.errstate(all="ignore"):
        corr = np.corrcoef(data, rowvar=False)
    corr = np.atleast_2d(corr)
    pairs = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            value = corr[i, j]
            if np.isfinite(value) and abs(value) >= threshold:
                pairs.append({"feature_a": names[i], "feature_b": names[j], "pearson_r": float(value)})
    pairs.sort(key=lambda item: -abs(item["pearson_r"]))
    return {
        "threshold": float(threshold),
        "features": list(names),
        "matrix": [[None if not np.isfinite(v) else float(v) for v in row] for row in corr],
        "high_correlation_pairs": pairs,
        "constant_in_training": [names[i] for i in np.nonzero(constant)[0]],
    }


def vif_diagnostics(matrix: np.ndarray, names: list[str], columns: list[str], threshold: float) -> dict[str, Any]:
    """Variance-inflation factors of ``columns`` (diagonal of the inverse correlation matrix)."""
    position = {name: i for i, name in enumerate(names)}
    selected = [name for name in columns if name in position]
    data = np.asarray(matrix[:, [position[name] for name in selected]], dtype=np.float64)
    varying = data.std(axis=0) > 0
    usable = [name for name, keep in zip(selected, varying) if keep]
    values: dict[str, float | None] = {name: None for name in selected}
    if len(usable) >= 2:
        corr = np.corrcoef(data[:, varying], rowvar=False)
        try:
            inverse = np.linalg.inv(corr)
            diagonal = np.diag(inverse)
        except np.linalg.LinAlgError:
            diagonal = np.diag(np.linalg.pinv(corr))
        for name, value in zip(usable, diagonal):
            values[name] = float(value) if np.isfinite(value) and value > 0 else float("inf")
    elif len(usable) == 1:
        values[usable[0]] = 1.0
    flagged = [name for name, value in values.items() if value is not None and value >= threshold]
    return {"threshold": float(threshold), "vif": values, "flagged": flagged,
            "not_computable_constant": [name for name, keep in zip(selected, varying) if not keep]}


def tree_importance(matrix: np.ndarray, y: np.ndarray, names: list[str], params: dict[str, Any], seed: int,
                    n_jobs: int = 1) -> dict[str, Any]:
    """Random-Forest first pass, fitted and scored on one inner training fold."""
    forest = RandomForestClassifier(
        n_estimators=int(params.get("n_estimators", 100)), max_depth=params.get("max_depth"),
        min_samples_leaf=int(params.get("min_samples_leaf", 1)), max_samples=params.get("max_samples"),
        bootstrap=True, n_jobs=n_jobs, random_state=seed)
    forest.fit(matrix, y)
    scores = forest.predict_proba(matrix)[:, 1]
    return {
        "importance": {name: float(value) for name, value in zip(names, forest.feature_importances_)},
        "first_stage_pr_auc_on_inner_training_fold": float(average_precision_score(y, scores)),
        "parameters": dict(params),
        "seed": int(seed),
    }


def fold_diagnostics(inner_training: list[tuple[np.ndarray, np.ndarray]], names: list[str],
                     selection_cfg: dict[str, Any], seed: int, n_jobs: int = 1) -> dict[str, Any]:
    """Run the three diagnostics on every inner training fold of one outer iteration."""
    graph_columns = [n for n in names if n in set(graph_feature_names())]
    vif_columns = graph_columns if selection_cfg.get("vif_columns", "graph") == "graph" else list(names)
    per_fold = []
    for index, (matrix, y) in enumerate(inner_training, start=1):
        record: dict[str, Any] = {"inner_fold": index, "n_rows": int(len(y)), "n_positive": int(np.sum(y))}
        record["correlation"] = correlation_diagnostics(matrix, names, float(selection_cfg["correlation_threshold"]))
        record["vif"] = (vif_diagnostics(matrix, names, vif_columns, float(selection_cfg["vif_threshold"]))
                         if vif_columns else {"vif": {}, "flagged": [], "threshold": selection_cfg["vif_threshold"]})
        record["importance"] = tree_importance(matrix, y, names, selection_cfg["importance"], seed + index, n_jobs)
        per_fold.append(record)

    threshold = float(selection_cfg["importance_threshold"])
    mean_importance = {name: float(np.mean([f["importance"]["importance"][name] for f in per_fold])) for name in names}
    low_everywhere = [name for name in names
                      if all(f["importance"]["importance"][name] < threshold for f in per_fold)]
    return {
        "data_scope": "inner training folds of this outer iteration (no outer-test row is read)",
        "features": list(names),
        "per_inner_fold": per_fold,
        "mean_importance": mean_importance,
        "importance_threshold": threshold,
        "exclusion_candidates": low_everywhere,
        "high_correlation_pairs_any_fold": _union_pairs(per_fold),
        "vif_flagged_any_fold": sorted({name for f in per_fold for name in f["vif"]["flagged"]}),
        "apply_exclusions": bool(selection_cfg.get("apply_exclusions", False)),
        "excluded_features": low_everywhere if selection_cfg.get("apply_exclusions", False) else [],
    }


def _union_pairs(per_fold: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: dict[tuple[str, str], list[float]] = {}
    for record in per_fold:
        for pair in record["correlation"]["high_correlation_pairs"]:
            seen.setdefault((pair["feature_a"], pair["feature_b"]), []).append(pair["pearson_r"])
    return [{"feature_a": a, "feature_b": b, "mean_pearson_r": float(np.mean(values)), "n_inner_folds": len(values)}
            for (a, b), values in sorted(seen.items(), key=lambda item: -abs(np.mean(item[1])))]
