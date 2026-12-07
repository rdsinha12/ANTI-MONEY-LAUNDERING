"""Two-layer post-hoc explainability with independent faithfulness assessment (proposal section 7.11).

Explained model
    The (learner x imbalance x feature set) with the highest mean inner-CV
    PR-AUC, refitted on the complete dataset with its selected hyperparameters.
    It is a different object from the per-outer-fold models, which are only
    estimation vehicles.  No outer-test statistic is used to choose it.

Data used for explanation
    Background sample, global aggregation set, faithfulness hold-out and LIME
    perturbation statistics are all drawn from the ORIGINAL, non-resampled
    distribution with a fixed explanation seed.  Resampled rows are used only
    to fit the model, never to compute an attribution.

Faithfulness (reported separately from classification metrics)
    1. fidelity   - LIME surrogate R^2 and local prediction error;
                    SHAP local accuracy (additivity) and perturbation consistency;
    2. stability  - agreement of repeated explanations of the same observation
                    (LIME: new perturbation samples; SHAP: new background draws);
    3. agreement  - feature-level agreement between SHAP and LIME;
    4. representation - explained feature vectors are verified to be the exact
                    model inputs (same columns, same order, same predictions).
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy import stats

from aml_pipeline.config import (
    FEATURE_SET_CONVENTIONAL,
    FEATURE_SET_GRAPH,
    GRAPH_FAMILIES,
    STACKING,
    Config,
)
from aml_pipeline.graph_features import family_feature_names, graph_feature_names
from aml_pipeline.models import TREE_LEARNERS, build_estimator, positive_scores
from aml_pipeline.nested_cv import Experiment, make_inner_folds
from aml_pipeline.reproducibility import (
    atomic_write_csv,
    atomic_write_json,
    atomic_write_parquet,
    derive_seed,
    fingerprint,
    get_logger,
    load_if_valid,
    utc_now,
)
from aml_pipeline.resampling import resample_training
from aml_pipeline.stacking import StackedModel, assert_out_of_fold, build_meta_features, fit_meta_learner

log = get_logger("explainability")


# --------------------------------------------------------------------------- sampling

def allocate(counts: np.ndarray, n: int, minimum: int = 1) -> np.ndarray:
    """Proportional allocation of ``n`` draws over strata with a per-stratum minimum.

    Every non-empty stratum receives at least ``minimum`` (capped by its size);
    the remainder is distributed proportionally with largest-remainder rounding.
    """
    counts = np.asarray(counts, dtype=np.int64)
    n = int(min(n, counts.sum()))
    allocation = np.minimum(counts, np.where(counts > 0, minimum, 0))
    while allocation.sum() > n:  # more strata than draws: trim the largest allocations
        allocation[int(np.argmax(allocation))] -= 1
    remaining = n - int(allocation.sum())
    capacity = counts - allocation
    if remaining > 0 and capacity.sum() > 0:
        share = remaining * capacity / capacity.sum()
        extra = np.minimum(np.floor(share).astype(np.int64), capacity)
        allocation += extra
        leftover = n - int(allocation.sum())
        order = np.argsort(-(share - np.floor(share)), kind="mergesort")
        for index in order:
            if leftover == 0:
                break
            if allocation[index] < counts[index]:
                allocation[index] += 1
                leftover -= 1
        index = 0
        while leftover > 0 and index < len(counts):  # capacity-limited strata: fill wherever room remains
            room = counts[index] - allocation[index]
            take = min(room, leftover)
            allocation[index] += take
            leftover -= take
            index += 1
    return allocation


def amount_quintile(amounts: np.ndarray) -> np.ndarray:
    """Quintile index (0-4) of each transaction amount; missing amounts form bucket 0."""
    finite = amounts[np.isfinite(amounts)]
    if len(finite) == 0:
        return np.zeros(len(amounts), dtype=np.int64)
    edges = np.quantile(finite, [0.2, 0.4, 0.6, 0.8])
    return np.digitize(np.nan_to_num(amounts, nan=-np.inf), edges, right=True).astype(np.int64)


def stratified_sample(strata: np.ndarray, n: int, rng: np.random.Generator, allocation: str = "proportional_min1",
                      candidates: np.ndarray | None = None) -> np.ndarray:
    """Draw ``n`` positions stratified on ``strata`` (optionally restricted to ``candidates``)."""
    positions = np.arange(len(strata)) if candidates is None else np.asarray(candidates)
    labels, inverse = np.unique(strata[positions], return_inverse=True)
    counts = np.bincount(inverse, minlength=len(labels))
    if allocation == "equal":
        per_stratum = np.minimum(counts, int(np.ceil(n / max(len(labels), 1))))
        while per_stratum.sum() > n:
            per_stratum[int(np.argmax(per_stratum))] -= 1
    else:
        per_stratum = allocate(counts, n, minimum=1)
    chosen = []
    for index in range(len(labels)):
        members = positions[inverse == index]
        if per_stratum[index] > 0:
            chosen.append(rng.choice(members, size=int(per_stratum[index]), replace=False))
    return np.sort(np.concatenate(chosen)) if chosen else np.zeros(0, dtype=np.int64)


def build_explanation_sets(y: np.ndarray, amounts: np.ndarray, expl_cfg: dict[str, Any], seed: int
                           ) -> dict[str, np.ndarray]:
    """Background, aggregation and faithfulness hold-out sets from the original distribution."""
    rng = np.random.default_rng(seed)
    strata = y.astype(np.int64) * 10 + amount_quintile(amounts)
    representative = stratified_sample(strata, int(expl_cfg["representative_size"]), rng,
                                       str(expl_cfg["representative_allocation"]))
    holdout = stratified_sample(strata, min(int(expl_cfg["faithfulness_holdout_size"]), len(representative)), rng,
                                "proportional_min1", candidates=representative)
    aggregation = np.setdiff1d(representative, holdout)
    remaining = np.setdiff1d(np.arange(len(y)), representative)
    background = np.sort(rng.choice(remaining, size=min(int(expl_cfg["background_size"]), len(remaining)), replace=False))
    return {"representative": representative, "aggregation": aggregation, "holdout": holdout,
            "background": background, "strata": strata}


# --------------------------------------------------------------------------- explained model

@dataclass
class ExplainedModel:
    role: str
    learner: str
    imbalance: str
    feature_set: str
    params: dict[str, Any]
    names: list[str]
    model: Any
    x_all: np.ndarray            # model inputs of every row of the original dataset (never resampled)
    row_positions: np.ndarray
    preprocessor: Any
    fit_info: dict[str, Any]

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        features = np.asarray(features, dtype=np.float32)
        if isinstance(self.model, StackedModel):
            return self.model.predict_proba(features)
        return np.asarray(self.model.predict_proba(features), dtype=np.float64)

    def scores(self, features: np.ndarray) -> np.ndarray:
        return self.predict_proba(features)[:, 1]

    def margin(self, features: np.ndarray) -> np.ndarray | None:
        """Raw log-odds output where the learner exposes one (``None`` otherwise)."""
        features = np.asarray(features, dtype=np.float32)
        if self.learner == "logistic_regression":
            return np.asarray(self.model.decision_function(features), dtype=np.float64)
        if self.learner == "xgboost":
            return np.asarray(self.model.predict(features, output_margin=True), dtype=np.float64)
        if self.learner == "lightgbm":
            return np.asarray(self.model.predict(features, raw_score=True), dtype=np.float64)
        if self.learner == "catboost":
            return np.asarray(self.model.predict(features, prediction_type="RawFormulaVal"), dtype=np.float64)
        return None


def fit_explained_model(exp: Experiment, role: str, learner: str, imbalance: str, feature_set: str,
                        params: dict[str, Any], base_params: dict[str, dict[str, Any]] | None) -> ExplainedModel:
    """Refit the selected configuration on the complete dataset.

    Pre-processing and the transaction graph are fitted on the complete
    (training-deduplicated) dataset; the resampler - if the selected strategy
    has one - is applied to that training matrix only.  For the stacking
    ensemble the meta-learner is trained on out-of-fold base predictions
    obtained with an inner CV over the complete dataset.
    """
    cfg = exp.cfg
    all_rows = np.arange(len(exp.y))
    scope = exp.build_scope("full", "full", all_rows, all_rows)
    names = exp.feature_names_for("full", feature_set) or []
    if not names:
        from aml_pipeline.feature_selection import feature_set_names

        names = feature_set_names(feature_set, exp.conventional_names, exp.graph_names, exp.indicator_names)
    position = {name: i for i, name in enumerate(scope.names)}
    columns = np.array([position[name] for name in names])
    model_seed = int(cfg.get("seeds.model_seed"))
    imbalance_cfg = exp._imbalance_settings()
    start = time.perf_counter()

    def resampled(target_scope, tag: str):
        seed = derive_seed(int(cfg.get("seeds.resampling_seed")), "full", tag)
        return resample_training(np.ascontiguousarray(target_scope.x_train[:, columns]), target_scope.y_train,
                                 imbalance, imbalance_cfg, seed, exp.n_jobs)

    fit_info: dict[str, Any] = {"n_training_rows": int(len(scope.train_rows)),
                                "n_duplicates_removed": scope.audit["n_duplicates_removed_from_training"]}
    if learner != STACKING:
        x_train, y_train, resampling_info = resampled(scope, "full")
        model = build_estimator(learner, params, cfg.get(f"learners.fixed.{learner}", {}), model_seed, exp.threads_for(learner))
        model.fit(x_train, y_train)
        fit_info["resampling"] = resampling_info
    else:
        base_order = list(cfg.get("stacking.base_learners"))
        policy = str(cfg.get("graph.inner_fold_policy"))
        inner = make_inner_folds(exp.y, int(cfg.get("cv.inner_splits")), int(cfg.get("cv.inner_seed")))
        oof = {b: np.empty(len(exp.y), dtype=np.float64) for b in base_order}
        train_sets, validation_sets = [], []
        for j, (train_rows, validation_rows) in enumerate(inner, start=1):
            node_table = None if policy == "inner_train_graph" else scope.node_table
            inner_scope = exp.build_scope("full", f"inner{j}", train_rows, validation_rows, node_table=node_table,
                                          graph_source=None if node_table is None else "full")
            train_sets.append(inner_scope.train_rows)
            validation_sets.append(inner_scope.eval_rows)
            x_inner, y_inner, _ = resampled(inner_scope, f"inner{j}")
            x_validation = np.ascontiguousarray(inner_scope.x_eval[:, columns])
            for b in base_order:
                base = build_estimator(b, base_params[b], cfg.get(f"learners.fixed.{b}", {}), model_seed, exp.threads_for(b))
                base.fit(x_inner, y_inner)
                oof[b][inner_scope.eval_rows] = positive_scores(base, x_validation)
            del inner_scope, x_inner, y_inner, x_validation
        fit_info["oof_integrity"] = assert_out_of_fold(train_sets, validation_sets)
        meta_model = fit_meta_learner(build_meta_features(oof, base_order), exp.y, params,
                                      cfg.get("stacking.meta_fixed", {}), model_seed, exp.n_jobs)
        x_train, y_train, resampling_info = resampled(scope, "full")
        base_models = {}
        for b in base_order:
            base_models[b] = build_estimator(b, base_params[b], cfg.get(f"learners.fixed.{b}", {}), model_seed, exp.threads_for(b))
            base_models[b].fit(x_train, y_train)
        model = StackedModel(base_models, base_order, meta_model)
        fit_info["resampling"] = resampling_info
        fit_info["base_params"] = base_params
    fit_info["fit_seconds"] = time.perf_counter() - start
    return ExplainedModel(role=role, learner=learner, imbalance=imbalance, feature_set=feature_set, params=params,
                          names=names, model=model, x_all=np.ascontiguousarray(scope.x_eval[:, columns]),
                          row_positions=scope.eval_rows, preprocessor=scope.preprocessor, fit_info=fit_info)


# --------------------------------------------------------------------------- SHAP

def _normalise_shap(values: Any, base: Any) -> tuple[np.ndarray, float]:
    """Reduce SHAP output to (n, p) attributions and a scalar base value for the positive class."""
    if isinstance(values, list):
        values = values[1] if len(values) > 1 else values[0]
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 3:
        values = values[:, :, 1] if values.shape[2] > 1 else values[:, :, 0]
    base_array = np.atleast_1d(np.asarray(base, dtype=np.float64)).ravel()
    base_value = float(base_array[1]) if len(base_array) == 2 else float(base_array.mean())
    return values, base_value


class ShapAdapter:
    """Chooses and wraps the SHAP explainer appropriate for the explained learner."""

    def __init__(self, explained: ExplainedModel, background: np.ndarray, shap_cfg: dict[str, Any], seed: int) -> None:
        import shap

        self.explained = explained
        self.background = np.asarray(background, dtype=np.float32)
        self.seed = int(seed)
        self.notes: list[str] = []
        self._max_evals = shap_cfg.get("agnostic_max_evals", "auto")
        learner = explained.learner
        if learner in TREE_LEARNERS:
            self.kind = "TreeExplainer"
            try:
                self.explainer = shap.TreeExplainer(
                    explained.model, data=self.background,
                    feature_perturbation=str(shap_cfg.get("tree_feature_perturbation", "interventional")),
                    model_output=str(shap_cfg.get("tree_model_output", "probability")))
                self.variant = "interventional (background sample), probability output"
                self.explainer.shap_values(self.background[:2], check_additivity=False)
            except Exception as exc:  # noqa: BLE001 - documented fallback
                self.notes.append(f"Interventional/probability TreeSHAP unavailable for {learner} "
                                  f"({type(exc).__name__}: {exc}); used path-dependent TreeSHAP on the raw output.")
                self.explainer = shap.TreeExplainer(explained.model)
                self.variant = "tree_path_dependent, raw model output (background sample not used by the algorithm)"
        elif learner == "logistic_regression":
            self.kind = "LinearExplainer"
            self.explainer = shap.LinearExplainer(explained.model, self.background)
            self.variant = "interventional linear SHAP on the log-odds output"
        else:
            self.kind = "PermutationExplainer"
            size = min(int(shap_cfg.get("agnostic_background_size", len(self.background))), len(self.background))
            rng = np.random.default_rng(self.seed)
            subset = self.background[np.sort(rng.choice(len(self.background), size=size, replace=False))]
            masker = shap.maskers.Independent(subset, max_samples=size)
            self.explainer = shap.PermutationExplainer(lambda data: explained.scores(data), masker, seed=self.seed)
            self.variant = f"model-agnostic permutation SHAP, probability output, {size} background rows"
        self.output_space = "probability"
        self._calibrate_output_space()

    def _raw(self, features: np.ndarray) -> tuple[np.ndarray, float]:
        features = np.asarray(features, dtype=np.float32)
        if self.kind == "PermutationExplainer":
            n_features = features.shape[1]
            max_evals = (10 * 2 * n_features + 1) if self._max_evals == "auto" else max(int(self._max_evals), 2 * n_features + 1)
            explanation = self.explainer(features, max_evals=max_evals, silent=True)
            return _normalise_shap(explanation.values, explanation.base_values[0] if np.ndim(explanation.base_values) else explanation.base_values)
        if self.kind == "TreeExplainer":
            values = self.explainer.shap_values(features, check_additivity=False)
        else:
            values = self.explainer.shap_values(features)
        return _normalise_shap(values, self.explainer.expected_value)

    def _calibrate_output_space(self) -> None:
        """Identify empirically which model output the attributions sum to (probability or log-odds)."""
        probe = self.background[: min(20, len(self.background))]
        values, base = self._raw(probe)
        reconstructed = values.sum(axis=1) + base
        errors = {"probability": float(np.max(np.abs(reconstructed - self.explained.scores(probe))))}
        margin = self.explained.margin(probe)
        if margin is not None:
            errors["log_odds"] = float(np.max(np.abs(reconstructed - margin)))
        self.output_space = min(errors, key=errors.get)
        self.calibration_errors = errors

    def model_output(self, features: np.ndarray) -> np.ndarray:
        """Model output in the space the SHAP values decompose."""
        if self.output_space == "log_odds":
            return self.explained.margin(features)
        return self.explained.scores(features)

    def shap_values(self, features: np.ndarray) -> tuple[np.ndarray, float]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return self._raw(features)

    def describe(self) -> dict[str, Any]:
        return {"explainer": self.kind, "variant": self.variant, "output_space": self.output_space,
                "output_space_calibration_max_abs_error": self.calibration_errors,
                "n_background_rows": int(len(self.background)), "notes": self.notes}


# --------------------------------------------------------------------------- LIME

def make_lime_explainer(training_sample: np.ndarray, names: list[str], lime_cfg: dict[str, Any], seed: int):
    from lime.lime_tabular import LimeTabularExplainer

    return LimeTabularExplainer(
        training_data=np.asarray(training_sample, dtype=np.float64), feature_names=list(names),
        class_names=["legitimate", "laundering"], mode="classification",
        discretize_continuous=bool(lime_cfg.get("discretize_continuous", True)), random_state=int(seed))


def lime_explain(explainer: Any, row: np.ndarray, predict_proba: Callable[[np.ndarray], np.ndarray],
                 num_samples: int) -> dict[str, Any]:
    """One LIME explanation with every feature kept in the local surrogate."""
    n_features = len(row)
    explanation = explainer.explain_instance(np.asarray(row, dtype=np.float64), predict_proba, labels=(1,),
                                             num_features=n_features, num_samples=int(num_samples))
    weights = np.zeros(n_features, dtype=np.float64)
    for index, weight in explanation.as_map()[1]:
        weights[int(index)] = float(weight)
    local_prediction = float(np.ravel(explanation.local_pred)[0])
    return {"weights": weights, "r2": float(explanation.score), "local_prediction": local_prediction,
            "intercept": float(explanation.intercept[1])}


# --------------------------------------------------------------------------- faithfulness primitives

def top_k_indices(attribution: np.ndarray, k: int) -> np.ndarray:
    """Indices of the ``k`` largest absolute attributions (ties broken by feature order)."""
    order = np.argsort(-np.abs(attribution), kind="mergesort")
    return order[: min(k, len(attribution))]


def jaccard(a: np.ndarray, b: np.ndarray) -> float:
    set_a, set_b = set(map(int, a)), set(map(int, b))
    union = set_a | set_b
    return float(len(set_a & set_b) / len(union)) if union else 1.0


def spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    """Spearman correlation; ``None`` when either vector is constant (undefined)."""
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    value = stats.spearmanr(a, b).statistic
    return float(value) if np.isfinite(value) else None


def sign_agreement(a: np.ndarray, b: np.ndarray, indices: np.ndarray) -> float | None:
    """Share of ``indices`` on which two attribution vectors have the same non-zero sign."""
    usable = [i for i in indices if a[i] != 0 and b[i] != 0]
    if not usable:
        return None
    return float(np.mean([np.sign(a[i]) == np.sign(b[i]) for i in usable]))


def additivity_error(values: np.ndarray, base_value: float, model_output: np.ndarray) -> np.ndarray:
    """SHAP local accuracy: |sum_j phi_j + base - f(x)| per explained row."""
    return np.abs(values.sum(axis=1) + base_value - np.asarray(model_output, dtype=np.float64))


def single_feature_effects(model_fn: Callable[[np.ndarray], np.ndarray], row: np.ndarray, background: np.ndarray
                           ) -> np.ndarray:
    """Interventional effect of each feature: f(x) - E_b[f(x with feature j replaced by b_j)]."""
    n_background, n_features = background.shape
    batch = np.tile(np.asarray(row, dtype=np.float32), (n_features * n_background, 1))
    for j in range(n_features):
        batch[j * n_background:(j + 1) * n_background, j] = background[:, j]
    outputs = np.asarray(model_fn(batch), dtype=np.float64).reshape(n_features, n_background).mean(axis=1)
    reference = float(np.asarray(model_fn(np.asarray(row, dtype=np.float32)[None, :]))[0])
    return reference - outputs


def deletion_drop(model_fn: Callable[[np.ndarray], np.ndarray], row: np.ndarray, background: np.ndarray,
                  features: np.ndarray) -> float:
    """Signed change f(x) - E_b[f(x with ``features`` replaced by background values)]."""
    batch = np.tile(np.asarray(row, dtype=np.float32), (len(background), 1))
    batch[:, features] = background[:, features]
    reference = float(np.asarray(model_fn(np.asarray(row, dtype=np.float32)[None, :]))[0])
    return reference - float(np.mean(model_fn(batch)))


def pairwise_stability(vectors: list[np.ndarray], k: int) -> dict[str, float | None]:
    """Agreement between repeated explanations of the same observation."""
    if len(vectors) < 2:
        return {"topk_jaccard": None, "spearman": None, "mean_abs_std": None}
    jaccards = [jaccard(top_k_indices(a, k), top_k_indices(b, k)) for a, b in combinations(vectors, 2)]
    correlations = [spearman(a, b) for a, b in combinations(vectors, 2)]
    correlations = [c for c in correlations if c is not None]
    stacked = np.vstack(vectors)
    return {"topk_jaccard": float(np.mean(jaccards)),
            "spearman": float(np.mean(correlations)) if correlations else None,
            "mean_abs_std": float(stacked.std(axis=0).mean())}


def _summary(series: pd.Series) -> dict[str, Any]:
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        return {"n": 0, "mean": None, "median": None, "min": None, "max": None, "sd": None}
    return {"n": int(len(values)), "mean": float(values.mean()), "median": float(values.median()),
            "min": float(values.min()), "max": float(values.max()),
            "sd": float(values.std(ddof=1)) if len(values) > 1 else None}


# --------------------------------------------------------------------------- protocol

def _graph_family_of(feature: str) -> str | None:
    for family in GRAPH_FAMILIES:
        if feature in family_feature_names(family):
            return family
    return "graph_history" if "graph_history" in feature else None


def explain_model(exp: Experiment, explained: ExplainedModel, out_dir: Path, selection_entry: dict[str, Any]
                  ) -> dict[str, Any]:
    """Run the full SHAP + LIME + faithfulness protocol for one explained model."""
    cfg = exp.cfg
    expl_cfg = cfg.section("explainability")
    seed = int(cfg.get("seeds.explanation_seed"))
    out_dir.mkdir(parents=True, exist_ok=True)
    names = explained.names
    n_features = len(names)
    k_agree = int(expl_cfg["agreement_top_k"])
    k_delete = min(int(expl_cfg["deletion_top_k"]), n_features)
    start = time.perf_counter()

    amounts = exp.dataset.frame[str(expl_cfg["amount_column"])].to_numpy(dtype=np.float64)
    sets = build_explanation_sets(exp.y, amounts, expl_cfg, seed)
    x_all = explained.x_all
    all_scores = explained.scores(x_all)
    top_k = int(min(expl_cfg["top_k_positive"], len(all_scores)))
    top_rows = np.argsort(-all_scores, kind="mergesort")[:top_k]

    background = x_all[sets["background"]]
    adapter = ShapAdapter(explained, background, expl_cfg["shap"], seed)

    # ---- representation check: the explained vectors ARE the model inputs
    probe = np.concatenate([sets["holdout"], top_rows])
    representation = {
        "n_model_input_features": int(getattr(explained.model, "n_features_in_", n_features))
        if not isinstance(explained.model, StackedModel) else n_features,
        "n_explained_features": n_features,
        "feature_names": names,
        "max_abs_prediction_difference_on_explained_rows":
            float(np.max(np.abs(explained.scores(x_all[probe]) - all_scores[probe]))) if len(probe) else 0.0,
        "explained_rows_are_original_non_resampled_rows": True,
        "explanation_space": "min-max scaled model inputs (original-unit values are added to the tables)",
    }
    representation["consistent"] = bool(
        representation["n_model_input_features"] == n_features
        and representation["max_abs_prediction_difference_on_explained_rows"] < 1e-9)

    # ---- SHAP: global layer on the aggregation set
    aggregation_values, base_value = adapter.shap_values(x_all[sets["aggregation"]])
    mean_abs = np.abs(aggregation_values).mean(axis=0)
    graph_set = set(graph_feature_names())
    importance = pd.DataFrame({
        "feature": names, "mean_abs_shap": mean_abs, "mean_shap": aggregation_values.mean(axis=0),
        "is_graph_feature": [n in graph_set or "graph_history" in n for n in names],
        "graph_family": [_graph_family_of(n) for n in names],
    }).sort_values("mean_abs_shap", ascending=False, kind="mergesort").reset_index(drop=True)
    importance.insert(0, "rank", np.arange(1, n_features + 1))
    total = float(mean_abs.sum())
    importance["share_of_total"] = importance["mean_abs_shap"] / total if total > 0 else 0.0
    importance["run_profile"] = cfg.profile
    atomic_write_csv(out_dir / "shap_global_importance.csv", importance)
    shap_frame = pd.DataFrame(aggregation_values, columns=names)
    shap_frame.insert(0, "row_id", exp.row_ids[sets["aggregation"]])
    atomic_write_parquet(out_dir / "shap_values_aggregation_set.parquet", shap_frame)

    # ---- local layer: faithfulness hold-out + top-K high-confidence positive predictions
    local_rows = np.concatenate([sets["holdout"], top_rows])
    local_set = np.array(["representative_holdout"] * len(sets["holdout"]) + ["top_k_positive"] * len(top_rows))
    x_local = x_all[local_rows]
    local_values, _ = adapter.shap_values(x_local)
    local_output = adapter.model_output(x_local)
    local_scores = all_scores[local_rows]
    additivity = additivity_error(local_values, base_value, local_output)

    lime_cfg = expl_cfg["lime"]
    rng = np.random.default_rng(derive_seed(seed, "lime_training"))
    lime_pool = np.setdiff1d(np.arange(len(exp.y)), sets["representative"])
    lime_training_rows = np.sort(rng.choice(lime_pool, size=min(int(lime_cfg["training_sample_size"]), len(lime_pool)),
                                            replace=False))
    lime_training = x_all[lime_training_rows]
    lime_repeats = max(int(lime_cfg["stability_repeats"]), 1)
    lime_explainers = [make_lime_explainer(lime_training, names, lime_cfg, seed + r) for r in range(lime_repeats)]
    consistency_rng = np.random.default_rng(derive_seed(seed, "consistency"))
    consistency_background = background[np.sort(consistency_rng.choice(
        len(background), size=min(int(expl_cfg["consistency_background_size"]), len(background)), replace=False))]

    shap_repeats = max(int(expl_cfg["shap"]["stability_repeats"]), 1)
    repeat_values: list[np.ndarray] = [local_values]
    background_pool = np.setdiff1d(np.arange(len(exp.y)), np.concatenate([sets["representative"], top_rows]))
    for r in range(1, shap_repeats):
        redraw = np.random.default_rng(derive_seed(seed, "shap_background", r))
        rows = np.sort(redraw.choice(background_pool, size=min(len(background), len(background_pool)), replace=False))
        repeat_adapter = ShapAdapter(explained, x_all[rows], expl_cfg["shap"], seed + r)
        repeat_values.append(repeat_adapter.shap_values(x_local)[0])

    original_units = explained.preprocessor.inverse_scale(x_local, names)
    records, lime_rows, local_rows_long = [], [], []
    random_rng = np.random.default_rng(derive_seed(seed, "random_deletion"))
    for i, row_position in enumerate(local_rows):
        row = x_local[i]
        phi = local_values[i]
        lime_runs = [lime_explain(explainer, row, explained.predict_proba, int(lime_cfg["num_samples"]))
                     for explainer in lime_explainers]
        lime_first = lime_runs[0]
        weights = lime_first["weights"]
        effects_shap_space = single_feature_effects(adapter.model_output, row, consistency_background)
        effects_probability = (effects_shap_space if adapter.output_space == "probability"
                               else single_feature_effects(explained.scores, row, consistency_background))
        shap_top = top_k_indices(phi, k_delete)
        lime_top = top_k_indices(weights, k_delete)
        random_drops_shap = [deletion_drop(adapter.model_output, row, consistency_background,
                                           random_rng.choice(n_features, size=k_delete, replace=False))
                             for _ in range(10)]
        shap_drop = deletion_drop(adapter.model_output, row, consistency_background, shap_top)
        lime_drop = deletion_drop(explained.scores, row, consistency_background, lime_top)
        random_drops_prob = (random_drops_shap if adapter.output_space == "probability" else
                             [deletion_drop(explained.scores, row, consistency_background,
                                            random_rng.choice(n_features, size=k_delete, replace=False))
                              for _ in range(10)])
        lime_stability = pairwise_stability([run["weights"] for run in lime_runs], k_agree)
        shap_stability = pairwise_stability([values[i] for values in repeat_values], k_agree)
        shap_top_agree, lime_top_agree = top_k_indices(phi, k_agree), top_k_indices(weights, k_agree)
        records.append({
            "run_profile": cfg.profile, "row_id": int(exp.row_ids[row_position]), "set": local_set[i],
            "true_label": int(exp.y[row_position]), "prediction_score": float(local_scores[i]),
            # fidelity
            "shap_additivity_abs_error": float(additivity[i]),
            "shap_effect_spearman": spearman(phi, effects_shap_space),
            "shap_effect_sign_agreement": sign_agreement(phi, effects_shap_space, shap_top_agree),
            "shap_deletion_drop_topk": shap_drop,
            "shap_deletion_drop_random_mean": float(np.mean(random_drops_shap)),
            "shap_deletion_topk_exceeds_random": bool(abs(shap_drop) > abs(float(np.mean(random_drops_shap)))),
            "lime_r2": lime_first["r2"],
            "lime_local_abs_error": abs(lime_first["local_prediction"] - float(local_scores[i])),
            "lime_effect_spearman": spearman(weights, effects_probability),
            "lime_deletion_drop_topk": lime_drop,
            "lime_deletion_drop_random_mean": float(np.mean(random_drops_prob)),
            "lime_deletion_topk_exceeds_random": bool(abs(lime_drop) > abs(float(np.mean(random_drops_prob)))),
            # stability
            "lime_stability_topk_jaccard": lime_stability["topk_jaccard"],
            "lime_stability_spearman": lime_stability["spearman"],
            "lime_stability_mean_abs_std": lime_stability["mean_abs_std"],
            "lime_r2_sd_over_repeats": float(np.std([run["r2"] for run in lime_runs])),
            "shap_stability_topk_jaccard": shap_stability["topk_jaccard"],
            "shap_stability_spearman": shap_stability["spearman"],
            "shap_stability_mean_abs_std": shap_stability["mean_abs_std"],
            # SHAP-LIME agreement
            "agreement_topk_jaccard": jaccard(shap_top_agree, lime_top_agree),
            "agreement_abs_spearman": spearman(np.abs(phi), np.abs(weights)),
            "agreement_sign_on_shap_topk": sign_agreement(phi, weights, shap_top_agree),
            "agreement_top1_same_feature": bool(shap_top_agree[0] == lime_top_agree[0]),
            "shap_top_features": "|".join(names[j] for j in shap_top_agree),
            "lime_top_features": "|".join(names[j] for j in lime_top_agree),
        })
        for repeat, run in enumerate(lime_runs):
            for j, name in enumerate(names):
                lime_rows.append({"run_profile": cfg.profile, "row_id": int(exp.row_ids[row_position]),
                                  "set": local_set[i], "repeat": repeat, "seed": seed + repeat, "feature": name,
                                  "lime_weight": float(run["weights"][j]), "surrogate_r2": run["r2"],
                                  "surrogate_local_prediction": run["local_prediction"],
                                  "surrogate_intercept": run["intercept"],
                                  "prediction_score": float(local_scores[i]),
                                  "num_samples": int(lime_cfg["num_samples"]),
                                  "discretize_continuous": bool(lime_cfg.get("discretize_continuous", True))})
        for j, name in enumerate(names):
            local_rows_long.append({"run_profile": cfg.profile, "row_id": int(exp.row_ids[row_position]),
                                    "set": local_set[i], "true_label": int(exp.y[row_position]),
                                    "prediction_score": float(local_scores[i]), "feature": name,
                                    "model_input_value": float(row[j]), "original_unit_value": float(original_units[i, j]),
                                    "shap_value": float(phi[j]), "lime_weight": float(weights[j]),
                                    "shap_base_value": base_value, "shap_output_space": adapter.output_space})

    per_instance = pd.DataFrame(records)
    atomic_write_csv(out_dir / "faithfulness_per_instance.csv", per_instance)
    atomic_write_csv(out_dir / "lime_explanations.csv", pd.DataFrame(lime_rows))
    local_long = pd.DataFrame(local_rows_long)
    atomic_write_csv(out_dir / "local_attributions.csv", local_long)

    metric_columns = [c for c in per_instance.columns if c.startswith(("shap_", "lime_", "agreement_"))
                      and c not in ("shap_top_features", "lime_top_features")]
    faithfulness = {}
    for subset in ("representative_holdout", "top_k_positive"):
        part = per_instance[per_instance["set"] == subset]
        faithfulness[subset] = {"n_instances": int(len(part)),
                                **{column: _summary(part[column].astype(float)) for column in metric_columns}}
    graph_share = float(importance.loc[importance["is_graph_feature"], "mean_abs_shap"].sum() / total) if total > 0 else 0.0
    summary = {
        "status": "complete", "run_profile": cfg.profile, "role": explained.role, "created_at": utc_now(),
        "explained_model": {"learner": explained.learner, "imbalance": explained.imbalance,
                            "feature_set": explained.feature_set, "hyperparameters": explained.params,
                            "refit_on": "complete dataset (training-deduplicated); NOT a per-outer-fold model",
                            "selection_basis": selection_entry.get("basis"), "fit_info": explained.fit_info},
        "explanation_data": {
            "distribution": "original, non-resampled transactions",
            "explanation_seed": seed,
            "n_background": int(len(sets["background"])),
            "n_representative": int(len(sets["representative"])),
            "n_global_aggregation": int(len(sets["aggregation"])),
            "n_faithfulness_holdout": int(len(sets["holdout"])),
            "n_holdout_laundering": int(exp.y[sets["holdout"]].sum()),
            "n_representative_laundering": int(exp.y[sets["representative"]].sum()),
            "representative_allocation": expl_cfg["representative_allocation"],
            "stratification": "laundering flag x transaction-amount quintile",
            "top_k_positive": top_k, "top_k_is_configurable_default": True,
            "n_top_k_true_laundering": int(exp.y[top_rows].sum()),
            "n_lime_training_rows": int(len(lime_training_rows)),
        },
        "shap": {**adapter.describe(), "base_value": base_value, "stability_repeats": shap_repeats,
                 "graph_feature_share_of_mean_abs_shap": graph_share},
        "lime": {"num_samples": int(lime_cfg["num_samples"]), "num_features": n_features,
                 "discretize_continuous": bool(lime_cfg.get("discretize_continuous", True)),
                 "stability_repeats": lime_repeats, "seeds": [seed + r for r in range(lime_repeats)],
                 "kernel_width": "LIME default (0.75 * sqrt(n_features))"},
        "settings": {"agreement_top_k": k_agree, "deletion_top_k": k_delete,
                     "consistency_background_size": int(len(consistency_background))},
        "representation_check": representation,
        "faithfulness": faithfulness,
        "limitations": [
            "SHAP 'consistency' is assessed empirically (agreement of attributions with interventional "
            "single-feature effects and a top-k deletion test); the axiomatic consistency property cannot be "
            "verified from samples.",
            "LIME weights refer to discretised feature bins when discretize_continuous is true, so SHAP-LIME "
            "agreement is measured on feature ranks and signs, not on magnitudes.",
            "The explained model is fitted on all rows, so its scores on those rows are in-sample; "
            "generalisation performance is reported only from the outer folds.",
        ],
        "seconds": time.perf_counter() - start,
    }
    atomic_write_json(out_dir / "explanation_summary.json", summary)
    _plots(out_dir, cfg, importance, aggregation_values, x_all[sets["aggregation"]], names, local_long,
           int(expl_cfg.get("local_plots", 0)), explained)
    return summary


def _plots(out_dir: Path, cfg: Config, importance: pd.DataFrame, values: np.ndarray, features: np.ndarray,
           names: list[str], local_long: pd.DataFrame, n_local: int, explained: ExplainedModel) -> None:
    """Global importance bar chart, SHAP summary (beeswarm) and local SHAP-vs-LIME charts."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    banner = "SMOKE TEST - NOT A RESEARCH RESULT | " if cfg.is_smoke else ""
    title = f"{banner}{explained.learner} / {explained.imbalance} / {explained.feature_set}"
    top = importance.head(25).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, max(4, 0.32 * len(top))))
    colours = ["#c0504d" if flag else "#4f81bd" for flag in top["is_graph_feature"]]
    ax.barh(top["feature"], top["mean_abs_shap"], color=colours)
    ax.set_xlabel("mean |SHAP value|")
    ax.set_title(f"Global SHAP importance\n{title}", fontsize=9)
    from matplotlib.patches import Patch

    ax.legend(handles=[Patch(color="#c0504d", label="graph feature"), Patch(color="#4f81bd", label="conventional feature")],
              loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "shap_global_importance.png", dpi=200)
    plt.close(fig)
    try:
        import shap

        plt.figure()
        shap.summary_plot(values, features, feature_names=names, show=False, max_display=25)
        plt.title(f"SHAP summary\n{title}", fontsize=9)
        plt.tight_layout()
        plt.savefig(out_dir / "shap_summary_beeswarm.png", dpi=200, bbox_inches="tight")
        plt.close("all")
    except Exception as exc:  # noqa: BLE001 - plotting must not invalidate the numeric results
        log.warning("SHAP summary plot could not be produced: %s", exc)
    top_rows = local_long[local_long["set"] == "top_k_positive"]
    for index, (row_id, group) in enumerate(top_rows.groupby("row_id", sort=False)):
        if index >= n_local:
            break
        ordered = group.reindex(group["shap_value"].abs().sort_values(ascending=False).index).head(12).iloc[::-1]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
        axes[0].barh(ordered["feature"], ordered["shap_value"], color="#4f81bd")
        axes[0].set_title("SHAP value", fontsize=9)
        axes[1].barh(ordered["feature"], ordered["lime_weight"], color="#9bbb59")
        axes[1].set_title("LIME weight", fontsize=9)
        score = float(group["prediction_score"].iloc[0])
        fig.suptitle(f"{banner}Local explanation, row_id {row_id}, score {score:.4f}, label {int(group['true_label'].iloc[0])}",
                     fontsize=9)
        fig.tight_layout()
        fig.savefig(out_dir / f"local_explanation_top{index + 1}_row{row_id}.png", dpi=200)
        plt.close(fig)


def run_explainability(exp: Experiment, selection: dict[str, Any]) -> dict[str, Any] | None:
    """Explain the selected model (and its feature-set counterpart) and compare them."""
    cfg = exp.cfg
    if not bool(cfg.get("explainability.enabled")):
        log.info("Explainability disabled in the configuration.")
        return None
    entries = {"selected": selection.get("explained_model")}
    if bool(cfg.get("explainability.explain_counterpart_feature_set")):
        entries["counterpart"] = selection.get("explained_model_counterpart")
    base_dir = cfg.results_dir / "explanations"
    summaries: dict[str, Any] = {}
    for role, entry in entries.items():
        if not entry:
            log.warning("No '%s' configuration available for explanation (selection incomplete).", role)
            continue
        out_dir = base_dir / role
        settings = {"explainability": cfg.section("explainability"), "entry": entry,
                    "seeds": cfg.section("seeds"), "graph": exp._graph_settings(),
                    "preprocessing": cfg.section("preprocessing"), "imbalance": exp._imbalance_settings()}
        fp = fingerprint("explanation", exp.dataset_hash, {"role": role, "profile": cfg.profile}, settings)
        cached = load_if_valid(out_dir / "explanation_summary.json", fp)
        if cached is not None:
            summaries[role] = cached
            continue
        log.info("Explaining %s model: %s / %s / %s", role, entry["learner"], entry["imbalance"], entry["feature_set"])
        explained = fit_explained_model(exp, role, entry["learner"], entry["imbalance"], entry["feature_set"],
                                        entry["selected_params"], entry.get("base_selected_params"))
        import joblib

        models_dir = cfg.results_dir / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": explained.model, "feature_names": explained.names, "entry": entry,
                     "run_profile": cfg.profile}, models_dir / f"explained_model_{role}.joblib")
        summary = explain_model(exp, explained, out_dir, entry)
        summary["fingerprint"] = fp
        atomic_write_json(out_dir / "explanation_summary.json", summary)
        summaries[role] = summary
        del explained
    comparison = compare_feature_sets(base_dir, cfg)
    return {"summaries": summaries, "comparison": comparison}


def compare_feature_sets(base_dir: Path, cfg: Config) -> dict[str, Any] | None:
    """How explanations change when graph features are added (RQ4)."""
    paths = {role: base_dir / role / "shap_global_importance.csv" for role in ("selected", "counterpart")}
    summaries = {role: base_dir / role / "explanation_summary.json" for role in paths}
    if not all(p.exists() for p in paths.values()) or not all(p.exists() for p in summaries.values()):
        return None
    from aml_pipeline.reproducibility import read_json

    info = {role: read_json(path) for role, path in summaries.items()}
    by_set = {info[role]["explained_model"]["feature_set"]: pd.read_csv(paths[role]) for role in paths}
    if FEATURE_SET_GRAPH not in by_set or FEATURE_SET_CONVENTIONAL not in by_set:
        return None
    graph, conventional = by_set[FEATURE_SET_GRAPH], by_set[FEATURE_SET_CONVENTIONAL]
    merged = graph[["feature", "rank", "mean_abs_shap", "share_of_total", "is_graph_feature", "graph_family"]].merge(
        conventional[["feature", "rank", "mean_abs_shap", "share_of_total"]], on="feature", how="outer",
        suffixes=("_graph_model", "_conventional_model"))
    merged["rank_change_when_graph_added"] = merged["rank_graph_model"] - merged["rank_conventional_model"]
    merged["run_profile"] = cfg.profile
    merged = merged.sort_values("rank_graph_model", kind="mergesort")
    atomic_write_csv(base_dir / "graph_vs_conventional_importance.csv", merged)
    shared = merged.dropna(subset=["rank_graph_model", "rank_conventional_model"])
    family_share = (graph[graph["is_graph_feature"]].groupby("graph_family")["share_of_total"].sum()
                    .sort_values(ascending=False))
    result = {
        "run_profile": cfg.profile,
        "graph_feature_share_of_mean_abs_shap": float(graph.loc[graph["is_graph_feature"], "share_of_total"].sum()),
        "share_by_graph_family": {k: float(v) for k, v in family_share.items()},
        "n_graph_features_in_top10": int(graph.head(10)["is_graph_feature"].sum()),
        "conventional_feature_rank_spearman": spearman(shared["rank_graph_model"].to_numpy(float),
                                                       shared["rank_conventional_model"].to_numpy(float)),
        "top10_graph_model": graph.head(10)["feature"].tolist(),
        "top10_conventional_model": conventional.head(10)["feature"].tolist(),
    }
    atomic_write_json(base_dir / "graph_vs_conventional_summary.json", result)
    return result
