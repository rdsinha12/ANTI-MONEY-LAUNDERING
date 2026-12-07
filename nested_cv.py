"""Nested repeated stratified cross-validation engine (proposal sections 7.1, 7.9, 7.10).

Outer layer : repeated stratified K-fold (5 x 3 = 15 evaluations at fixed repeat
              seeds) - used ONLY for final performance estimation.
Inner layer : stratified 3-fold inside every outer training fold - used for
              hyperparameter search, threshold selection, stacking meta-features,
              feature-selection diagnostics and ablation decisions.

Data flow per outer fold (every arrow is recorded in the leakage audit):

    outer training rows --dedupe--> fit imputer/encoder/scaler + graph --> X_outer_train
    outer test rows     ---------- transform only ---------------------> X_outer_test
    inner training rows --dedupe--> fit imputer/encoder/scaler (+ graph) -> X_inner_train
    inner validation    ---------- transform only ----------------------> X_inner_val
    resampling          : fitted and applied to training matrices only

A *unit* is one (outer fold, feature set, imbalance strategy, learner).  Its
checkpoint is written in two atomic phases (``search.json`` then ``unit.json``);
a unit counts as complete only when ``unit.json`` says so and its fingerprint
matches the current configuration, dataset hash and fold identity.

The hyperparameter search is a hand-written loop that is technically equivalent
to ``RandomizedSearchCV`` (same ``ParameterSampler`` candidates, same
``average_precision`` scoring on the inner validation folds, same arg-max of
the mean score) - a custom loop is required because pre-processing and graph
features are fold-specific, because the out-of-fold predictions of the selected
candidate are needed for stacking and threshold selection, and because the
search must be resumable.  ``tests/test_nested_cv.py`` verifies the equivalence.
"""

from __future__ import annotations

import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold

from aml_pipeline.config import (
    FEATURE_SET_GRAPH,
    STACKING,
    Config,
    fold_tag,
)
from aml_pipeline.data_io import Dataset, dataset_hashes, load_dataset
from aml_pipeline.evaluation import (
    evaluate_predictions,
    metrics_from_confusion,
    confusion_counts,
    select_threshold,
    threshold_free_metrics,
)
from aml_pipeline.feature_selection import assert_no_graph_leak, feature_set_names, fold_diagnostics
from aml_pipeline.graph_features import (
    attach_graph_features,
    compute_or_load_graph_features,
    graph_feature_names,
    history_indicator_names,
)
from aml_pipeline.models import build_estimator, positive_scores, sample_candidates
from aml_pipeline.preprocessing import (
    BaseTable,
    FoldPreprocessor,
    build_base_table,
    deduplicate_training_rows,
    make_preprocessor,
)
from aml_pipeline.reproducibility import (
    array_digest,
    atomic_save_npz,
    atomic_write_json,
    atomic_write_parquet,
    derive_seed,
    fingerprint,
    get_logger,
    load_if_valid,
    load_npz,
    read_json,
    utc_now,
)
from aml_pipeline.resampling import ResamplingError, resample_training
from aml_pipeline.stacking import (
    assert_aligned,
    assert_out_of_fold,
    build_meta_features,
    fit_meta_learner,
    meta_is_shallower,
)

log = get_logger("nested_cv")


class SearchFailed(RuntimeError):
    """Raised when no hyperparameter candidate could be evaluated."""


class BudgetExhausted(RuntimeError):
    """Raised when the ``--max-units`` budget of a run has been used up."""


class DependencyMissing(RuntimeError):
    """Raised when a unit needs another unit that is not complete."""


# --------------------------------------------------------------------------- splits

@dataclass
class OuterFold:
    repeat: int
    fold: int
    train_rows: np.ndarray
    test_rows: np.ndarray
    repeat_seed: int

    @property
    def tag(self) -> str:
        return fold_tag(self.repeat, self.fold)


def make_outer_folds(y: np.ndarray, n_splits: int, repeat_seeds: list[int]) -> list[OuterFold]:
    """Repeated stratified K-fold with one fixed seed per repeat (identical for every configuration)."""
    folds: list[OuterFold] = []
    placeholder = np.zeros(len(y), dtype=np.int8)
    for repeat, seed in enumerate(repeat_seeds, start=1):
        splitter = StratifiedKFold(n_splits=int(n_splits), shuffle=True, random_state=int(seed))
        for fold, (train, test) in enumerate(splitter.split(placeholder, y), start=1):
            folds.append(OuterFold(repeat, fold, np.sort(train), np.sort(test), int(seed)))
    return folds


def stratified_sample_positions(y: np.ndarray, fraction: float, seed: int) -> np.ndarray:
    """Sorted positions of a stratified random sample: ``round(fraction * n_class)`` rows of each class."""
    if not 0.0 < fraction <= 1.0:
        raise ValueError("sample fraction must be in (0, 1]")
    rng = np.random.default_rng(int(seed))
    chosen = []
    for label in np.unique(y):
        members = np.nonzero(y == label)[0]
        size = max(int(round(fraction * len(members))), 1)
        chosen.append(rng.choice(members, size=size, replace=False))
    return np.sort(np.concatenate(chosen))


def make_inner_folds(y_outer_train: np.ndarray, n_splits: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Stratified inner folds as index arrays local to the outer training rows."""
    splitter = StratifiedKFold(n_splits=int(n_splits), shuffle=True, random_state=int(seed))
    placeholder = np.zeros(len(y_outer_train), dtype=np.int8)
    return [(np.sort(train), np.sort(validation)) for train, validation in splitter.split(placeholder, y_outer_train)]


# --------------------------------------------------------------------------- generic search

@dataclass
class SearchOutcome:
    results: list[dict[str, Any]]
    best_index: int
    best_oof: list[np.ndarray]
    seconds: float


def round_scores(scores: np.ndarray) -> np.ndarray:
    """Round prediction scores to float32 precision (returned as float64).

    Predictions are stored on disk as float32.  Rounding before any metric or
    threshold is computed guarantees that metrics recomputed from the stored
    predictions are identical to the reported ones.
    """
    return np.asarray(scores, dtype=np.float32).astype(np.float64)


def primary_score(y_true: np.ndarray, scores: np.ndarray, metric: str) -> float:
    """Inner-validation value of the configured primary search metric (PR-AUC)."""
    if metric == "pr_auc_ap":
        return float(average_precision_score(y_true, scores))
    return float(threshold_free_metrics(y_true, scores)["pr_auc_trapz"])


def _mcc_at(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> float | None:
    return metrics_from_confusion(**confusion_counts(y_true, scores, threshold)).get("mcc")


def run_inner_search(
    candidates: list[dict[str, Any]],
    n_folds: int,
    get_fold: Callable[[int], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    fit_predict: Callable[[dict[str, Any], np.ndarray, np.ndarray, np.ndarray], np.ndarray],
    primary_metric: str,
    partial_dir: Path | None = None,
    partial_fingerprint: str | None = None,
    label: str = "",
) -> SearchOutcome:
    """Randomised hyperparameter search scored on the inner validation folds.

    Every candidate is fitted on each inner training fold and scored on the
    matching inner validation fold.  The candidate with the highest mean
    primary metric is selected (first index on ties, as ``RandomizedSearchCV``).
    A candidate that fails on any fold receives a NaN mean and cannot be
    selected (``error_score=nan`` semantics); its error text is logged.
    Progress is checkpointed after every candidate so the search can resume.
    """
    start = time.perf_counter()
    results: list[dict[str, Any]] = []
    best_index, best_mean, best_oof = -1, -np.inf, []
    partial_json = partial_dir / "partial_search.json" if partial_dir else None
    partial_npz = partial_dir / "partial_oof.npz" if partial_dir else None
    if partial_json is not None and partial_json.exists():
        try:
            state = read_json(partial_json)
            if state.get("fingerprint") == partial_fingerprint and (state["best_index"] < 0 or partial_npz.exists()):
                results = state["results"]
                best_index = int(state["best_index"])
                if best_index >= 0:
                    stored = load_npz(partial_npz)
                    best_oof = [stored[f"fold{j}"] for j in range(n_folds)]
                    best_mean = float(results[best_index]["mean_primary"])
                log.info("%s resuming search at candidate %d/%d", label, len(results) + 1, len(candidates))
        except (OSError, ValueError, KeyError):
            results, best_index, best_mean, best_oof = [], -1, -np.inf, []

    for index, params in enumerate(candidates):
        if index < len(results):
            continue
        fold_primary: list[float | None] = []
        fold_mcc: list[float | None] = []
        fold_predictions: list[np.ndarray] = []
        fit_seconds = 0.0
        error: str | None = None
        for j in range(n_folds):
            x_train, y_train, x_validation, y_validation = get_fold(j)
            tick = time.perf_counter()
            try:
                scores = round_scores(fit_predict(params, x_train, y_train, x_validation))
                if not np.all(np.isfinite(scores)):
                    raise FloatingPointError("non-finite prediction scores")
            except Exception as exc:  # noqa: BLE001 - recorded, candidate is disqualified
                error = f"inner fold {j + 1}: {type(exc).__name__}: {exc}"
                break
            fit_seconds += time.perf_counter() - tick
            fold_primary.append(primary_score(y_validation, scores, primary_metric))
            fold_mcc.append(_mcc_at(y_validation, scores, 0.5))
            fold_predictions.append(np.asarray(scores, dtype=np.float64))
        if error is None:
            mean_primary: float | None = float(np.mean(fold_primary))
            std_primary: float | None = float(np.std(fold_primary))
            defined_mcc = [m for m in fold_mcc if m is not None]
            mean_mcc = float(np.mean(defined_mcc)) if len(defined_mcc) == len(fold_mcc) else None
        else:
            mean_primary = std_primary = mean_mcc = None
            log.warning("%s candidate %d failed (%s)", label, index, error)
        results.append({
            "candidate_index": index, "params": params,
            "fold_primary": fold_primary, "mean_primary": mean_primary, "std_primary": std_primary,
            "fold_mcc_at_0.5": fold_mcc, "mean_mcc_at_0.5": mean_mcc,
            "fit_predict_seconds": fit_seconds, "error": error,
        })
        improved = mean_primary is not None and mean_primary > best_mean
        if improved:
            best_index, best_mean, best_oof = index, float(mean_primary), fold_predictions
        if partial_json is not None:
            if improved:
                atomic_save_npz(partial_npz, **{f"fold{j}": best_oof[j] for j in range(n_folds)})
            atomic_write_json(partial_json, {"fingerprint": partial_fingerprint, "results": results,
                                             "best_index": best_index})
    if best_index < 0:
        errors = sorted({r["error"] for r in results if r["error"]})
        raise SearchFailed(f"All {len(candidates)} candidates failed. Errors: {errors[:3]}")
    return SearchOutcome(results=results, best_index=best_index, best_oof=best_oof,
                         seconds=time.perf_counter() - start)


# --------------------------------------------------------------------------- scopes

@dataclass
class Scope:
    """One training partition with its evaluation partition, in model-input representation."""

    name: str
    train_rows: np.ndarray
    eval_rows: np.ndarray
    x_train: np.ndarray
    x_eval: np.ndarray
    y_train: np.ndarray
    y_eval: np.ndarray
    names: list[str]
    preprocessor: FoldPreprocessor
    node_table: pd.DataFrame
    audit: dict[str, Any] = field(default_factory=dict)


def peak_memory_gb() -> float:
    """Peak resident memory of this process so far (GiB)."""
    import psutil

    info = psutil.Process().memory_info()
    return round(getattr(info, "peak_wset", info.rss) / 1024**3, 3)


class Experiment:
    """Holds the dataset, the fixed splits and the unit-level execution logic."""

    def __init__(self, cfg: Config, dataset: Dataset | None = None) -> None:
        self.cfg = cfg
        self.dataset = dataset or load_dataset(cfg, dataset_hashes(cfg))
        self.dataset_hash = self.dataset.dataset_hash
        self._graph_context: dict[str, np.ndarray] | None = None
        self.sample_info: dict[str, Any] = {"active": False, "n_rows_full_population": int(len(self.dataset.frame))}
        self._apply_sampling()
        frame = self.dataset.frame
        self.base: BaseTable = build_base_table(frame, cfg, self.dataset.meta)
        self.y = self.dataset.y
        self.row_ids = frame["row_id"].to_numpy(dtype=np.int64)
        self.sender = frame["sender_id"].to_numpy(dtype=np.int64)
        self.beneficiary = frame["beneficiary_id"].to_numpy(dtype=np.int64)
        self.amounts = frame[str(cfg.get("graph.edge_amount_column"))].to_numpy(dtype=np.float64)
        self.n_jobs = int(cfg.get("compute.n_jobs"))
        self._threads_per_learner = dict(cfg.get("compute.n_jobs_per_learner", None) or {})
        self.history_mode = str(cfg.get("graph.history_indicator"))
        self.conventional_names = self.base.conventional_names
        self.graph_names = graph_feature_names()
        self.indicator_names = history_indicator_names(self.history_mode)
        self.outer_folds = make_outer_folds(self.y, int(cfg.get("cv.outer_splits")), list(cfg.get("cv.repeat_seeds")))
        assignment = np.zeros((len(self.y), int(cfg.get("cv.outer_repeats"))), dtype=np.int8)
        for outer in self.outer_folds:
            assignment[outer.test_rows, outer.repeat - 1] = outer.fold
        self.splits_digest = array_digest(assignment)
        self._assignment = assignment
        self.unit_budget: int | None = None
        self.units_computed = 0
        self.retry_failed = False
        self._save_splits()

    def threads_for(self, learner: str) -> int:
        """Threads for one learner: ``compute.n_jobs_per_learner`` overrides ``compute.n_jobs``.

        Thread counts are not part of any fingerprint: they change speed, not the fitted model, for the
        learners where an override is recommended (Random Forest seeds every tree independently of threads).
        """
        return int(self._threads_per_learner.get(learner, self.n_jobs))

    # ------------------------------------------------------------------ optional row sampling (documented deviation)
    def _apply_sampling(self) -> None:
        """Restrict the MODEL population to a stratified random sample when ``dataset.sample.fraction`` < 1.

        The sample preserves the laundering prevalence and is drawn with a fixed seed.  With
        ``graph_scope: full_minus_evaluation`` the transactions outside the sample are kept as graph
        *context*: every graph is built from all non-sampled transactions plus the sampled training rows of
        the scope, so graph features keep their full-network meaning while the evaluation rows of the scope
        are still absent from the graph.  With ``graph_scope: sample_training`` graphs use sampled training
        rows only.  Pre-processing, resampling, model fitting and evaluation always use sampled rows only.
        """
        sample_cfg = self.cfg.get("dataset.sample", None) or {}
        fraction = sample_cfg.get("fraction")
        if fraction is None or float(fraction) >= 1.0:
            return
        full = self.dataset.frame
        labels = full["is_laundering"].to_numpy()
        positions = stratified_sample_positions(labels, float(fraction), int(sample_cfg["seed"]))
        graph_scope = str(sample_cfg.get("graph_scope", "full_minus_evaluation"))
        if graph_scope == "full_minus_evaluation":
            key = list(self.cfg.get("preprocessing.duplicate_key"))
            self._graph_context = {
                "sender": full["sender_id"].to_numpy(dtype=np.int64),
                "beneficiary": full["beneficiary_id"].to_numpy(dtype=np.int64),
                "amounts": full[str(self.cfg.get("graph.edge_amount_column"))].to_numpy(dtype=np.float64),
                "duplicate_group": full.groupby(key, sort=False, dropna=False).ngroup().to_numpy(dtype=np.int64),
                "sample_positions": positions,
                "context_positions": np.setdiff1d(np.arange(len(full)), positions),
            }
        self.sample_info = {
            "active": True, "fraction": float(fraction), "seed": int(sample_cfg["seed"]), "graph_scope": graph_scope,
            "stratified_on": "is_laundering (prevalence preserved)",
            "n_rows_full_population": int(len(full)), "n_laundering_full_population": int(labels.sum()),
            "n_rows_sample": int(len(positions)), "n_laundering_sample": int(labels[positions].sum()),
            "sample_digest": array_digest(positions),
        }
        self.dataset = Dataset(frame=full.iloc[positions].reset_index(drop=True), meta=self.dataset.meta)
        log.warning("DEVIATION ACTIVE: stratified %.1f%% sample -> %d rows (%d laundering); graph scope '%s'",
                    100 * float(fraction), len(positions), self.sample_info["n_laundering_sample"], graph_scope)

    def _graph_transactions(self, train_rows: np.ndarray, eval_rows: np.ndarray, scope_name: str
                            ) -> tuple[np.ndarray, np.ndarray, np.ndarray, str, dict[str, Any]]:
        """Transactions that build the graph of a scope, with a digest and an audit record."""
        if self._graph_context is None:
            return (self.sender[train_rows], self.beneficiary[train_rows], self.amounts[train_rows],
                    array_digest(train_rows), {"n_graph_transactions": int(len(train_rows)), "n_graph_context_rows": 0,
                                               "graph_rows": "training rows of this scope"})
        context = self._graph_context
        rows = np.sort(np.concatenate([context["context_positions"], context["sample_positions"][train_rows]]))
        rows = rows[~pd.Series(context["duplicate_group"][rows]).duplicated(keep="first").to_numpy()]
        evaluation_in_graph = (None if scope_name == "full" else
                               int(np.intersect1d(rows, context["sample_positions"][eval_rows]).size))
        if evaluation_in_graph:
            raise AssertionError(f"{scope_name}: {evaluation_in_graph} evaluation rows found among graph transactions")
        info = {"n_graph_transactions": int(len(rows)),
                "n_graph_context_rows": int(len(context["context_positions"])),
                "evaluation_rows_in_graph": evaluation_in_graph,
                "graph_rows": "all non-sampled transactions (context) + sampled training rows of this scope"}
        return context["sender"][rows], context["beneficiary"][rows], context["amounts"][rows], array_digest(rows), info

    # ------------------------------------------------------------------ paths
    @property
    def checkpoints_dir(self) -> Path:
        return self.cfg.artifacts_dir / "checkpoints"

    def unit_dir(self, tag: str, feature_set: str, imbalance: str, learner: str) -> Path:
        return self.checkpoints_dir / tag / feature_set / imbalance / learner

    def get_outer(self, repeat: int, fold: int) -> OuterFold:
        for outer in self.outer_folds:
            if outer.repeat == repeat and outer.fold == fold:
                return outer
        raise KeyError(f"No outer fold repeat={repeat} fold={fold}")

    def _save_splits(self) -> None:
        directory = self.cfg.artifacts_dir / "splits"
        identity = {"profile": self.cfg.profile, "splits_digest": self.splits_digest}
        fp = fingerprint("splits", self.dataset_hash, identity, self.cfg.section("cv"))
        if load_if_valid(directory / "outer_folds.json", fp, (directory / "outer_folds.parquet",)) is not None:
            return
        table = pd.DataFrame({"row_id": self.row_ids})
        for repeat in range(self._assignment.shape[1]):
            table[f"repeat{repeat + 1}_test_fold"] = self._assignment[:, repeat]
        atomic_write_parquet(directory / "outer_folds.parquet", table)
        atomic_write_json(directory / "outer_folds.json", {
            "status": "complete", "fingerprint": fp, "run_profile": self.cfg.profile, "created_at": utc_now(),
            "dataset_hash": self.dataset_hash, "splits_digest": self.splits_digest, "cv": self.cfg.section("cv"),
            "description": "repeat{r}_test_fold = outer fold in which the row is a TEST row for repeat r; "
                           "inner folds are derived deterministically from cv.inner_seed within each outer training fold.",
            "outer_folds": [{"repeat": o.repeat, "fold": o.fold, "tag": o.tag, "repeat_seed": o.repeat_seed,
                             "n_train": int(len(o.train_rows)), "n_test": int(len(o.test_rows)),
                             "n_test_positive": int(self.y[o.test_rows].sum())} for o in self.outer_folds],
        })

    # ------------------------------------------------------------------ scopes
    def build_scope(self, tag: str, name: str, train_rows_raw: np.ndarray, eval_rows: np.ndarray,
                    node_table: pd.DataFrame | None = None, graph_source: str | None = None) -> Scope:
        """Fit every fitted component on the training partition and transform both partitions."""
        train_rows, n_duplicates = deduplicate_training_rows(train_rows_raw, self.base.duplicate_group)
        eval_rows = np.sort(np.asarray(eval_rows))
        preprocessor = make_preprocessor(self.cfg).fit(self.base, train_rows)
        graph_rows_digest = array_digest(train_rows)
        graph_info: dict[str, Any] = {}
        if node_table is None:
            g_sender, g_beneficiary, g_amounts, graph_digest, graph_info = self._graph_transactions(
                train_rows, eval_rows, name)
            node_table, _ = compute_or_load_graph_features(
                self.cfg, self.dataset_hash, tag, name, g_sender, g_beneficiary, g_amounts, graph_digest)
            del g_sender, g_beneficiary, g_amounts
            graph_source = name
        n_codes = self.dataset.n_accounts
        matrices = []
        names: list[str] = []
        for rows in (train_rows, eval_rows):
            conventional = preprocessor.conventional_block(self.base, rows)
            graph_block, graph_names = attach_graph_features(self.sender[rows], self.beneficiary[rows], node_table,
                                                             n_codes, self.history_mode)
            matrices.append(np.hstack([conventional, graph_block]))
            names = self.conventional_names + graph_names
        preprocessor.fit_scaler(matrices[0], names)
        x_train = preprocessor.scale(matrices[0])
        x_eval = preprocessor.scale(matrices[1])
        del matrices
        audit = {
            "scope": name,
            "n_train_rows_before_dedup": int(len(train_rows_raw)),
            "n_train_rows": int(len(train_rows)),
            "n_duplicates_removed_from_training": int(n_duplicates),
            "n_eval_rows": int(len(eval_rows)),
            "eval_rows_deduplicated": False,
            "train_eval_overlap": int(np.intersect1d(train_rows, eval_rows).size) if name != "full" else None,
            "train_rows_digest": graph_rows_digest,
            "preprocessing_fitted_on": "training rows of this scope only",
            "graph_built_from_scope": graph_source,
            "graph_contains_only_this_scopes_training_rows": graph_source == name,
            **graph_info,
        }
        directory = self.cfg.processed_dir / "fold_preprocessing" / tag
        preprocessor.save(directory, name, extra={"run_profile": self.cfg.profile, "fold": tag, "scope": name,
                                                  "dataset_hash": self.dataset_hash,
                                                  "train_rows_digest": graph_rows_digest})
        return Scope(name=name, train_rows=train_rows, eval_rows=eval_rows, x_train=x_train, x_eval=x_eval,
                     y_train=self.y[train_rows], y_eval=self.y[eval_rows], names=names, preprocessor=preprocessor,
                     node_table=node_table, audit=audit)

    def build_scopes(self, outer: OuterFold) -> dict[str, Scope]:
        """Outer scope plus one scope per inner fold, and the fold's leakage audit record."""
        policy = str(self.cfg.get("graph.inner_fold_policy"))
        scopes: dict[str, Scope] = {"outer": self.build_scope(outer.tag, "outer", outer.train_rows, outer.test_rows)}
        inner = make_inner_folds(self.y[outer.train_rows], int(self.cfg.get("cv.inner_splits")),
                                 int(self.cfg.get("cv.inner_seed")))
        for j, (train_local, validation_local) in enumerate(inner, start=1):
            train_rows = outer.train_rows[train_local]
            validation_rows = outer.train_rows[validation_local]
            if policy == "inner_train_graph":
                scopes[f"inner{j}"] = self.build_scope(outer.tag, f"inner{j}", train_rows, validation_rows)
            else:  # proposal-literal timing: reuse the single outer-training-fold graph
                scope = self.build_scope(outer.tag, f"inner{j}", train_rows, validation_rows,
                                         node_table=scopes["outer"].node_table, graph_source="outer")
                in_graph = int(np.intersect1d(scopes["outer"].train_rows, validation_rows).size)
                scope.audit["n_inner_validation_rows_inside_graph"] = in_graph
                scope.audit["leakage_note"] = (
                    "graph.inner_fold_policy=outer_train_graph: the graph used for this inner fold was built from "
                    "the whole outer training fold, so inner-validation transactions contribute to the graph "
                    "features used during inner model selection (outer test rows never do).")
                scopes[f"inner{j}"] = scope
        n_inner = len(inner)
        integrity = assert_out_of_fold([scopes[f"inner{j}"].train_rows for j in range(1, n_inner + 1)],
                                       [scopes[f"inner{j}"].eval_rows for j in range(1, n_inner + 1)])
        test_in_training = int(np.intersect1d(outer.test_rows, outer.train_rows).size)
        inner_outside = int(sum(np.setdiff1d(scopes[f"inner{j}"].eval_rows, outer.train_rows).size
                                for j in range(1, n_inner + 1)))
        audit = {
            "run_profile": self.cfg.profile, "fold": outer.tag, "created_at": utc_now(),
            "graph_inner_fold_policy": policy,
            "outer_test_rows_in_outer_training": test_in_training,
            "inner_rows_outside_outer_training": inner_outside,
            "outer_test_rows_in_any_graph_or_fitted_component": 0 if test_in_training == 0 and inner_outside == 0 else None,
            "inner_out_of_fold_integrity": integrity,
            "scopes": {name: scope.audit for name, scope in scopes.items()},
            "resampling": "applied to training matrices only (see each unit's resampling log)",
            "label_in_features": False,
        }
        if test_in_training or inner_outside:
            raise AssertionError(f"Split integrity violated in {outer.tag}: {audit}")
        atomic_write_json(self.cfg.artifacts_dir / "audit" / f"{outer.tag}_leakage_audit.json", audit)
        self._write_fold_index(outer, scopes, n_inner)
        return scopes

    # ------------------------------------------------------------------ fold index (row identity of predictions)
    def fold_index_path(self, tag: str) -> Path:
        return self.checkpoints_dir / tag / "fold_index.npz"

    def _write_fold_index(self, outer: OuterFold, scopes: dict[str, Scope], n_inner: int) -> None:
        """Row positions of the pooled inner-validation rows and of the outer test rows of one fold.

        Stored once per outer fold; every unit of the fold stores only its
        score vectors, which are aligned with these positions.
        """
        oof_rows = np.concatenate([scopes[f"inner{j}"].eval_rows for j in range(1, n_inner + 1)])
        oof_fold = np.concatenate([np.full(len(scopes[f"inner{j}"].eval_rows), j, dtype=np.int8)
                                   for j in range(1, n_inner + 1)])
        atomic_save_npz(self.fold_index_path(outer.tag), oof_row_position=oof_rows.astype(np.int32),
                        oof_inner_fold=oof_fold, test_row_position=scopes["outer"].eval_rows.astype(np.int32))

    def load_fold_index(self, tag: str) -> dict[str, np.ndarray]:
        index = load_npz(self.fold_index_path(tag))
        return {key: value.astype(np.int64) if key.endswith("row_position") else value for key, value in index.items()}

    def load_predictions(self, tag: str, feature_set: str, imbalance: str, learner: str) -> dict[str, np.ndarray]:
        """Outer-test and inner out-of-fold predictions of a completed unit, with row identifiers and labels."""
        index = self.load_fold_index(tag)
        directory = self.unit_dir(tag, feature_set, imbalance, learner)
        test_score = load_npz(directory / "outer_pred.npz")["score"].astype(np.float64)
        oof_score = load_npz(directory / "inner_oof.npz")["score"].astype(np.float64)
        test_rows, oof_rows = index["test_row_position"], index["oof_row_position"]
        return {
            "test_row_position": test_rows, "test_row_id": self.row_ids[test_rows], "test_y": self.y[test_rows],
            "test_score": test_score,
            "oof_row_position": oof_rows, "oof_row_id": self.row_ids[oof_rows], "oof_y": self.y[oof_rows],
            "oof_inner_fold": index["oof_inner_fold"], "oof_score": oof_score,
        }

    # ------------------------------------------------------------------ feature lists
    def diagnostics_path(self, tag: str, feature_set: str) -> Path:
        return self.cfg.artifacts_dir / "features" / tag / f"feature_diagnostics_{feature_set}.json"

    def feature_names_for(self, tag: str, feature_set: str) -> list[str] | None:
        """Model-input column names of ``feature_set`` in outer fold ``tag``.

        Returns ``None`` when exclusions are enabled but the fold's diagnostics
        have not been computed yet.
        """
        names = feature_set_names(feature_set, self.conventional_names, self.graph_names, self.indicator_names)
        assert_no_graph_leak(feature_set, names)
        if not bool(self.cfg.get("feature_selection.apply_exclusions")):
            return names
        source = feature_set if feature_set in self.cfg.main_feature_sets else FEATURE_SET_GRAPH
        path = self.diagnostics_path(tag, source)
        if not path.exists():
            return None
        excluded = set(read_json(path).get("excluded_features", []))
        return [name for name in names if name not in excluded]

    def _run_diagnostics(self, outer: OuterFold, scopes: dict[str, Scope], feature_set: str) -> None:
        """Feature-selection diagnostics on the inner training folds of this outer iteration."""
        names = feature_set_names(feature_set, self.conventional_names, self.graph_names, self.indicator_names)
        settings = {"feature_selection": self.cfg.section("feature_selection"), "names": names,
                    "splits_digest": self.splits_digest, "graph": self._graph_settings(),
                    "preprocessing": self.cfg.section("preprocessing")}
        fp = fingerprint("feature_diagnostics", self.dataset_hash, {"fold": outer.tag, "feature_set": feature_set}, settings)
        path = self.diagnostics_path(outer.tag, feature_set)
        if load_if_valid(path, fp) is not None:
            return
        inner_names = [name for name in scopes if name.startswith("inner")]
        position = {name: i for i, name in enumerate(scopes["outer"].names)}
        columns = np.array([position[name] for name in names])
        training = [(scopes[name].x_train[:, columns], scopes[name].y_train) for name in inner_names]
        record = fold_diagnostics(training, names, self.cfg.section("feature_selection"),
                                  seed=int(self.cfg.get("seeds.model_seed")), n_jobs=self.threads_for("random_forest"))
        record.update({"status": "complete", "fingerprint": fp, "run_profile": self.cfg.profile, "fold": outer.tag,
                       "feature_set": feature_set, "created_at": utc_now()})
        atomic_write_json(path, record)

    # ------------------------------------------------------------------ fingerprints
    def _graph_settings(self) -> dict[str, Any]:
        graph = self.cfg.section("graph")
        graph.pop("save_edge_tables", None)
        return graph

    def _imbalance_settings(self) -> dict[str, Any]:
        imbalance = self.cfg.section("imbalance")
        for key in ("strategies", "cache_resampled_to_disk", "keep_resampled_cache"):
            imbalance.pop(key, None)
        return imbalance

    def _common_settings(self, feature_names: list[str]) -> dict[str, Any]:
        settings = self._base_settings(feature_names)
        if self.sample_info["active"]:   # added only when sampling is on, so full-data fingerprints are unchanged
            settings["sample"] = self.cfg.get("dataset.sample")
        return settings

    def _base_settings(self, feature_names: list[str]) -> dict[str, Any]:
        return {
            "preprocessing": self.cfg.section("preprocessing"),
            "graph": self._graph_settings(),
            "imbalance": self._imbalance_settings(),
            "cv": self.cfg.section("cv"),
            "search": self.cfg.section("search"),
            "seeds": {k: self.cfg.get(f"seeds.{k}") for k in ("model_seed", "resampling_seed")},
            "threshold": {k: self.cfg.get(f"evaluation.{k}") for k in ("threshold_policy", "fixed_threshold")},
            "splits_digest": self.splits_digest,
            "feature_names": feature_names,
        }

    def single_fingerprint(self, tag: str, feature_set: str, imbalance: str, learner: str,
                           fixed_params: dict[str, Any] | None) -> str | None:
        names = self.feature_names_for(tag, feature_set)
        if names is None:
            return None
        settings = self._common_settings(names)
        settings["learner"] = {"fixed": self.cfg.get(f"learners.fixed.{learner}", {}),
                               "space": self.cfg.get(f"learners.spaces.{learner}")}
        settings["fixed_params"] = fixed_params
        identity = {"fold": tag, "feature_set": feature_set, "imbalance": imbalance, "learner": learner,
                    "profile": self.cfg.profile}
        return fingerprint("unit", self.dataset_hash, identity, settings)

    def stacking_fingerprint(self, tag: str, feature_set: str, imbalance: str, base_fingerprints: dict[str, str],
                             fixed_params: dict[str, Any] | None) -> str:
        settings = {
            "stacking": self.cfg.section("stacking"), "search": self.cfg.section("search"),
            "cv": self.cfg.section("cv"), "seeds": {"model_seed": self.cfg.get("seeds.model_seed")},
            "threshold": {k: self.cfg.get(f"evaluation.{k}") for k in ("threshold_policy", "fixed_threshold")},
            "base_fingerprints": base_fingerprints, "fixed_params": fixed_params,
        }
        identity = {"fold": tag, "feature_set": feature_set, "imbalance": imbalance, "learner": STACKING,
                    "profile": self.cfg.profile}
        return fingerprint("unit", self.dataset_hash, identity, settings)

    # ------------------------------------------------------------------ unit state
    def load_unit(self, tag: str, feature_set: str, imbalance: str, learner: str) -> dict[str, Any] | None:
        path = self.unit_dir(tag, feature_set, imbalance, learner) / "unit.json"
        if not path.exists():
            return None
        try:
            return read_json(path)
        except (OSError, ValueError):
            return None

    def unit_state(self, tag: str, feature_set: str, imbalance: str, learner: str, expected_fp: str | None) -> str:
        """``complete`` | ``failed`` | ``stale`` | ``missing`` for one unit."""
        unit = self.load_unit(tag, feature_set, imbalance, learner)
        if unit is None:
            return "missing"
        if expected_fp is None or unit.get("fingerprint") != expected_fp:
            return "stale"
        if unit.get("status") == "complete":
            directory = self.unit_dir(tag, feature_set, imbalance, learner)
            if (directory / "outer_pred.npz").exists() and (directory / "inner_oof.npz").exists():
                return "complete"
            return "missing"
        return "failed" if unit.get("status") == "failed" else "missing"

    def _should_run(self, state: str) -> bool:
        if state == "complete":
            return False
        if state == "failed":
            return self.retry_failed
        return True

    def _spend_budget(self) -> None:
        self.units_computed += 1
        if self.unit_budget is not None and self.units_computed >= self.unit_budget:
            raise BudgetExhausted(f"Stopped after computing {self.units_computed} unit(s) (--max-units).")

    def _reference_params(self, tag: str, fixed_from: str | None, imbalance: str, learner: str
                          ) -> dict[str, Any] | None:
        """Hyperparameters selected for the reference feature set (used by ablation re-fits)."""
        if fixed_from is None:
            return None
        unit = self.load_unit(tag, fixed_from, imbalance, learner)
        if unit is None or unit.get("status") != "complete":
            raise DependencyMissing(f"Reference unit {tag}/{fixed_from}/{imbalance}/{learner} is not complete")
        return unit["selected_params"]

    def _write_failed(self, directory: Path, base_record: dict[str, Any], fp: str | None, error: str) -> None:
        log.error("UNIT FAILED %s: %s", directory.relative_to(self.checkpoints_dir).as_posix(), error)
        atomic_write_json(directory / "unit.json", {**base_record, "status": "failed", "fingerprint": fp,
                                                    "error": error, "completed_at": utc_now(),
                                                    "peak_rss_gb": peak_memory_gb()})

    # ------------------------------------------------------------------ single-learner pass
    def run_single_pass(self, feature_sets: list[str], imbalances: list[str], learners: list[str],
                        fixed_from: str | None = None, folds: list[OuterFold] | None = None) -> None:
        """Run every pending single-learner unit, one outer fold at a time."""
        for outer in folds or self.outer_folds:
            pending = []
            for feature_set in feature_sets:
                for imbalance in imbalances:
                    for learner in learners:
                        try:
                            fixed = self._reference_params(outer.tag, fixed_from, imbalance, learner)
                        except DependencyMissing as exc:
                            log.warning("Skipping %s/%s/%s/%s: %s", outer.tag, feature_set, imbalance, learner, exc)
                            continue
                        fp = self.single_fingerprint(outer.tag, feature_set, imbalance, learner, fixed)
                        if self._should_run(self.unit_state(outer.tag, feature_set, imbalance, learner, fp)):
                            pending.append((feature_set, imbalance, learner))
            if not pending:
                continue
            log.info("Outer fold %s: %d pending single-learner unit(s)", outer.tag, len(pending))
            scopes = self.build_scopes(outer)
            for feature_set in feature_sets:
                if not any(p[0] == feature_set for p in pending):
                    continue
                if feature_set in self.cfg.main_feature_sets:
                    self._run_diagnostics(outer, scopes, feature_set)
                names = self.feature_names_for(outer.tag, feature_set)
                position = {name: i for i, name in enumerate(scopes["outer"].names)}
                columns = np.array([position[name] for name in names])
                for imbalance in imbalances:
                    todo = [p[2] for p in pending if p[0] == feature_set and p[1] == imbalance]
                    if not todo:
                        continue
                    cell = _Cell(self, outer, scopes, feature_set, names, columns, imbalance, learners)
                    try:
                        for learner in todo:
                            fixed = self._reference_params(outer.tag, fixed_from, imbalance, learner)
                            self._run_single_unit(outer, scopes, cell, learner, fixed)
                    finally:
                        cell.release()
            del scopes

    def _run_single_unit(self, outer: OuterFold, scopes: dict[str, Scope], cell: "_Cell", learner: str,
                         fixed_params: dict[str, Any] | None) -> None:
        cfg = self.cfg
        feature_set, imbalance = cell.feature_set, cell.imbalance
        directory = self.unit_dir(outer.tag, feature_set, imbalance, learner)
        directory.mkdir(parents=True, exist_ok=True)
        fp = self.single_fingerprint(outer.tag, feature_set, imbalance, learner, fixed_params)
        label = f"[{outer.tag}/{feature_set}/{imbalance}/{learner}]"
        mode = "fixed" if fixed_params is not None else "search"
        base_record = {
            "run_profile": cfg.profile, "repeat": outer.repeat, "fold": outer.fold, "fold_tag": outer.tag,
            "feature_set": feature_set, "imbalance": imbalance, "learner": learner, "mode": mode,
            "n_features": len(cell.names), "feature_names": cell.names, "dataset_hash": self.dataset_hash,
            "started_at": utc_now(),
        }
        unit_start = time.perf_counter()
        n_inner = int(cfg.get("cv.inner_splits"))
        model_seed = int(cfg.get("seeds.model_seed"))
        learner_fixed = cfg.get(f"learners.fixed.{learner}", {})
        primary = str(cfg.get("search.primary_metric"))

        def fit_predict(params: dict[str, Any], x_train: np.ndarray, y_train: np.ndarray, x_eval: np.ndarray):
            model = build_estimator(learner, params, learner_fixed, model_seed, self.threads_for(learner))
            model.fit(x_train, y_train)
            return positive_scores(model, x_eval)

        # ---------------- phase 1: inner search
        search_path = directory / "search.json"
        oof_path = directory / "inner_oof.npz"
        search = load_if_valid(search_path, fp, (oof_path,))
        try:
            if search is None:
                candidates = ([fixed_params] if fixed_params is not None else
                              sample_candidates(cfg.get(f"learners.spaces.{learner}"), int(cfg.get("search.n_iter")),
                                                int(cfg.get("search.tuning_seed"))))
                inner_training = [cell.training(f"inner{j}") for j in range(1, n_inner + 1)]

                def get_fold(j: int):
                    x_train, y_train, _ = inner_training[j]
                    return x_train, y_train, cell.evaluation(f"inner{j + 1}"), scopes[f"inner{j + 1}"].y_eval

                log.info("%s inner search: %d candidate(s) x %d inner folds", label, len(candidates), n_inner)
                outcome = run_inner_search(candidates, n_inner, get_fold, fit_predict, primary, directory, fp, label)
                oof_rows = np.concatenate([scopes[f"inner{j}"].eval_rows for j in range(1, n_inner + 1)])
                oof_fold = np.concatenate([np.full(len(scopes[f"inner{j}"].eval_rows), j, dtype=np.int8)
                                           for j in range(1, n_inner + 1)])
                oof_y = self.y[oof_rows]
                oof_scores = np.concatenate(outcome.best_oof)
                threshold = select_threshold(oof_y, oof_scores, str(cfg.get("evaluation.threshold_policy")),
                                             float(cfg.get("evaluation.fixed_threshold")))
                selected = outcome.results[outcome.best_index]
                inner_at_threshold = _inner_threshold_summary(oof_y, oof_scores, oof_fold, threshold["threshold"])
                search = {
                    "status": "complete", "fingerprint": fp, **base_record,
                    "candidates": outcome.results, "n_candidates": len(candidates),
                    "selected_index": outcome.best_index, "selected_params": selected["params"],
                    "inner_mean_primary": selected["mean_primary"], "inner_std_primary": selected["std_primary"],
                    "inner_fold_primary": selected["fold_primary"],
                    "inner_mean_mcc_at_0.5": selected["mean_mcc_at_0.5"],
                    "inner_at_selected_threshold": inner_at_threshold,
                    "primary_metric": primary, "threshold": threshold,
                    "tuning_seed": int(cfg.get("search.tuning_seed")), "model_seed": model_seed,
                    "inner_resampling": [info for _, _, info in inner_training],
                    "oof_provenance": "each inner-validation row is predicted by the model fitted on the matching "
                                      "inner training fold (which excludes that row)",
                    "search_seconds": outcome.seconds, "completed_at": utc_now(),
                    "oof_rows_digest": array_digest(oof_rows.astype(np.int64)),
                }
                atomic_save_npz(oof_path, score=oof_scores.astype(np.float32))
                atomic_write_json(search_path, search)
                for stale in ("partial_search.json", "partial_oof.npz"):
                    (directory / stale).unlink(missing_ok=True)

            # ---------------- phase 2: refit on the outer training fold, evaluate once on the outer test fold
            x_train, y_train, outer_resampling = cell.training("outer")
            tick = time.perf_counter()
            model = build_estimator(learner, search["selected_params"], learner_fixed, model_seed, self.threads_for(learner))
            model.fit(x_train, y_train)
            fit_seconds = time.perf_counter() - tick
            tick = time.perf_counter()
            test_scores = round_scores(positive_scores(model, cell.evaluation("outer")))
            predict_seconds = time.perf_counter() - tick
        except (ResamplingError, SearchFailed, MemoryError) as exc:
            self._write_failed(directory, base_record, fp, f"{type(exc).__name__}: {exc}")
            self._spend_budget()
            return
        except Exception as exc:  # noqa: BLE001 - the unit is recorded as failed, never as complete
            log.exception("%s unexpected error", label)
            self._write_failed(directory, base_record, fp, f"{type(exc).__name__}: {exc}")
            self._spend_budget()
            return
        outer_scope = scopes["outer"]
        metrics = evaluate_predictions(outer_scope.y_eval, test_scores, search["threshold"]["threshold"])
        atomic_save_npz(directory / "outer_pred.npz", score=test_scores.astype(np.float32))
        if bool(cfg.get("compute.save_fold_models")):
            import joblib

            joblib.dump(model, directory / "outer_model.joblib")
        atomic_write_json(directory / "unit.json", {
            "status": "complete", "fingerprint": fp, **base_record,
            "selected_params": search["selected_params"], "selected_index": search["selected_index"],
            "n_candidates": search["n_candidates"], "oof_rows_digest": search["oof_rows_digest"],
            "test_rows_digest": array_digest(outer_scope.eval_rows.astype(np.int64)),
            "inner_mean_primary": search["inner_mean_primary"], "inner_std_primary": search["inner_std_primary"],
            "inner_fold_primary": search["inner_fold_primary"],
            "inner_mean_mcc_at_0.5": search["inner_mean_mcc_at_0.5"],
            "inner_at_selected_threshold": search["inner_at_selected_threshold"],
            "primary_metric": search["primary_metric"], "threshold": search["threshold"],
            "outer_metrics": metrics,
            "n_outer_train_rows_before_dedup": int(len(outer.train_rows)),
            "n_outer_train_rows": int(len(outer_scope.train_rows)),
            "n_duplicates_removed_outer_train": outer_scope.audit["n_duplicates_removed_from_training"],
            "n_outer_test_rows": int(len(outer_scope.eval_rows)),
            "outer_resampling": outer_resampling, "inner_resampling": search["inner_resampling"],
            "evaluation_partition_resampled": False,
            "timings": {"search_seconds": search["search_seconds"], "final_fit_seconds": fit_seconds,
                        "outer_predict_seconds": predict_seconds,
                        "unit_wall_seconds_this_invocation": time.perf_counter() - unit_start},
            "peak_rss_gb": peak_memory_gb(), "completed_at": utc_now(), "error": None,
        })
        log.info("%s done: inner PR-AUC %.4f | outer PR-AUC %s MCC %s", label, search["inner_mean_primary"],
                 _fmt(metrics["pr_auc_ap"]), _fmt(metrics["mcc"]))
        self._spend_budget()

    # ------------------------------------------------------------------ stacking pass
    def run_stacking_pass(self, feature_sets: list[str], imbalances: list[str], fixed_from: str | None = None,
                          folds: list[OuterFold] | None = None) -> None:
        """Run every pending stacking unit from the base learners' stored predictions."""
        base_order = list(self.cfg.get("stacking.base_learners"))
        for outer in folds or self.outer_folds:
            for feature_set in feature_sets:
                for imbalance in imbalances:
                    try:
                        base_fixed = {b: self._reference_params(outer.tag, fixed_from, imbalance, b) for b in base_order}
                        meta_fixed = self._reference_params(outer.tag, fixed_from, imbalance, STACKING)
                    except DependencyMissing as exc:
                        log.warning("Skipping stacking %s/%s/%s: %s", outer.tag, feature_set, imbalance, exc)
                        continue
                    base_fps = {b: self.single_fingerprint(outer.tag, feature_set, imbalance, b, base_fixed[b])
                                for b in base_order}
                    states = {b: self.unit_state(outer.tag, feature_set, imbalance, b, base_fps[b]) for b in base_order}
                    if any(v is None for v in base_fps.values()):
                        continue
                    fp = self.stacking_fingerprint(outer.tag, feature_set, imbalance, base_fps, meta_fixed)
                    if not self._should_run(self.unit_state(outer.tag, feature_set, imbalance, STACKING, fp)):
                        continue
                    if any(state != "complete" for state in states.values()):
                        log.warning("Stacking %s/%s/%s waits for base units: %s", outer.tag, feature_set, imbalance,
                                    {b: s for b, s in states.items() if s != "complete"})
                        continue
                    self._run_stacking_unit(outer, feature_set, imbalance, base_order, base_fps, fp, meta_fixed)

    def _run_stacking_unit(self, outer: OuterFold, feature_set: str, imbalance: str, base_order: list[str],
                           base_fps: dict[str, str], fp: str, fixed_params: dict[str, Any] | None) -> None:
        cfg = self.cfg
        directory = self.unit_dir(outer.tag, feature_set, imbalance, STACKING)
        directory.mkdir(parents=True, exist_ok=True)
        label = f"[{outer.tag}/{feature_set}/{imbalance}/{STACKING}]"
        unit_start = time.perf_counter()
        base_units = {b: self.load_unit(outer.tag, feature_set, imbalance, b) for b in base_order}
        predictions = {b: self.load_predictions(outer.tag, feature_set, imbalance, b) for b in base_order}
        index = self.load_fold_index(outer.tag)
        oof_rows, inner_fold, test_rows = index["oof_row_position"], index["oof_inner_fold"], index["test_row_position"]
        # Every base learner must have predicted exactly these rows, in this order.
        assert_aligned({"fold_index": np.array([array_digest(oof_rows)]),
                        **{b: np.array([base_units[b]["oof_rows_digest"]]) for b in base_order}})
        assert_aligned({"fold_index": np.array([array_digest(test_rows)]),
                        **{b: np.array([base_units[b]["test_rows_digest"]]) for b in base_order}})
        if np.intersect1d(oof_rows, test_rows).size:
            raise AssertionError(f"{label} outer test rows found among the meta-feature rows")
        y_oof, y_test = self.y[oof_rows].astype(np.int8), self.y[test_rows].astype(np.int8)
        meta_train = build_meta_features({b: predictions[b]["oof_score"] for b in base_order}, base_order)
        meta_test = build_meta_features({b: predictions[b]["test_score"] for b in base_order}, base_order)
        n_inner = int(cfg.get("cv.inner_splits"))
        model_seed = int(cfg.get("seeds.model_seed"))
        meta_fixed = cfg.get("stacking.meta_fixed", {})
        primary = str(cfg.get("search.primary_metric"))
        base_record = {
            "run_profile": cfg.profile, "repeat": outer.repeat, "fold": outer.fold, "fold_tag": outer.tag,
            "feature_set": feature_set, "imbalance": imbalance, "learner": STACKING,
            "mode": "fixed" if fixed_params is not None else "search",
            "n_features": len(base_units[base_order[0]]["feature_names"]),
            "feature_names": base_units[base_order[0]]["feature_names"],
            "meta_feature_names": [f"oof_{b}" for b in base_order], "dataset_hash": self.dataset_hash,
            "started_at": utc_now(),
        }

        def fit_predict(params: dict[str, Any], x_train: np.ndarray, y_train: np.ndarray, x_eval: np.ndarray):
            return positive_scores(fit_meta_learner(x_train, y_train, params, meta_fixed, model_seed, self.n_jobs), x_eval)

        def get_fold(j: int):
            validation = inner_fold == (j + 1)
            return meta_train[~validation], y_oof[~validation], meta_train[validation], y_oof[validation]

        candidates = ([fixed_params] if fixed_params is not None else
                      sample_candidates(cfg.get("stacking.meta_space"), int(cfg.get("search.n_iter")),
                                        int(cfg.get("search.tuning_seed"))))
        try:
            log.info("%s meta search: %d candidate(s) x %d inner folds", label, len(candidates), n_inner)
            outcome = run_inner_search(candidates, n_inner, get_fold, fit_predict, primary, directory, fp, label)
        except (SearchFailed, MemoryError) as exc:
            self._write_failed(directory, base_record, fp, f"{type(exc).__name__}: {exc}")
            self._spend_budget()
            return
        selected = outcome.results[outcome.best_index]
        meta_oof = np.empty(len(y_oof), dtype=np.float64)
        for j in range(n_inner):
            meta_oof[inner_fold == (j + 1)] = outcome.best_oof[j]
        threshold = select_threshold(y_oof, meta_oof, str(cfg.get("evaluation.threshold_policy")),
                                     float(cfg.get("evaluation.fixed_threshold")))
        tick = time.perf_counter()
        meta_model = fit_meta_learner(meta_train, y_oof, selected["params"], meta_fixed, model_seed, self.n_jobs)
        fit_seconds = time.perf_counter() - tick
        test_scores = round_scores(positive_scores(meta_model, meta_test))
        metrics = evaluate_predictions(y_test, test_scores, threshold["threshold"])
        atomic_save_npz(directory / "inner_oof.npz", score=meta_oof.astype(np.float32))
        atomic_save_npz(directory / "outer_pred.npz", score=test_scores.astype(np.float32))
        search_record = {"status": "complete", "fingerprint": fp, **base_record, "candidates": outcome.results,
                         "n_candidates": len(candidates), "selected_index": outcome.best_index,
                         "selected_params": selected["params"], "search_seconds": outcome.seconds,
                         "completed_at": utc_now()}
        atomic_write_json(directory / "search.json", search_record)
        first_base = base_units[base_order[0]]
        atomic_write_json(directory / "unit.json", {
            "status": "complete", "fingerprint": fp, **base_record,
            "selected_params": selected["params"], "selected_index": outcome.best_index,
            "n_candidates": len(candidates),
            "base_selected_params": {b: base_units[b]["selected_params"] for b in base_order},
            "base_fingerprints": base_fps, "oof_rows_digest": array_digest(oof_rows),
            "test_rows_digest": array_digest(test_rows),
            "inner_mean_primary": selected["mean_primary"], "inner_std_primary": selected["std_primary"],
            "inner_fold_primary": selected["fold_primary"], "inner_mean_mcc_at_0.5": selected["mean_mcc_at_0.5"],
            "inner_at_selected_threshold": _inner_threshold_summary(y_oof, meta_oof, inner_fold, threshold["threshold"]),
            "primary_metric": primary, "threshold": threshold, "outer_metrics": metrics,
            "meta_provenance": {
                "meta_training_rows": "inner-validation rows of the outer training fold (original class distribution)",
                "meta_features": "out-of-fold predictions of the base learners' selected configurations",
                "outer_test_meta_features": "predictions of base learners refitted on the full outer training fold",
                "meta_search_note": "meta candidates are scored by cross-validating the meta-learner over the same "
                                    "inner folds; the base predictions of a meta-validation fold come from models "
                                    "whose training folds include the other meta-validation rows (see D-16)",
                "space_comparison": meta_is_shallower(cfg.get("learners.spaces.lightgbm"), cfg.get("stacking.meta_space")),
            },
            "n_outer_train_rows_before_dedup": first_base["n_outer_train_rows_before_dedup"],
            "n_outer_train_rows": first_base["n_outer_train_rows"],
            "n_duplicates_removed_outer_train": first_base["n_duplicates_removed_outer_train"],
            "n_outer_test_rows": int(len(y_test)),
            "outer_resampling": {"strategy": imbalance, "applies_to": "base learners (see base units)",
                                 "meta_learner_resampled": False},
            "inner_resampling": [], "evaluation_partition_resampled": False,
            "timings": {"search_seconds": outcome.seconds, "final_fit_seconds": fit_seconds,
                        "outer_predict_seconds": 0.0,
                        "base_units_total_seconds": float(sum(
                            base_units[b]["timings"]["search_seconds"] + base_units[b]["timings"]["final_fit_seconds"]
                            for b in base_order)),
                        "unit_wall_seconds_this_invocation": time.perf_counter() - unit_start},
            "peak_rss_gb": peak_memory_gb(), "completed_at": utc_now(), "error": None,
        })
        for stale in ("partial_search.json", "partial_oof.npz"):
            (directory / stale).unlink(missing_ok=True)
        log.info("%s done: inner PR-AUC %.4f | outer PR-AUC %s MCC %s", label, selected["mean_primary"],
                 _fmt(metrics["pr_auc_ap"]), _fmt(metrics["mcc"]))
        self._spend_budget()


def _fmt(value: float | None) -> str:
    return "undefined" if value is None else f"{value:.4f}"


def _inner_threshold_summary(y: np.ndarray, scores: np.ndarray, inner_fold: np.ndarray, threshold: float
                             ) -> dict[str, Any]:
    """Per-inner-fold F2 / MCC / F1 at the selected threshold (inner-loop quantities, used by ablation)."""
    per_fold: dict[str, list[float | None]] = {"f2": [], "mcc": [], "f1": [], "precision": [], "recall": []}
    for j in np.unique(inner_fold):
        mask = inner_fold == j
        values = metrics_from_confusion(**confusion_counts(y[mask], scores[mask], threshold))
        for key in per_fold:
            per_fold[key].append(values.get(key))
    summary: dict[str, Any] = {"threshold": float(threshold), "per_fold": per_fold,
                               "note": "threshold chosen on the pooled inner out-of-fold predictions and applied to "
                                       "the same inner folds (inner-loop quantity; never an outer-test statistic)"}
    for key, values in per_fold.items():
        defined = [v for v in values if v is not None]
        summary[f"mean_{key}"] = float(np.mean(defined)) if len(defined) == len(values) and defined else None
    return summary


class _Cell:
    """Training/evaluation matrices of one (outer fold, feature set, imbalance strategy).

    Resampling depends on the fold, the feature set and the strategy but not on
    the learner or the hyperparameter candidate, so each training partition is
    resampled once and reused by every learner and candidate of the cell - the
    result is identical to refitting the (seeded) resampler inside every fit.
    """

    def __init__(self, experiment: Experiment, outer: OuterFold, scopes: dict[str, Scope], feature_set: str,
                 names: list[str], columns: np.ndarray, imbalance: str, learners: list[str]) -> None:
        self.learners = list(learners)
        self.experiment = experiment
        self.outer = outer
        self.scopes = scopes
        self.feature_set = feature_set
        self.names = names
        self.columns = columns
        self.imbalance = imbalance
        self._training: dict[str, tuple[np.ndarray, np.ndarray, dict[str, Any]]] = {}
        self._evaluation: dict[str, np.ndarray] = {}
        cfg = experiment.cfg
        self.cache_dir = cfg.artifacts_dir / "cache" / "resampled" / outer.tag / feature_set / imbalance
        self.use_disk = bool(cfg.get("imbalance.cache_resampled_to_disk")) and imbalance != "none"

    def evaluation(self, scope_name: str) -> np.ndarray:
        """Evaluation matrix of a scope: column subset only - never resampled."""
        if scope_name not in self._evaluation:
            self._evaluation[scope_name] = np.ascontiguousarray(self.scopes[scope_name].x_eval[:, self.columns])
        return self._evaluation[scope_name]

    def training(self, scope_name: str) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        if scope_name in self._training:
            return self._training[scope_name]
        experiment, cfg = self.experiment, self.experiment.cfg
        scope = self.scopes[scope_name]
        seed = derive_seed(int(cfg.get("seeds.resampling_seed")), self.outer.tag, scope_name)
        identity = {"fold": self.outer.tag, "scope": scope_name, "feature_set": self.feature_set,
                    "imbalance": self.imbalance, "train_rows_digest": array_digest(scope.train_rows)}
        settings = {"imbalance": experiment._imbalance_settings(), "names": self.names, "seed": seed,
                    "graph": experiment._graph_settings(), "preprocessing": cfg.section("preprocessing")}
        fp = fingerprint("resampled", experiment.dataset_hash, identity, settings)
        meta_path, data_path = self.cache_dir / f"{scope_name}.json", self.cache_dir / f"{scope_name}.npz"
        if self.use_disk:
            cached = load_if_valid(meta_path, fp, (data_path,))
            if cached is not None:
                arrays = load_npz(data_path)
                self._training[scope_name] = (arrays["x"], arrays["y"], cached["info"])
                return self._training[scope_name]
        x_train = np.ascontiguousarray(scope.x_train[:, self.columns])
        x_resampled, y_resampled, info = resample_training(
            x_train, scope.y_train, self.imbalance, experiment._imbalance_settings(), seed, experiment.n_jobs)
        info["scope"] = scope_name
        if self.use_disk:
            atomic_save_npz(data_path, x=x_resampled, y=y_resampled)
            atomic_write_json(meta_path, {"status": "complete", "fingerprint": fp, "info": info})
        self._training[scope_name] = (x_resampled, y_resampled, info)
        return self._training[scope_name]

    def release(self) -> None:
        """Free memory and (unless configured otherwise) delete the cell's on-disk resampling cache."""
        self._training.clear()
        self._evaluation.clear()
        if self.use_disk and not bool(self.experiment.cfg.get("imbalance.keep_resampled_cache")):
            # Keep the cache while any unit of this cell is still unfinished (e.g. interrupted run).
            pending = False
            for learner in self.learners:
                unit = self.experiment.load_unit(self.outer.tag, self.feature_set, self.imbalance, learner)
                if unit is None or unit.get("status") not in ("complete", "failed"):
                    pending = True
            if not pending and self.cache_dir.exists():
                shutil.rmtree(self.cache_dir, ignore_errors=True)
