"""Stacking ensemble under a LightGBM meta-learner (proposal section 7.8).

Level 0 : Random Forest, XGBoost, LightGBM, CatBoost.
Level 1 : LightGBM with a shallower configuration than the level-0 LightGBM.

Leakage rule implemented here and enforced by ``assert_out_of_fold``:
the meta-learner is trained exclusively on *out-of-fold* base predictions - for
each outer training fold every base learner is fitted on the inner training
folds and predicts the matching inner validation fold; the concatenated
inner-validation predictions form the meta-feature matrix.  A base learner's
prediction for an observation it was trained on is never a meta-feature.  At
outer-test time the base learners are refitted on the full outer training
fold, predict the outer test fold, and those fresh predictions are passed
through the already-fitted meta-learner.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from aml_pipeline.models import build_estimator, positive_scores

META_LEARNER_NAME = "lightgbm"


class StackingIntegrityError(RuntimeError):
    """Raised when meta-features are not strictly out-of-fold or are misaligned."""


def build_meta_features(base_scores: dict[str, np.ndarray], base_order: list[str]) -> np.ndarray:
    """Column-stack base-learner scores in the fixed ``base_order``."""
    missing = [name for name in base_order if name not in base_scores]
    if missing:
        raise StackingIntegrityError(f"Missing base-learner predictions for {missing}")
    lengths = {len(base_scores[name]) for name in base_order}
    if len(lengths) != 1:
        raise StackingIntegrityError(f"Base-learner prediction vectors differ in length: {lengths}")
    return np.column_stack([np.asarray(base_scores[name], dtype=np.float64) for name in base_order])


def assert_out_of_fold(inner_train_rows: list[np.ndarray], inner_validation_rows: list[np.ndarray]) -> dict[str, Any]:
    """Verify that no inner-validation row was in the training rows of the model that predicted it.

    Also verifies that the inner validation folds are mutually disjoint, so
    each meta-feature row has exactly one generating model.
    """
    overlaps = [int(np.intersect1d(train, validation, assume_unique=False).size)
                for train, validation in zip(inner_train_rows, inner_validation_rows)]
    if any(overlaps):
        raise StackingIntegrityError(f"Inner training rows overlap their own validation fold: {overlaps}")
    pooled = np.concatenate(inner_validation_rows)
    if len(np.unique(pooled)) != len(pooled):
        raise StackingIntegrityError("An observation appears in more than one inner validation fold")
    return {"train_validation_overlap_per_inner_fold": overlaps, "n_meta_feature_rows": int(len(pooled)),
            "validation_folds_disjoint": True}


def assert_aligned(row_positions: dict[str, np.ndarray]) -> None:
    """All base learners must provide predictions for the same rows in the same order."""
    names = list(row_positions)
    reference = row_positions[names[0]]
    for name in names[1:]:
        if len(row_positions[name]) != len(reference) or not np.array_equal(row_positions[name], reference):
            raise StackingIntegrityError(f"Out-of-fold rows of '{name}' are not aligned with '{names[0]}'")


def meta_is_shallower(level0_space: dict[str, Any], meta_space: dict[str, Any]) -> dict[str, Any]:
    """Compare the meta-LightGBM search space with the level-0 LightGBM space.

    Returns the capacity bounds of both and whether the meta space is strictly
    shallower (smaller maximum ``num_leaves`` and a bounded, smaller ``max_depth``).
    """
    def upper(space: dict[str, Any], key: str) -> float | None:
        entry = space.get(key)
        if entry is None:
            return None
        if "choice" in entry:
            values = [v for v in entry["choice"] if v is not None]
            return float("inf") if any(v == -1 for v in values) else float(max(values))
        return float(entry["high"])

    bounds = {
        "level0_max_num_leaves": upper(level0_space, "num_leaves"),
        "meta_max_num_leaves": upper(meta_space, "num_leaves"),
        "level0_max_depth": upper(level0_space, "max_depth"),
        "meta_max_depth": upper(meta_space, "max_depth"),
    }
    leaves_ok = (bounds["meta_max_num_leaves"] is not None and bounds["level0_max_num_leaves"] is not None
                 and bounds["meta_max_num_leaves"] < bounds["level0_max_num_leaves"])
    depth_ok = (bounds["meta_max_depth"] is not None and np.isfinite(bounds["meta_max_depth"])
                and (bounds["level0_max_depth"] is None or bounds["meta_max_depth"] < bounds["level0_max_depth"]))
    return {**bounds, "meta_is_shallower": bool(leaves_ok and depth_ok)}


def fit_meta_learner(meta_features: np.ndarray, y: np.ndarray, params: dict[str, Any], fixed: dict[str, Any],
                     seed: int, n_jobs: int = 1):
    """Fit the meta-LightGBM on out-of-fold base predictions (original class distribution)."""
    model = build_estimator(META_LEARNER_NAME, params, fixed, seed, n_jobs)
    model.fit(meta_features, y)
    return model


class StackedModel:
    """Fitted stacking ensemble: base learners refitted on the training data + fitted meta-learner."""

    def __init__(self, base_models: dict[str, Any], base_order: list[str], meta_model: Any) -> None:
        self.base_models = base_models
        self.base_order = list(base_order)
        self.meta_model = meta_model

    def base_scores(self, features: np.ndarray) -> np.ndarray:
        return np.column_stack([positive_scores(self.base_models[name], features) for name in self.base_order])

    def predict_scores(self, features: np.ndarray) -> np.ndarray:
        return positive_scores(self.meta_model, self.base_scores(features))

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        positive = self.predict_scores(features)
        return np.column_stack([1.0 - positive, positive])
