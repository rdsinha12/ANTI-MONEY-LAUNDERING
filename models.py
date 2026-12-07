"""Learner inventory and hyperparameter search spaces (proposal sections 7.8-7.9).

Six individually tuned learners - Logistic Regression, Decision Tree, Random
Forest, XGBoost, LightGBM, CatBoost - plus the meta-LightGBM of the stacking
ensemble (see ``stacking``).  No class weighting is used anywhere: cost-
sensitive learning is explicitly out of the proposal's scope (section 6).

Candidate configurations are drawn with scikit-learn's ``ParameterSampler``,
the sampler used internally by ``RandomizedSearchCV``, so that for a given
seed the candidate list is identical to what ``RandomizedSearchCV`` evaluates.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats
from sklearn.model_selection import ParameterSampler

from aml_pipeline.config import SINGLE_LEARNERS

LEARNER_LABELS = {
    "logistic_regression": "Logistic Regression",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "lightgbm": "LightGBM",
    "catboost": "CatBoost",
    "stacking": "Stacking (RF+XGB+LGBM+CatBoost -> LightGBM)",
}
TREE_LEARNERS = ("decision_tree", "random_forest", "xgboost", "lightgbm", "catboost")


def parse_space(spec: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Convert the YAML search-space specification into ``ParameterSampler`` distributions."""
    space: dict[str, Any] = {}
    for name, entry in spec.items():
        if "choice" in entry:
            space[name] = list(entry["choice"])
            continue
        kind = entry.get("dist")
        low, high = entry.get("low"), entry.get("high")
        if kind == "randint":          # inclusive of both ends
            space[name] = stats.randint(int(low), int(high) + 1)
        elif kind == "uniform":
            space[name] = stats.uniform(float(low), float(high) - float(low))
        elif kind == "loguniform":
            space[name] = stats.loguniform(float(low), float(high))
        else:
            raise ValueError(f"Unsupported search-space entry for '{name}': {entry}")
    return space


def _plain(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    return value


def sample_candidates(spec: dict[str, dict[str, Any]], n_iter: int, seed: int) -> list[dict[str, Any]]:
    """Draw ``n_iter`` hyperparameter candidates (JSON-serialisable) for one learner."""
    sampler = ParameterSampler(parse_space(spec), n_iter=int(n_iter), random_state=int(seed))
    return [{key: _plain(value) for key, value in sorted(candidate.items())} for candidate in sampler]


def build_estimator(name: str, params: dict[str, Any], fixed: dict[str, Any] | None, seed: int, n_jobs: int = 1):
    """Instantiate an unfitted classifier for learner ``name``."""
    settings = {**(fixed or {}), **params}
    if name == "logistic_regression":
        from sklearn.linear_model import LogisticRegression

        return LogisticRegression(random_state=seed, **settings)
    if name == "decision_tree":
        from sklearn.tree import DecisionTreeClassifier

        return DecisionTreeClassifier(random_state=seed, **settings)
    if name == "random_forest":
        from sklearn.ensemble import RandomForestClassifier

        return RandomForestClassifier(random_state=seed, n_jobs=n_jobs, **settings)
    if name == "xgboost":
        from xgboost import XGBClassifier

        return XGBClassifier(random_state=seed, n_jobs=n_jobs, **settings)
    if name == "lightgbm":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(random_state=seed, n_jobs=n_jobs, **settings)
    if name == "catboost":
        from catboost import CatBoostClassifier

        return CatBoostClassifier(random_seed=seed, thread_count=n_jobs, **settings)
    raise ValueError(f"Unknown learner '{name}'; expected one of {SINGLE_LEARNERS}")


def positive_scores(model: Any, features: np.ndarray) -> np.ndarray:
    """Predicted probability of the laundering class for each row."""
    probabilities = model.predict_proba(features)
    return np.asarray(probabilities)[:, 1].astype(np.float64)


def learner_spec(cfg_learners: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Summarise fixed settings and search spaces of every enabled single learner."""
    return {
        name: {"fixed": cfg_learners.get("fixed", {}).get(name, {}), "space": cfg_learners["spaces"][name]}
        for name in cfg_learners["enabled"] if name in SINGLE_LEARNERS
    }
