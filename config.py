"""Configuration loading and validation.

All tunable settings live in a YAML file (``configs/research.yaml`` or
``configs/smoke_test.yaml``).  Paths in the YAML are relative to
``paths.project_root``, which itself is relative to the YAML file, so no
machine-specific absolute path is ever hard-coded in source.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

_MISSING = object()

SINGLE_LEARNERS = (
    "logistic_regression", "decision_tree", "random_forest", "xgboost", "lightgbm", "catboost",
)
STACKING = "stacking"
ALL_LEARNERS = SINGLE_LEARNERS + (STACKING,)
IMBALANCE_STRATEGIES = ("none", "smote", "adasyn", "smote_enn")
GRAPH_FAMILIES = ("degree", "in_degree", "out_degree", "txn_frequency", "pagerank", "betweenness")
FEATURE_SET_CONVENTIONAL = "conventional"
FEATURE_SET_GRAPH = "graph"
PROFILES = ("research", "smoke_test")

REQUIRED_SECTIONS = (
    "run", "paths", "dataset", "preprocessing", "graph", "feature_selection", "imbalance", "cv",
    "search", "learners", "stacking", "evaluation", "statistics", "ablation", "explainability",
    "contingency", "compute", "seeds",
)


class ConfigError(ValueError):
    """Raised when the configuration file is missing or internally inconsistent."""


def ablation_feature_set(family: str) -> str:
    """Name of the leave-one-family-out feature set for ``family``."""
    return f"graph_minus_{family}"


@dataclass
class Config:
    """Parsed configuration with path helpers."""

    raw: dict[str, Any]
    config_path: Path
    root: Path

    # ------------------------------------------------------------------ access
    def get(self, dotted: str, default: Any = _MISSING) -> Any:
        node: Any = self.raw
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                if default is _MISSING:
                    raise ConfigError(f"Missing configuration key '{dotted}' in {self.config_path}")
                return default
            node = node[part]
        return node

    def section(self, name: str) -> dict[str, Any]:
        """Deep copy of a top-level section (safe to hash / mutate)."""
        return copy.deepcopy(self.get(name))

    def _path(self, key: str) -> Path:
        value = Path(str(self.get(f"paths.{key}")))
        return value if value.is_absolute() else (self.root / value)

    # ------------------------------------------------------------------ properties
    @property
    def profile(self) -> str:
        return str(self.get("run.profile"))

    @property
    def is_smoke(self) -> bool:
        return self.profile == "smoke_test"

    @property
    def dataset_dir(self) -> Path:
        return self._path("dataset_dir")

    @property
    def transactions_path(self) -> Path:
        return self.dataset_dir / str(self.get("paths.transactions_file"))

    @property
    def accounts_path(self) -> Path:
        return self.dataset_dir / str(self.get("paths.accounts_file"))

    @property
    def patterns_path(self) -> Path:
        return self.dataset_dir / str(self.get("paths.patterns_file"))

    @property
    def processed_dir(self) -> Path:
        return self._path("processed_dir")

    @property
    def artifacts_dir(self) -> Path:
        return self._path("artifacts_dir")

    @property
    def results_dir(self) -> Path:
        return self._path("results_dir")

    @property
    def logs_dir(self) -> Path:
        return self._path("logs_dir")

    # ------------------------------------------------------------------ derived
    @property
    def learners(self) -> list[str]:
        return list(self.get("learners.enabled"))

    @property
    def single_learners(self) -> list[str]:
        return [name for name in self.learners if name != STACKING]

    @property
    def stacking_enabled(self) -> bool:
        return STACKING in self.learners

    @property
    def imbalance_strategies(self) -> list[str]:
        return list(self.get("imbalance.strategies"))

    @property
    def main_feature_sets(self) -> list[str]:
        return [FEATURE_SET_CONVENTIONAL, FEATURE_SET_GRAPH]

    @property
    def outer_fold_keys(self) -> list[tuple[int, int]]:
        """1-based (repeat, fold) identifiers of the outer evaluations."""
        repeats = int(self.get("cv.outer_repeats"))
        splits = int(self.get("cv.outer_splits"))
        return [(r, k) for r in range(1, repeats + 1) for k in range(1, splits + 1)]


def fold_tag(repeat: int, fold: int) -> str:
    """Directory tag of an outer fold, matching the workspace scaffold (``repeat1_fold1``)."""
    return f"repeat{repeat}_fold{fold}"


def load_config(config_path: str | Path) -> Config:
    """Load, validate and return the configuration at ``config_path``."""
    path = Path(config_path).expanduser().resolve()
    if not path.is_file():
        raise ConfigError(f"Configuration file not found: {path}")
    with open(path, "r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ConfigError(f"Configuration file {path} does not contain a YAML mapping")
    missing = [name for name in REQUIRED_SECTIONS if name not in raw]
    if missing:
        raise ConfigError(f"Configuration {path} is missing sections: {missing}")
    root_value = Path(str(raw["paths"].get("project_root", "..")))
    root = root_value if root_value.is_absolute() else (path.parent / root_value)
    config = Config(raw=raw, config_path=path, root=root.resolve())
    _validate(config)
    return config


def _validate(cfg: Config) -> None:
    """Fail fast on settings that would silently change the methodology."""
    if cfg.profile not in PROFILES:
        raise ConfigError(f"run.profile must be one of {PROFILES}, got '{cfg.profile}'")
    unknown = [name for name in cfg.learners if name not in ALL_LEARNERS]
    if unknown:
        raise ConfigError(f"Unknown learners {unknown}; allowed: {ALL_LEARNERS}")
    unknown = [name for name in cfg.imbalance_strategies if name not in IMBALANCE_STRATEGIES]
    if unknown:
        raise ConfigError(f"Unknown imbalance strategies {unknown}; allowed: {IMBALANCE_STRATEGIES}")
    for name in cfg.single_learners:
        if name not in cfg.get("learners.spaces"):
            raise ConfigError(f"learners.spaces has no search space for '{name}'")
    if cfg.stacking_enabled:
        base = list(cfg.get("stacking.base_learners"))
        absent = [name for name in base if name not in cfg.single_learners]
        if absent:
            raise ConfigError(f"Stacking base learners {absent} are not enabled as single learners")
    repeats = int(cfg.get("cv.outer_repeats"))
    seeds = list(cfg.get("cv.repeat_seeds"))
    if len(seeds) != repeats or len(set(seeds)) != repeats:
        raise ConfigError("cv.repeat_seeds must list one distinct seed per outer repeat")
    if int(cfg.get("cv.outer_splits")) < 2 or int(cfg.get("cv.inner_splits")) < 2:
        raise ConfigError("cv.outer_splits and cv.inner_splits must be >= 2")
    policy = cfg.get("graph.inner_fold_policy")
    if policy not in ("inner_train_graph", "outer_train_graph"):
        raise ConfigError("graph.inner_fold_policy must be 'inner_train_graph' or 'outer_train_graph'")
    if cfg.get("graph.history_indicator") not in ("per_endpoint", "combined"):
        raise ConfigError("graph.history_indicator must be 'per_endpoint' or 'combined'")
    if cfg.get("dataset.node_key") not in ("account", "bank_account"):
        raise ConfigError("dataset.node_key must be 'account' or 'bank_account'")
    if cfg.get("evaluation.threshold_policy") not in ("inner_oof_max_f2", "inner_oof_max_mcc", "fixed"):
        raise ConfigError("evaluation.threshold_policy must be inner_oof_max_f2, inner_oof_max_mcc or fixed")
    if cfg.get("search.primary_metric") not in ("pr_auc_ap", "pr_auc_trapz"):
        raise ConfigError("search.primary_metric must be 'pr_auc_ap' or 'pr_auc_trapz'")
    sample = cfg.get("dataset.sample", None)
    if sample and sample.get("fraction") is not None:
        if not 0.0 < float(sample["fraction"]) <= 1.0:
            raise ConfigError("dataset.sample.fraction must be in (0, 1] or null")
        if "seed" not in sample:
            raise ConfigError("dataset.sample.seed is required when a sample fraction is set")
        if sample.get("graph_scope", "full_minus_evaluation") not in ("full_minus_evaluation", "sample_training"):
            raise ConfigError("dataset.sample.graph_scope must be 'full_minus_evaluation' or 'sample_training'")
    positions = [int(col["position"]) for col in cfg.get("dataset.columns")]
    if positions != list(range(len(positions))):
        raise ConfigError("dataset.columns must list every raw column once, in file order (position 0..n-1)")
