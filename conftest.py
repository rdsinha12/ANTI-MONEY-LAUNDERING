"""Shared pytest fixtures: small, deterministic synthetic data in temporary directories.

No test touches the official dataset or the project's artifacts/results folders.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from aml_pipeline.config import Config, load_config
from aml_pipeline.fixtures import generate_fixture

REPO_ROOT = Path(__file__).resolve().parents[1]
SMOKE_CONFIG = REPO_ROOT / "configs" / "smoke_test.yaml"
RESEARCH_CONFIG = REPO_ROOT / "configs" / "research.yaml"


def _deep_update(target: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            _deep_update(target[key], value)
        else:
            target[key] = value
    return target


def make_config(tmp_path: Path, overrides: dict[str, Any] | None = None, name: str = "test_config.yaml",
                with_fixture: bool = True) -> Config:
    """Smoke configuration relocated to ``tmp_path`` (all outputs stay inside the temp directory)."""
    with open(SMOKE_CONFIG, "r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    raw = copy.deepcopy(raw)
    raw["paths"]["project_root"] = str(tmp_path)
    raw["fixture"].update({"n_accounts": 160, "n_legitimate": 1100, "n_laundering_patterns": 18,
                           "n_exact_duplicates": 5, "n_self_transfers": 60})
    _deep_update(raw, overrides or {})
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / name
    with open(path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(raw, handle, sort_keys=False)
    cfg = load_config(path)
    if with_fixture:
        generate_fixture(cfg)
    return cfg


@pytest.fixture()
def cfg(tmp_path: Path) -> Config:
    return make_config(tmp_path)


@pytest.fixture(scope="session")
def research_cfg() -> Config:
    """The full-research configuration (parsed only - never executed by the tests)."""
    return load_config(RESEARCH_CONFIG)


@pytest.fixture()
def toy_classification() -> tuple[np.ndarray, np.ndarray]:
    """Small imbalanced binary problem with learnable signal."""
    rng = np.random.default_rng(7)
    n = 600
    x = rng.random((n, 6)).astype(np.float32)
    logits = 6.0 * x[:, 0] + 4.0 * x[:, 1] - 3.0 * x[:, 2] - 6.2
    y = (rng.random(n) < 1.0 / (1.0 + np.exp(-logits))).astype(np.int8)
    return x, y
