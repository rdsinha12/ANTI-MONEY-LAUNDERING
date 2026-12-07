"""Class-imbalance strategies (proposal section 7.7).

Four strategies - the original training distribution, SMOTE, ADASYN and
SMOTE-ENN - implemented with imbalanced-learn.  ``resample_training`` is the
only entry point and must be given a *training partition*: validation and test
partitions are never passed to it, so no synthetic observation can enter an
evaluation partition and evaluation prevalence is never altered.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from aml_pipeline.reproducibility import get_logger

log = get_logger("resampling")

STRATEGY_LABELS = {
    "none": "Original (no resampling)",
    "smote": "SMOTE",
    "adasyn": "ADASYN",
    "smote_enn": "SMOTE-ENN",
}


class ResamplingError(RuntimeError):
    """Raised when a resampler cannot be applied to a training partition."""


def class_counts(y: np.ndarray) -> dict[str, int]:
    y = np.asarray(y)
    return {"n_negative": int((y == 0).sum()), "n_positive": int((y == 1).sum())}


def build_resampler(strategy: str, imbalance_cfg: dict[str, Any], seed: int, n_jobs: int = 1):
    """Instantiate the imbalanced-learn resampler for ``strategy`` (``None`` for the original distribution)."""
    if strategy == "none":
        return None
    from imblearn.combine import SMOTEENN
    from imblearn.over_sampling import ADASYN, SMOTE
    from imblearn.under_sampling import EditedNearestNeighbours
    from sklearn.neighbors import NearestNeighbors

    sampling_strategy = imbalance_cfg.get("sampling_strategy", "auto")
    smote_k = int(imbalance_cfg.get("smote_k_neighbors", 5))

    def smote() -> SMOTE:
        # An explicit estimator must count the query point itself, hence k + 1.
        return SMOTE(sampling_strategy=sampling_strategy, random_state=seed,
                     k_neighbors=NearestNeighbors(n_neighbors=smote_k + 1, n_jobs=n_jobs))

    if strategy == "smote":
        return smote()
    if strategy == "adasyn":
        adasyn_k = int(imbalance_cfg.get("adasyn_n_neighbors", 5))
        return ADASYN(sampling_strategy=sampling_strategy, random_state=seed,
                      n_neighbors=NearestNeighbors(n_neighbors=adasyn_k + 1, n_jobs=n_jobs))
    if strategy == "smote_enn":
        enn = EditedNearestNeighbours(sampling_strategy="all",
                                      n_neighbors=int(imbalance_cfg.get("enn_n_neighbors", 3)),
                                      kind_sel=str(imbalance_cfg.get("enn_kind_sel", "all")), n_jobs=n_jobs)
        return SMOTEENN(sampling_strategy=sampling_strategy, random_state=seed, smote=smote(), enn=enn)
    raise ResamplingError(f"Unknown imbalance strategy '{strategy}'")


def resample_training(
    x_train: np.ndarray,
    y_train: np.ndarray,
    strategy: str,
    imbalance_cfg: dict[str, Any],
    seed: int,
    n_jobs: int = 1,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Resample ONE training partition and log class counts before and after.

    Returns the resampled matrix, labels and an audit record.  With
    ``strategy='none'`` the inputs are returned unchanged (no copy).
    """
    before = class_counts(y_train)
    info: dict[str, Any] = {
        "strategy": strategy,
        "seed": int(seed),
        "partition_role": "training",
        "before": before,
        "parameters": {k: imbalance_cfg.get(k) for k in (
            "sampling_strategy", "smote_k_neighbors", "adasyn_n_neighbors", "enn_n_neighbors", "enn_kind_sel")},
    }
    if strategy == "none":
        info.update({"after": before, "n_rows_added": 0, "n_rows_removed": 0, "seconds": 0.0})
        return x_train, np.asarray(y_train), info

    minority = min(before["n_negative"], before["n_positive"])
    needed = max(int(imbalance_cfg.get("smote_k_neighbors", 5)), int(imbalance_cfg.get("adasyn_n_neighbors", 5))) + 1
    if minority < needed:
        raise ResamplingError(
            f"{strategy}: the training partition has only {minority} minority observations; "
            f"at least {needed} are required for the configured number of neighbours.")
    resampler = build_resampler(strategy, imbalance_cfg, seed, n_jobs)
    start = time.perf_counter()
    try:
        x_resampled, y_resampled = resampler.fit_resample(x_train, np.asarray(y_train))
    except MemoryError as exc:
        raise ResamplingError(f"{strategy}: out of memory while resampling {len(y_train)} training rows: {exc}") from exc
    except (ValueError, RuntimeError) as exc:
        raise ResamplingError(f"{strategy}: resampler failed on the training partition: {exc}") from exc
    seconds = time.perf_counter() - start
    x_resampled = np.ascontiguousarray(x_resampled, dtype=np.float32)
    y_resampled = np.asarray(y_resampled).astype(np.int8)
    after = class_counts(y_resampled)
    n_original = len(y_train)
    info.update({
        "after": after,
        "n_rows_before": int(n_original),
        "n_rows_after": int(len(y_resampled)),
        "n_rows_added": int(max(len(y_resampled) - n_original, 0)),
        "n_rows_removed": int(max(n_original - len(y_resampled), 0)),
        "net_row_change": int(len(y_resampled) - n_original),
        "seconds": seconds,
    })
    log.info("Resampling %s: %s -> %s in %.1fs", strategy, before, after, seconds)
    return x_resampled, y_resampled, info
