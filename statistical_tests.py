"""Statistical validation of pairwise comparisons (proposal section 7.13).

All comparisons are made on the *matched* outer-fold results: both
configurations are evaluated on the identical outer test partitions.

* primary test      : corrected paired (resampled) t-test, Nadeau & Bengio (2003);
                      the variance of the mean difference is inflated by
                      ``n_test / n_train`` to account for the overlap between
                      training sets of different folds - the 15 outer
                      evaluations are NOT treated as independent samples;
* distribution-free : Wilcoxon signed-rank test;
* multiplicity      : Benjamini-Hochberg FDR at alpha = 0.05 within a declared
                      family of comparisons;
* effect size       : paired mean difference with a 95% percentile-bootstrap CI.

Decision rule: superiority is claimed only if BOTH adjusted p-values are at or
below alpha; if exactly one is, the pair is ``inconclusive``.  Friedman-Nemenyi
is deliberately not implemented (it assumes independent datasets).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats


def nadeau_bengio_corrected_ttest(differences: np.ndarray, test_train_ratio: float) -> dict[str, Any]:
    """Corrected paired t-test for cross-validated estimates.

    ``t = mean(d) / sqrt((1/J + n_test/n_train) * var(d))`` with ``J - 1``
    degrees of freedom, where ``d`` are the J matched per-fold differences.
    """
    d = np.asarray(differences, dtype=np.float64)
    j = len(d)
    out: dict[str, Any] = {"n": int(j), "df": int(j - 1) if j > 1 else None, "test_train_ratio": float(test_train_ratio)}
    if j < 2:
        return {**out, "statistic": None, "p_value": None, "note": "fewer than two matched differences"}
    mean = float(d.mean())
    variance = float(d.var(ddof=1))
    if variance == 0.0:
        if mean == 0.0:
            return {**out, "statistic": 0.0, "p_value": 1.0, "note": "all differences are zero"}
        return {**out, "statistic": float(np.sign(mean) * np.inf), "p_value": 0.0,
                "note": "zero variance with a non-zero constant difference"}
    statistic = mean / np.sqrt((1.0 / j + test_train_ratio) * variance)
    p_value = float(2.0 * stats.t.sf(abs(statistic), df=j - 1))
    return {**out, "statistic": float(statistic), "p_value": p_value, "note": None}


def wilcoxon_signed_rank(differences: np.ndarray) -> dict[str, Any]:
    """Two-sided Wilcoxon signed-rank test on the matched differences."""
    d = np.asarray(differences, dtype=np.float64)
    nonzero = d[d != 0]
    if len(d) < 2:
        return {"statistic": None, "p_value": None, "n_nonzero": int(len(nonzero)),
                "note": "fewer than two matched differences"}
    if len(nonzero) == 0:
        return {"statistic": 0.0, "p_value": 1.0, "n_nonzero": 0, "note": "all differences are zero"}
    result = stats.wilcoxon(d, zero_method="wilcox", alternative="two-sided", method="auto")
    return {"statistic": float(result.statistic), "p_value": float(result.pvalue), "n_nonzero": int(len(nonzero)),
            "note": None}


def benjamini_hochberg(p_values: list[float | None]) -> list[float | None]:
    """Benjamini-Hochberg adjusted p-values; ``None`` entries are ignored and returned as ``None``."""
    index = [i for i, p in enumerate(p_values) if p is not None and np.isfinite(p)]
    adjusted: list[float | None] = [None] * len(p_values)
    m = len(index)
    if m == 0:
        return adjusted
    values = np.array([p_values[i] for i in index], dtype=np.float64)
    order = np.argsort(values, kind="mergesort")
    ranked = values[order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    ranked = np.clip(ranked, 0.0, 1.0)
    for position, original in enumerate(order):
        adjusted[index[original]] = float(ranked[position])
    return adjusted


def paired_bootstrap_ci(differences: np.ndarray, n_resamples: int, seed: int, level: float = 0.95
                        ) -> tuple[float | None, float | None]:
    """Percentile-bootstrap CI of the paired mean difference over the matched evaluations."""
    d = np.asarray(differences, dtype=np.float64)
    if len(d) < 2:
        return None, None
    rng = np.random.default_rng(seed)
    index = rng.integers(0, len(d), size=(int(n_resamples), len(d)))
    means = d[index].mean(axis=1)
    alpha = (1.0 - level) / 2.0
    low, high = np.quantile(means, [alpha, 1.0 - alpha])
    return float(low), float(high)


def compare_pair(values_a: list[float | None], values_b: list[float | None], test_train_ratio: float,
                 n_resamples: int, seed: int, level: float = 0.95) -> dict[str, Any]:
    """Raw (unadjusted) paired comparison of configuration A against B on matched folds.

    Folds where either configuration's metric is undefined are dropped from
    this pair and counted in ``n_dropped_undefined``.
    """
    pairs = [(a, b) for a, b in zip(values_a, values_b)
             if a is not None and b is not None and np.isfinite(a) and np.isfinite(b)]
    dropped = len(values_a) - len(pairs)
    if len(pairs) < 2:
        return {"n_pairs": len(pairs), "n_dropped_undefined": dropped, "mean_a": None, "mean_b": None,
                "mean_difference": None, "ci_low": None, "ci_high": None,
                "nb_statistic": None, "nb_p_value": None, "nb_df": None, "nb_note": "insufficient matched folds",
                "wilcoxon_statistic": None, "wilcoxon_p_value": None, "wilcoxon_note": "insufficient matched folds"}
    a = np.array([p[0] for p in pairs])
    b = np.array([p[1] for p in pairs])
    d = a - b
    corrected = nadeau_bengio_corrected_ttest(d, test_train_ratio)
    wilcoxon = wilcoxon_signed_rank(d)
    low, high = paired_bootstrap_ci(d, n_resamples, seed, level)
    return {
        "n_pairs": len(pairs), "n_dropped_undefined": dropped,
        "mean_a": float(a.mean()), "mean_b": float(b.mean()),
        "mean_difference": float(d.mean()), "ci_low": low, "ci_high": high,
        "nb_statistic": corrected["statistic"], "nb_p_value": corrected["p_value"], "nb_df": corrected["df"],
        "nb_note": corrected["note"],
        "wilcoxon_statistic": wilcoxon["statistic"], "wilcoxon_p_value": wilcoxon["p_value"],
        "wilcoxon_note": wilcoxon["note"],
    }


def decide(mean_difference: float | None, nb_adjusted: float | None, wilcoxon_adjusted: float | None,
           alpha: float) -> str:
    """Apply the dual-test decision rule of section 7.13."""
    if mean_difference is None or nb_adjusted is None or wilcoxon_adjusted is None:
        return "not_testable"
    nb_significant = nb_adjusted <= alpha
    wilcoxon_significant = wilcoxon_adjusted <= alpha
    if nb_significant and wilcoxon_significant:
        if mean_difference > 0:
            return "A_superior"
        if mean_difference < 0:
            return "B_superior"
        return "inconclusive"
    if nb_significant != wilcoxon_significant:
        return "inconclusive"
    return "no_significant_difference"


def adjust_family(rows: list[dict[str, Any]], alpha: float, scope: str = "family") -> list[dict[str, Any]]:
    """Add BH-adjusted p-values and decisions to the rows of ONE family of comparisons.

    ``scope='family'`` adjusts across every pair x metric of the family (default);
    ``scope='family_metric'`` adjusts separately for each metric.  The two tests
    are adjusted separately (each over the same set of hypotheses).
    """
    if scope not in ("family", "family_metric"):
        raise ValueError("scope must be 'family' or 'family_metric'")
    groups: dict[Any, list[int]] = {}
    for i, row in enumerate(rows):
        groups.setdefault(row["metric"] if scope == "family_metric" else "all", []).append(i)
    for members in groups.values():
        for test in ("nb", "wilcoxon"):
            adjusted = benjamini_hochberg([rows[i][f"{test}_p_value"] for i in members])
            for i, value in zip(members, adjusted):
                rows[i][f"{test}_p_adjusted"] = value
        for i in members:
            rows[i]["n_hypotheses_in_adjustment"] = len(members)
            rows[i]["alpha"] = alpha
            rows[i]["decision"] = decide(rows[i]["mean_difference"], rows[i]["nb_p_adjusted"],
                                         rows[i]["wilcoxon_p_adjusted"], alpha)
    return rows
