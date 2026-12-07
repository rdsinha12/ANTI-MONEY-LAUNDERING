"""Comparative analysis and research reporting (proposal sections 7.12-7.13).

Everything here is derived from saved checkpoints - nothing is re-fitted - so
tables, statistics, plots and the Markdown report can be regenerated at any
time with ``python -m aml_pipeline report``.

The report never contains pre-written findings: every statement is generated
from the stored outer-fold results, and incomplete, failed or smoke-test runs
are labelled as such and excluded from official conclusions.
"""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from aml_pipeline.config import (
    FEATURE_SET_CONVENTIONAL,
    FEATURE_SET_GRAPH,
    GRAPH_FAMILIES,
    STACKING,
    Config,
    ablation_feature_set,
)
from aml_pipeline.evaluation import ALL_METRICS, summarise_metric
from aml_pipeline.models import LEARNER_LABELS
from aml_pipeline.nested_cv import Experiment
from aml_pipeline.pipeline import (
    completion_table,
    load_complete_units,
    progress_estimate,
    select_configurations,
    stacking_imbalance_strategies,
)
from aml_pipeline.reproducibility import (
    atomic_write_csv,
    atomic_write_json,
    atomic_write_text,
    derive_seed,
    get_logger,
    read_json,
    utc_now,
)
from aml_pipeline.resampling import STRATEGY_LABELS
from aml_pipeline.statistical_tests import adjust_family, compare_pair

log = get_logger("reporting")

CONFIG_KEYS = ["feature_set", "imbalance", "learner"]
COUNT_COLUMNS = ["tp", "fp", "tn", "fn"]


# --------------------------------------------------------------------------- tables

def flatten_unit(unit: dict[str, Any]) -> dict[str, Any]:
    """One per-fold result row from a ``unit.json`` record."""
    metrics = unit["outer_metrics"]
    reference = metrics.get("at_reference_threshold", {})
    row = {
        "run_profile": unit["run_profile"], "stage": unit.get("stage"), "repeat": unit["repeat"], "fold": unit["fold"],
        "fold_tag": unit["fold_tag"], "feature_set": unit["feature_set"], "imbalance": unit["imbalance"],
        "learner": unit["learner"], "mode": unit.get("mode"),
        **{name: metrics.get(name) for name in ALL_METRICS},
        **{name: metrics.get(name) for name in COUNT_COLUMNS},
        "threshold": metrics.get("threshold"), "threshold_policy": unit["threshold"].get("policy"),
        "n_evaluated": metrics.get("n_evaluated"), "n_positive": metrics.get("n_positive"),
        "n_negative": metrics.get("n_negative"), "prevalence": metrics.get("prevalence"),
        "undefined_metrics": json.dumps(metrics.get("undefined", {})) if metrics.get("undefined") else "",
        "mcc_at_0.5": reference.get("mcc"), "f2_at_0.5": reference.get("f2"),
        "precision_at_0.5": reference.get("precision"), "recall_at_0.5": reference.get("recall"),
        "inner_mean_pr_auc": unit.get("inner_mean_primary"), "inner_sd_pr_auc": unit.get("inner_std_primary"),
        "inner_mean_f2": (unit.get("inner_at_selected_threshold") or {}).get("mean_f2"),
        "inner_mean_mcc": (unit.get("inner_at_selected_threshold") or {}).get("mean_mcc"),
        "inner_mean_mcc_at_0.5": unit.get("inner_mean_mcc_at_0.5"),
        "n_features": unit.get("n_features"),
        "n_outer_train_rows": unit.get("n_outer_train_rows"), "n_outer_test_rows": unit.get("n_outer_test_rows"),
        "n_duplicates_removed_outer_train": unit.get("n_duplicates_removed_outer_train"),
        "train_rows_after_resampling": (unit.get("outer_resampling") or {}).get("n_rows_after"),
        "search_seconds": unit["timings"].get("search_seconds"),
        "final_fit_seconds": unit["timings"].get("final_fit_seconds"),
        "peak_rss_gb": unit.get("peak_rss_gb"),
        "selected_params": json.dumps(unit.get("selected_params"), sort_keys=True),
        "evaluation_partition_resampled": unit.get("evaluation_partition_resampled"),
        "completed_at": unit.get("completed_at"),
    }
    return row


def summarise(per_fold: pd.DataFrame, n_outer: int, n_boot: int, seed: int, level: float) -> pd.DataFrame:
    """Mean, SD and 95% percentile-bootstrap CI over the outer evaluations of each configuration."""
    rows = []
    for keys, group in per_fold.groupby(["stage"] + CONFIG_KEYS, sort=False):
        row: dict[str, Any] = dict(zip(["stage"] + CONFIG_KEYS, keys))
        row["run_profile"] = group["run_profile"].iloc[0]
        row["n_outer_folds_complete"] = int(len(group))
        row["n_outer_folds_expected"] = int(n_outer)
        row["all_folds_complete"] = bool(len(group) == n_outer)
        for metric in ALL_METRICS:
            values = [None if pd.isna(v) else float(v) for v in group[metric]]
            stats = summarise_metric(values, n_boot, derive_seed(seed, "summary", *keys, metric), level)
            row[f"{metric}_mean"] = stats["mean"]
            row[f"{metric}_sd"] = stats["sd"]
            row[f"{metric}_ci_low"] = stats["ci_low"]
            row[f"{metric}_ci_high"] = stats["ci_high"]
            row[f"{metric}_n_defined"] = stats["n_defined"]
        row["mean_prevalence"] = float(group["prevalence"].mean())
        row["total_evaluated_rows"] = int(group["n_evaluated"].sum())
        row["mean_inner_pr_auc"] = float(group["inner_mean_pr_auc"].mean())
        row["mean_search_seconds"] = float(group["search_seconds"].mean())
        row["mean_final_fit_seconds"] = float(group["final_fit_seconds"].mean())
        row["max_peak_rss_gb"] = float(group["peak_rss_gb"].max())
        rows.append(row)
    return pd.DataFrame(rows)


def candidate_table(exp: Experiment, units: list[dict[str, Any]]) -> pd.DataFrame:
    """Every hyperparameter candidate with its inner-validation scores and the selection decision."""
    rows = []
    for unit in units:
        path = exp.unit_dir(unit["fold_tag"], unit["feature_set"], unit["imbalance"], unit["learner"]) / "search.json"
        if not path.exists():
            continue
        search = read_json(path)
        for candidate in search["candidates"]:
            rows.append({
                "run_profile": unit["run_profile"], "stage": unit.get("stage"), "fold_tag": unit["fold_tag"],
                "feature_set": unit["feature_set"], "imbalance": unit["imbalance"], "learner": unit["learner"],
                "candidate_index": candidate["candidate_index"],
                "selected": candidate["candidate_index"] == search["selected_index"],
                "mean_inner_pr_auc": candidate["mean_primary"], "sd_inner_pr_auc": candidate["std_primary"],
                "inner_fold_pr_auc": json.dumps(candidate["fold_primary"]),
                "mean_inner_mcc_at_0.5": candidate["mean_mcc_at_0.5"],
                "fit_predict_seconds": candidate["fit_predict_seconds"], "error": candidate["error"],
                "params": json.dumps(candidate["params"], sort_keys=True),
            })
    return pd.DataFrame(rows)


def resampling_table(units: list[dict[str, Any]]) -> pd.DataFrame:
    """Class counts before/after resampling for every training partition of every single-learner unit."""
    rows = []
    for unit in units:
        if unit["learner"] == STACKING:
            continue
        entries = [("outer", unit.get("outer_resampling"))] + [
            (info.get("scope", f"inner{i + 1}"), info) for i, info in enumerate(unit.get("inner_resampling") or [])]
        for scope, info in entries:
            if not info:
                continue
            rows.append({
                "run_profile": unit["run_profile"], "fold_tag": unit["fold_tag"], "feature_set": unit["feature_set"],
                "imbalance": unit["imbalance"], "learner": unit["learner"], "training_partition": scope,
                "seed": info.get("seed"),
                "negatives_before": info["before"]["n_negative"], "positives_before": info["before"]["n_positive"],
                "negatives_after": info["after"]["n_negative"], "positives_after": info["after"]["n_positive"],
                "rows_added": info.get("n_rows_added"), "rows_removed": info.get("n_rows_removed"),
                "seconds": info.get("seconds"), "evaluation_partition_resampled": False,
            })
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    # The resampled partition is shared by all learners of a cell: keep one row per partition.
    return frame.drop_duplicates(subset=["fold_tag", "feature_set", "imbalance", "training_partition"]).drop(
        columns=["learner"]).reset_index(drop=True)


# --------------------------------------------------------------------------- statistics

def _matched(per_fold: pd.DataFrame, config: tuple[str, str, str], metric: str, fold_tags: list[str]
             ) -> tuple[list[float | None], float] | None:
    """Metric values of one configuration in the fixed outer-fold order (``None`` if any fold is missing)."""
    subset = per_fold[(per_fold["feature_set"] == config[0]) & (per_fold["imbalance"] == config[1])
                      & (per_fold["learner"] == config[2])].set_index("fold_tag")
    if not all(tag in subset.index for tag in fold_tags):
        return None
    ordered = subset.loc[fold_tags]
    values = [None if pd.isna(v) else float(v) for v in ordered[metric]]
    ratio = float((ordered["n_outer_test_rows"] / ordered["n_outer_train_rows"]).mean())
    return values, ratio


def _label(config: tuple[str, str, str]) -> str:
    """``learner / imbalance / feature_set`` label of a configuration."""
    return f"{config[2]} / {config[1]} / {config[0]}"


def statistical_comparisons(per_fold: pd.DataFrame, cfg: Config, fold_tags: list[str],
                            selection: dict[str, Any]) -> pd.DataFrame:
    """All pairwise comparisons, organised in four families, with BH-adjusted decisions.

    Families (each adjusted separately; scope set by ``statistics.bh_scope``):
      RQ1_graph_vs_conventional  graph-augmented (A) vs conventional (B), per learner x imbalance
      RQ1_family_ablation        full graph set (A) vs graph set without one family (B)
      RQ2_imbalance              strategy A vs strategy B, per learner x feature set
      RQ3_learners               learner A vs learner B, per imbalance x feature set
    Only configurations with all outer folds complete enter a comparison.
    """
    metrics = list(cfg.get("statistics.metrics"))
    alpha = float(cfg.get("statistics.alpha"))
    scope = str(cfg.get("statistics.bh_scope"))
    n_boot = int(cfg.get("evaluation.bootstrap_resamples"))
    level = float(cfg.get("evaluation.ci_level"))
    seed = int(cfg.get("seeds.bootstrap_seed"))
    learners, strategies = cfg.learners, cfg.imbalance_strategies
    families: dict[str, list[tuple[str, tuple[str, str, str], tuple[str, str, str]]]] = {
        "RQ1_graph_vs_conventional": [], "RQ1_family_ablation": [], "RQ2_imbalance": [], "RQ3_learners": []}
    for learner in learners:
        for imbalance in strategies:
            families["RQ1_graph_vs_conventional"].append((
                f"{learner}|{imbalance}", (FEATURE_SET_GRAPH, imbalance, learner),
                (FEATURE_SET_CONVENTIONAL, imbalance, learner)))
    reference = selection.get("ablation_reference")
    if reference:
        for family in GRAPH_FAMILIES:
            families["RQ1_family_ablation"].append((
                family, (FEATURE_SET_GRAPH, reference["imbalance"], reference["learner"]),
                (ablation_feature_set(family), reference["imbalance"], reference["learner"])))
    for feature_set in cfg.main_feature_sets:
        for learner in learners:
            for a, b in combinations(strategies, 2):
                families["RQ2_imbalance"].append((f"{learner}|{feature_set}", (feature_set, a, learner),
                                                  (feature_set, b, learner)))
        for imbalance in strategies:
            for a, b in combinations(learners, 2):
                families["RQ3_learners"].append((f"{imbalance}|{feature_set}", (feature_set, imbalance, a),
                                                 (feature_set, imbalance, b)))
    output: list[dict[str, Any]] = []
    for family, comparisons in families.items():
        rows: list[dict[str, Any]] = []
        for context, config_a, config_b in comparisons:
            for metric in metrics:
                a = _matched(per_fold, config_a, metric, fold_tags)
                b = _matched(per_fold, config_b, metric, fold_tags)
                if a is None or b is None:
                    continue
                result = compare_pair(a[0], b[0], a[1], n_boot, derive_seed(seed, family, context, metric,
                                                                            _label(config_a), _label(config_b)), level)
                rows.append({"run_profile": cfg.profile, "family": family, "context": context,
                             "config_a": _label(config_a), "config_b": _label(config_b), "metric": metric,
                             "is_primary_metric": metric == cfg.get("statistics.primary_metric"),
                             "test_train_ratio": a[1], **result})
        if rows:
            output.extend(adjust_family(rows, alpha, scope))
    return pd.DataFrame(output)


# --------------------------------------------------------------------------- research-question tables

def rq_tables(per_fold: pd.DataFrame, summary: pd.DataFrame, stats: pd.DataFrame, cfg: Config,
              selection: dict[str, Any], fold_tags: list[str]) -> dict[str, pd.DataFrame]:
    tables: dict[str, pd.DataFrame] = {}
    main = summary[summary["stage"].isin(["main", "stacking"])] if len(summary) else summary
    primary = "pr_auc_ap"

    def stat_rows(family: str, metric: str) -> pd.DataFrame:
        if stats.empty:
            return stats
        return stats[(stats["family"] == family) & (stats["metric"] == metric)]

    # RQ1a - graph vs conventional
    rows = []
    for learner in cfg.learners:
        for imbalance in cfg.imbalance_strategies:
            row: dict[str, Any] = {"learner": learner, "imbalance": imbalance}
            for feature_set in cfg.main_feature_sets:
                match = main[(main["learner"] == learner) & (main["imbalance"] == imbalance)
                             & (main["feature_set"] == feature_set)] if len(main) else main
                for metric in ("pr_auc_ap", "mcc", "f2"):
                    row[f"{metric}_{feature_set}"] = match[f"{metric}_mean"].iloc[0] if len(match) else None
            for metric in ("pr_auc_ap", "mcc", "f2"):
                test = stat_rows("RQ1_graph_vs_conventional", metric)
                test = test[test["context"] == f"{learner}|{imbalance}"] if len(test) else test
                if len(test):
                    record = test.iloc[0]
                    row[f"{metric}_difference_graph_minus_conventional"] = record["mean_difference"]
                    row[f"{metric}_ci_low"], row[f"{metric}_ci_high"] = record["ci_low"], record["ci_high"]
                    row[f"{metric}_nb_p_adjusted"] = record["nb_p_adjusted"]
                    row[f"{metric}_wilcoxon_p_adjusted"] = record["wilcoxon_p_adjusted"]
                    row[f"{metric}_decision"] = {"A_superior": "graph_superior", "B_superior": "conventional_superior"
                                                 }.get(record["decision"], record["decision"])
            rows.append(row)
    tables["rq1_graph_vs_conventional"] = pd.DataFrame(rows)

    # RQ1b - per-family ablation (inner deltas = ablation decision evidence; outer deltas = final evaluation)
    reference = selection.get("ablation_reference")
    rows = []
    if reference and len(per_fold):
        full = per_fold[(per_fold["feature_set"] == FEATURE_SET_GRAPH) & (per_fold["imbalance"] == reference["imbalance"])
                        & (per_fold["learner"] == reference["learner"])].set_index("fold_tag")
        for family in GRAPH_FAMILIES:
            ablated = per_fold[(per_fold["feature_set"] == ablation_feature_set(family))
                               & (per_fold["imbalance"] == reference["imbalance"])
                               & (per_fold["learner"] == reference["learner"])].set_index("fold_tag")
            common = [tag for tag in fold_tags if tag in full.index and tag in ablated.index]
            row = {"graph_family": family, "learner": reference["learner"], "imbalance": reference["imbalance"],
                   "n_matched_folds": len(common), "all_folds_complete": len(common) == len(fold_tags)}
            for metric, column in (("pr_auc", "inner_mean_pr_auc"), ("f2", "inner_mean_f2"), ("mcc", "inner_mean_mcc")):
                if common:
                    delta = (full.loc[common, column].astype(float) - ablated.loc[common, column].astype(float))
                    row[f"inner_delta_{metric}_full_minus_ablated"] = float(delta.mean()) if delta.notna().all() else None
                else:
                    row[f"inner_delta_{metric}_full_minus_ablated"] = None
            for metric in ("pr_auc_ap", "f2", "mcc"):
                test = stat_rows("RQ1_family_ablation", metric)
                test = test[test["context"] == family] if len(test) else test
                if len(test):
                    record = test.iloc[0]
                    row[f"outer_delta_{metric}_full_minus_ablated"] = record["mean_difference"]
                    row[f"outer_{metric}_ci_low"], row[f"outer_{metric}_ci_high"] = record["ci_low"], record["ci_high"]
                    row[f"outer_{metric}_nb_p_adjusted"] = record["nb_p_adjusted"]
                    row[f"outer_{metric}_wilcoxon_p_adjusted"] = record["wilcoxon_p_adjusted"]
                    row[f"outer_{metric}_decision"] = {
                        "A_superior": "family_contributes", "B_superior": "family_harms"}.get(record["decision"], record["decision"])
            rows.append(row)
    tables["rq1_family_ablation"] = pd.DataFrame(rows)

    # RQ2 - imbalance strategies (recall, precision, F2, PR-AUC, MCC)
    columns = ["feature_set", "learner", "imbalance", "all_folds_complete", "n_outer_folds_complete"]
    for metric in ("recall", "precision", "f2", "pr_auc_ap", "mcc"):
        columns += [f"{metric}_mean", f"{metric}_sd", f"{metric}_ci_low", f"{metric}_ci_high"]
    tables["rq2_imbalance"] = main[columns].copy() if len(main) else pd.DataFrame(columns=columns)

    # RQ3 - learners and whether graph features alter their ranking
    rows = []
    if len(main):
        for imbalance in cfg.imbalance_strategies:
            ranks = {}
            for feature_set in cfg.main_feature_sets:
                part = main[(main["imbalance"] == imbalance) & (main["feature_set"] == feature_set)
                            & main["all_folds_complete"]]
                ranks[feature_set] = part.set_index("learner")[f"{primary}_mean"].rank(ascending=False, method="min")
            for learner in cfg.learners:
                row = {"imbalance": imbalance, "learner": learner}
                for feature_set in cfg.main_feature_sets:
                    part = main[(main["imbalance"] == imbalance) & (main["feature_set"] == feature_set)
                                & (main["learner"] == learner)]
                    row[f"pr_auc_mean_{feature_set}"] = part[f"{primary}_mean"].iloc[0] if len(part) else None
                    row[f"pr_auc_sd_{feature_set}"] = part[f"{primary}_sd"].iloc[0] if len(part) else None
                    row[f"mcc_mean_{feature_set}"] = part["mcc_mean"].iloc[0] if len(part) else None
                    rank = ranks[feature_set].get(learner)
                    row[f"rank_{feature_set}"] = None if rank is None or pd.isna(rank) else int(rank)
                if row["rank_conventional"] is not None and row["rank_graph"] is not None:
                    row["rank_change_with_graph"] = row["rank_graph"] - row["rank_conventional"]
                rows.append(row)
    tables["rq3_learner_ranking"] = pd.DataFrame(rows)
    return tables


# --------------------------------------------------------------------------- plots

def make_plots(per_fold: pd.DataFrame, summary: pd.DataFrame, tables: dict[str, pd.DataFrame], cfg: Config,
               out_dir: Path) -> list[str]:
    """Dissertation-quality figures (PNG, 300 dpi)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    out_dir.mkdir(parents=True, exist_ok=True)
    banner = "SMOKE TEST - NOT A RESEARCH RESULT\n" if cfg.is_smoke else ""
    created: list[str] = []
    main = per_fold[per_fold["stage"].isin(["main", "stacking"])].copy() if len(per_fold) else per_fold
    if main.empty:
        return created
    sns.set_theme(style="whitegrid", context="paper")
    main["Learner"] = main["learner"].map(lambda name: LEARNER_LABELS.get(name, name).split(" (")[0])
    main["Imbalance"] = main["imbalance"].map(lambda name: STRATEGY_LABELS.get(name, name))
    main["Feature set"] = main["feature_set"].map({"conventional": "Conventional", "graph": "Graph-augmented"})

    for metric, label in (("pr_auc_ap", "PR-AUC (average precision)"), ("mcc", "MCC"), ("f2", "F2-score")):
        data = main.dropna(subset=[metric])
        if data.empty:
            continue
        grid = sns.catplot(data=data, x="Learner", y=metric, hue="Imbalance", col="Feature set", kind="bar",
                           errorbar="sd", height=4.2, aspect=1.5, palette="deep")
        grid.set_axis_labels("", f"{label} - mean over outer folds (error bar: SD)")
        grid.set_xticklabels(rotation=25, ha="right")
        grid.figure.suptitle(f"{banner}{label} by learner, imbalance strategy and feature set", y=1.04, fontsize=10)
        path = out_dir / f"{metric}_by_configuration.png"
        grid.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(grid.figure)
        created.append(path.name)

    data = main.dropna(subset=["pr_auc_ap"])
    if not data.empty:
        grid = sns.catplot(data=data, x="Learner", y="pr_auc_ap", hue="Feature set", col="Imbalance", col_wrap=2,
                           kind="box", height=3.6, aspect=1.5, palette="Set2")
        grid.set_axis_labels("", "PR-AUC per outer fold")
        grid.set_xticklabels(rotation=25, ha="right")
        grid.figure.suptitle(f"{banner}Per-fold PR-AUC distribution (matched outer folds)", y=1.03, fontsize=10)
        path = out_dir / "per_fold_pr_auc_distribution.png"
        grid.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(grid.figure)
        created.append(path.name)

    rq1 = tables.get("rq1_graph_vs_conventional", pd.DataFrame())
    column = "pr_auc_ap_difference_graph_minus_conventional"
    if len(rq1) and column in rq1 and rq1[column].notna().any():
        data = rq1.dropna(subset=[column]).copy()
        data["label"] = data["learner"].map(lambda n: LEARNER_LABELS.get(n, n).split(" (")[0]) + " / " + data["imbalance"]
        fig, ax = plt.subplots(figsize=(7.5, max(3.5, 0.3 * len(data))))
        errors = np.vstack([data[column] - data["pr_auc_ap_ci_low"], data["pr_auc_ap_ci_high"] - data[column]])
        ax.errorbar(data[column], data["label"], xerr=np.abs(errors), fmt="o", color="#1f4e79", ecolor="#7f7f7f", capsize=3)
        ax.axvline(0.0, color="black", linewidth=0.8)
        ax.set_xlabel("PR-AUC difference: graph-augmented minus conventional (95% bootstrap CI)")
        ax.set_title(f"{banner}Effect of graph features on PR-AUC (matched outer folds)", fontsize=10)
        fig.tight_layout()
        path = out_dir / "graph_vs_conventional_pr_auc_difference.png"
        fig.savefig(path, dpi=300)
        plt.close(fig)
        created.append(path.name)

    ablation = tables.get("rq1_family_ablation", pd.DataFrame())
    column = "outer_delta_pr_auc_ap_full_minus_ablated"
    if len(ablation) and column in ablation and ablation[column].notna().any():
        data = ablation.dropna(subset=[column])
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
        for ax, metric, label in zip(axes, ("pr_auc_ap", "f2", "mcc"), ("PR-AUC", "F2", "MCC")):
            delta = data[f"outer_delta_{metric}_full_minus_ablated"]
            errors = np.vstack([delta - data[f"outer_{metric}_ci_low"], data[f"outer_{metric}_ci_high"] - delta])
            ax.errorbar(delta, data["graph_family"], xerr=np.abs(errors.astype(float)), fmt="s", color="#7b3294",
                        ecolor="#7f7f7f", capsize=3)
            ax.axvline(0.0, color="black", linewidth=0.8)
            ax.set_xlabel(f"{label}: full minus ablated")
        fig.suptitle(f"{banner}Leave-one-graph-family-out contribution on the outer folds (95% bootstrap CI)", fontsize=10)
        fig.tight_layout()
        path = out_dir / "graph_family_ablation.png"
        fig.savefig(path, dpi=300)
        plt.close(fig)
        created.append(path.name)

    runtime = main.groupby(["Learner", "Imbalance"], sort=False)[["search_seconds", "final_fit_seconds"]].mean().reset_index()
    runtime["total_minutes"] = (runtime["search_seconds"] + runtime["final_fit_seconds"]) / 60.0
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(data=runtime, x="Learner", y="total_minutes", hue="Imbalance", ax=ax, palette="deep")
    ax.set_ylabel("Mean minutes per outer fold (search + final fit)")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=25)
    ax.set_title(f"{banner}Compute time per unit", fontsize=10)
    fig.tight_layout()
    path = out_dir / "runtime_by_learner.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    created.append(path.name)
    return created


# --------------------------------------------------------------------------- markdown helpers

def _cell(value: Any, digits: int = 4) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "-"
    if isinstance(value, (bool, np.bool_)):
        return "yes" if value else "no"
    if isinstance(value, (float, np.floating)):
        return f"{value:.{digits}f}" if abs(value) >= 10 ** (-digits) or value == 0 else f"{value:.2e}"
    return str(value).replace("|", "/")  # a literal pipe would break the Markdown table


def markdown_table(frame: pd.DataFrame, columns: list[str] | None = None, headers: list[str] | None = None,
                   digits: int = 4, max_rows: int | None = None) -> str:
    if frame is None or frame.empty:
        return "_No data available._"
    requested = columns or list(frame.columns)
    titles = headers if headers and len(headers) == len(requested) else requested
    # Columns that do not exist yet (e.g. test results of an incomplete run) are dropped together with their header.
    kept = [(column, title) for column, title in zip(requested, titles) if column in frame.columns]
    columns, headers = [c for c, _ in kept], [t for _, t in kept]
    shown = frame if max_rows is None else frame.head(max_rows)
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(columns)) + "|"]
    for record in shown[columns].itertuples(index=False):
        lines.append("| " + " | ".join(_cell(None if (not isinstance(v, (list, dict, str)) and pd.isna(v)) else v, digits)
                                       for v in record) + " |")
    if max_rows is not None and len(frame) > max_rows:
        lines.append(f"\n_{len(frame) - max_rows} further rows are in the CSV file._")
    return "\n".join(lines)


def _mean_sd(summary_row: pd.Series, metric: str) -> str:
    mean, sd = summary_row.get(f"{metric}_mean"), summary_row.get(f"{metric}_sd")
    if mean is None or pd.isna(mean):
        return "-"
    return f"{mean:.4f} +/- {sd:.4f}" if sd is not None and not pd.isna(sd) else f"{mean:.4f}"


def _decision_counts(stats: pd.DataFrame, family: str, metric: str) -> dict[str, int]:
    if stats.empty:
        return {}
    part = stats[(stats["family"] == family) & (stats["metric"] == metric)]
    return {str(k): int(v) for k, v in part["decision"].value_counts().items()}


# --------------------------------------------------------------------------- report

#: Design values fixed by the proposal (sections 7.1, 7.5, 7.9); anything else is reported as a deviation.
PROPOSAL_DESIGN = {"cv.outer_splits": 5, "cv.outer_repeats": 3, "cv.inner_splits": 3, "search.n_iter": 30,
                   "graph.betweenness.k_pivots": 1000}


def design_deviations(cfg: Config, exp: Experiment) -> list[str]:
    """Human-readable list of the ways the configured design departs from the proposal's fixed design."""
    deviations = []
    if exp.sample_info["active"]:
        deviations.append(f"stratified {100 * exp.sample_info['fraction']:g}% row sample "
                          f"(graph scope {exp.sample_info['graph_scope']})")
    for key, expected in PROPOSAL_DESIGN.items():
        if cfg.get(key) != expected:
            deviations.append(f"{key} = {cfg.get(key)} (proposal: {expected})")
    if sorted(cfg.learners) != sorted(["logistic_regression", "decision_tree", "random_forest", "xgboost",
                                       "lightgbm", "catboost", "stacking"]):
        deviations.append(f"learners = {cfg.learners}")
    if sorted(cfg.imbalance_strategies) != sorted(["none", "smote", "adasyn", "smote_enn"]):
        deviations.append(f"imbalance strategies = {cfg.imbalance_strategies}")
    if bool(cfg.get("contingency.restrict_stacking_to_best_imbalance")):
        deviations.append("stacking restricted to the best imbalance strategy (proposal 9.2 contingency)")
    return deviations


def generate_report(exp: Experiment, stacking_strategies: list[str] | None = None) -> dict[str, Any]:
    """Regenerate every table, statistic, plot and the Markdown report from saved checkpoints."""
    cfg = exp.cfg
    results = cfg.results_dir
    if stacking_strategies is None and cfg.stacking_enabled:
        stacking_strategies, _ = stacking_imbalance_strategies(exp)
    selection = select_configurations(exp, completion_table(exp, None, stacking_strategies))
    table = completion_table(exp, selection, stacking_strategies)
    units = load_complete_units(exp, table)
    fold_tags = [outer.tag for outer in exp.outer_folds]
    n_outer = len(fold_tags)

    per_fold = pd.DataFrame([flatten_unit(unit) for unit in units])
    metrics_dir, stats_dir, report_dir = results / "metrics", results / "statistics", results / "report"
    atomic_write_csv(metrics_dir / "completion_status.csv", table)
    if per_fold.empty:
        summary = pd.DataFrame()
        stats = pd.DataFrame()
        tables: dict[str, pd.DataFrame] = {}
    else:
        per_fold = per_fold.sort_values(["stage", "feature_set", "imbalance", "learner", "repeat", "fold"]).reset_index(drop=True)
        summary = summarise(per_fold, n_outer, int(cfg.get("evaluation.bootstrap_resamples")),
                            int(cfg.get("seeds.bootstrap_seed")), float(cfg.get("evaluation.ci_level")))
        stats = statistical_comparisons(per_fold, cfg, fold_tags, selection)
        tables = rq_tables(per_fold, summary, stats, cfg, selection, fold_tags)
        atomic_write_csv(metrics_dir / "per_fold_metrics.csv", per_fold)
        atomic_write_csv(metrics_dir / "summary_metrics.csv", summary)
        atomic_write_csv(metrics_dir / "hyperparameter_search_candidates.csv", candidate_table(exp, units))
        atomic_write_csv(metrics_dir / "selected_hyperparameters.csv", per_fold[[
            "run_profile", "stage", "fold_tag", "feature_set", "imbalance", "learner", "inner_mean_pr_auc",
            "threshold", "threshold_policy", "selected_params"]])
        atomic_write_csv(metrics_dir / "resampling_log.csv", resampling_table(units))
        atomic_write_csv(stats_dir / "pairwise_comparisons.csv", stats)
        for name, frame in tables.items():
            atomic_write_csv(report_dir / "tables" / f"{name}.csv", frame)
    figures = make_plots(per_fold, summary, tables, cfg, report_dir / "figures") if not per_fold.empty else []

    counts = table["state"].value_counts().to_dict()
    n_expected = int(len(table))
    n_complete = int(counts.get("complete", 0))
    all_complete = n_expected > 0 and n_complete == n_expected
    explanation = _load_explanations(results)
    official = bool(cfg.profile == "research" and all_complete and selection["status"] == "complete"
                    and (not bool(cfg.get("explainability.enabled")) or "selected" in explanation))
    status = {
        "run_profile": cfg.profile, "generated_at": utc_now(), "official_research_result": official,
        "design_deviations": design_deviations(cfg, exp),
        "progress": progress_estimate(exp, table),
        "n_units_expected": n_expected, "unit_states": {str(k): int(v) for k, v in counts.items()},
        "selection_status": selection["status"], "explanations_available": sorted(explanation),
        "by_stage": {stage: {str(k): int(v) for k, v in group["state"].value_counts().items()}
                     for stage, group in table.groupby("stage")},
    }
    atomic_write_json(report_dir / "report_status.json", status)
    text = _render(cfg, exp, table, per_fold, summary, stats, tables, selection, explanation, status, figures)
    atomic_write_text(report_dir / "report.md", text)
    log.info("Report written to %s (%d/%d units complete; official=%s)", report_dir / "report.md", n_complete,
             n_expected, official)
    return status


def _load_explanations(results: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for role in ("selected", "counterpart"):
        path = results / "explanations" / role / "explanation_summary.json"
        if path.exists():
            out[role] = read_json(path)
    comparison = results / "explanations" / "graph_vs_conventional_summary.json"
    if comparison.exists():
        out["comparison"] = read_json(comparison)
    return out


def _render(cfg: Config, exp: Experiment, table: pd.DataFrame, per_fold: pd.DataFrame, summary: pd.DataFrame,
            stats: pd.DataFrame, tables: dict[str, pd.DataFrame], selection: dict[str, Any],
            explanation: dict[str, Any], status: dict[str, Any], figures: list[str]) -> str:
    lines: list[str] = []
    add = lines.append
    add("# Explainable Ensemble Learning Framework for AML Detection - Experiment Report")
    add("")
    if cfg.is_smoke:
        add("> ## SMOKE TEST - NOT A RESEARCH RESULT")
        add("> This report was produced with the smoke-test configuration on a small SYNTHETIC fixture with reduced "
            "folds, search iterations and sample sizes. It verifies that the software runs end-to-end. "
            "**None of the numbers below may be reported in the dissertation.**")
    elif status["official_research_result"] and status["design_deviations"]:
        add("> **Status: COMPLETE run of a REDUCED design.** All expected units finished with valid checkpoints, "
            "but the design deviates from the proposal: " + "; ".join(status["design_deviations"]) + ". "
            "State these deviations wherever the results are reported.")
    elif status["official_research_result"]:
        add("> **Status: COMPLETE full-research run.** All expected units finished with valid checkpoints.")
    else:
        add("> ## INCOMPLETE RUN - NOT AN OFFICIAL RESULT")
        add("> Not every expected unit is complete (see section 2). Tables below cover completed units only; "
            "configurations with missing outer folds are excluded from statistical comparisons and no "
            "research conclusion may be drawn from this report yet.")
    add("")
    add(f"- Run profile: `{cfg.profile}` - {cfg.get('run.label')}")
    add(f"- Generated: {status['generated_at']}")
    add(f"- Configuration: `{cfg.config_path.name}`; dataset hash `{exp.dataset_hash[:16]}...`; "
        f"splits digest `{exp.splits_digest}`")
    add(f"- Model population: {len(exp.y):,} transactions, {int(exp.y.sum()):,} laundering "
        f"({100 * float(exp.y.mean()):.6f}%)")
    if exp.sample_info["active"]:
        info = exp.sample_info
        add(f"- **DEVIATION FROM THE PROPOSAL - row sampling:** the model population is a stratified "
            f"{100 * info['fraction']:g}% random sample (seed {info['seed']}) of the {info['n_rows_full_population']:,} "
            f"transactions ({info['n_laundering_full_population']:,} laundering) in HI-Small; graph scope "
            f"`{info['graph_scope']}`. See docs/methodology_decisions.md, D-31.")
    add(f"- Outer evaluations: {cfg.get('cv.outer_splits')}-fold x {cfg.get('cv.outer_repeats')} repeats = "
        f"{len(exp.outer_folds)}; inner folds: {cfg.get('cv.inner_splits')}; search iterations: {cfg.get('search.n_iter')}")
    add(f"- Graph feature policy for inner folds: `{cfg.get('graph.inner_fold_policy')}` (see docs/methodology_decisions.md, D-01)")
    add("")

    add("## 1. How to read this report")
    add("")
    add("- PR-AUC is average precision (`pr_auc_ap`), the primary metric; `pr_auc_trapz` is reported in the CSV files only.")
    add(f"- Precision, recall, F1, F2 and MCC use an operating threshold chosen from pooled inner out-of-fold "
        f"predictions (policy `{cfg.get('evaluation.threshold_policy')}`) and frozen before the outer test fold is scored.")
    add("- Mean +/- SD are over the outer evaluations, which are correlated, matched observations of one dataset.")
    add("- Pairwise decisions require BOTH the Nadeau-Bengio corrected paired t-test and the Wilcoxon signed-rank test "
        f"to reach the Benjamini-Hochberg adjusted threshold (alpha = {cfg.get('statistics.alpha')}); otherwise "
        "`inconclusive` or `no_significant_difference`.")
    add("")

    add("## 2. Experiment completion")
    add("")
    stage_rows = [{"stage": stage, **{state: values.get(state, 0) for state in ("complete", "failed", "stale", "missing")},
                   "expected": sum(values.values())} for stage, values in status["by_stage"].items()]
    add(markdown_table(pd.DataFrame(stage_rows)))
    progress = status["progress"]
    add("")
    add(f"Compute time of completed units: {progress['compute_hours_done']} h."
        + (f" Rough estimate for the listed remaining units: ~{progress['estimated_hours_remaining']} h"
           + (f" (+{progress['n_without_estimate']} units without a comparable timing)"
              if progress["n_without_estimate"] else "") + "." if progress["n_remaining"] else ""))
    failed = table[table["state"] == "failed"]
    if len(failed):
        add("")
        add(f"**{len(failed)} unit(s) FAILED** (not counted as complete; listed in `metrics/completion_status.csv`):")
        add("")
        add(markdown_table(failed, ["fold_tag", "feature_set", "imbalance", "learner", "error"], max_rows=20))
    add("")

    main = summary[summary["stage"].isin(["main", "stacking"])] if len(summary) else summary
    add("## 3. RQ1 - Graph-based transaction features")
    add("")
    add("### 3.1 Conventional vs graph-augmented features (matched outer folds)")
    add("")
    rq1 = tables.get("rq1_graph_vs_conventional", pd.DataFrame())
    add(markdown_table(rq1, ["learner", "imbalance", "pr_auc_ap_conventional", "pr_auc_ap_graph",
                             "pr_auc_ap_difference_graph_minus_conventional", "pr_auc_ap_ci_low", "pr_auc_ap_ci_high",
                             "pr_auc_ap_nb_p_adjusted", "pr_auc_ap_wilcoxon_p_adjusted", "pr_auc_ap_decision"],
                       ["Learner", "Imbalance", "PR-AUC conv.", "PR-AUC graph", "Diff.", "CI low", "CI high",
                        "NB p (BH)", "Wilcoxon p (BH)", "Decision"]))
    add("")
    counts = _decision_counts(stats, "RQ1_graph_vs_conventional", "pr_auc_ap")
    if counts:
        add(f"Decision counts on PR-AUC over the learner x imbalance cells (A = graph-augmented, B = conventional): `{counts}`.")
        add("")
    add("### 3.2 Marginal contribution of each graph-feature family (leave-one-family-out)")
    add("")
    reference = selection.get("ablation_reference")
    if reference:
        add(f"Reference configuration (strongest graph-augmented learner x imbalance by inner-CV PR-AUC): "
            f"**{reference['learner']} / {reference['imbalance']}**. "
            f"{'Ablated models were re-tuned.' if cfg.get('ablation.retune') else 'Ablated models were re-fit with the hyperparameters selected for the full graph set.'}")
        add("")
    ablation = tables.get("rq1_family_ablation", pd.DataFrame())
    add(markdown_table(ablation, ["graph_family", "n_matched_folds", "inner_delta_pr_auc_full_minus_ablated",
                                  "inner_delta_f2_full_minus_ablated", "inner_delta_mcc_full_minus_ablated",
                                  "outer_delta_pr_auc_ap_full_minus_ablated", "outer_delta_f2_full_minus_ablated",
                                  "outer_delta_mcc_full_minus_ablated", "outer_pr_auc_ap_decision"],
                       ["Family removed", "Folds", "Inner dPR-AUC", "Inner dF2", "Inner dMCC", "Outer dPR-AUC",
                        "Outer dF2", "Outer dMCC", "Outer PR-AUC decision"]))
    add("")
    add("Deltas are *full minus ablated*: a positive value means the family adds discriminative signal beyond the "
        "other five. Inner deltas are the inner-validation evidence; outer deltas are the single final evaluation.")
    add("")

    add("## 4. RQ2 - Class-imbalance strategies")
    add("")
    if len(main):
        rows = []
        for record in main.sort_values(["feature_set", "learner", "imbalance"]).itertuples(index=False):
            series = pd.Series(record._asdict())
            rows.append({"Feature set": series["feature_set"], "Learner": series["learner"],
                         "Imbalance": series["imbalance"], "Folds": series["n_outer_folds_complete"],
                         "Recall": _mean_sd(series, "recall"), "Precision": _mean_sd(series, "precision"),
                         "F2": _mean_sd(series, "f2"), "PR-AUC": _mean_sd(series, "pr_auc_ap"),
                         "MCC": _mean_sd(series, "mcc")})
        add(markdown_table(pd.DataFrame(rows)))
    else:
        add("_No completed units._")
    add("")
    counts = _decision_counts(stats, "RQ2_imbalance", "pr_auc_ap")
    if counts:
        add(f"Pairwise strategy comparisons on PR-AUC (within learner x feature set): `{counts}`. "
            "Full list: `statistics/pairwise_comparisons.csv`, family `RQ2_imbalance`.")
        add("")

    add("## 5. RQ3 - Learner comparison and the effect of graph features on the ranking")
    add("")
    ranking = tables.get("rq3_learner_ranking", pd.DataFrame())
    add(markdown_table(ranking, ["imbalance", "learner", "pr_auc_mean_conventional", "rank_conventional",
                                 "pr_auc_mean_graph", "rank_graph", "rank_change_with_graph", "mcc_mean_conventional",
                                 "mcc_mean_graph"],
                       ["Imbalance", "Learner", "PR-AUC conv.", "Rank conv.", "PR-AUC graph", "Rank graph",
                        "Rank change", "MCC conv.", "MCC graph"]))
    add("")
    if not stats.empty:
        stacking_rows = stats[(stats["family"] == "RQ3_learners") & (stats["metric"] == "pr_auc_ap")
                              & (stats["config_a"].str.startswith(STACKING) | stats["config_b"].str.startswith(STACKING))]
        baselines = stacking_rows[stacking_rows["config_a"].str.startswith(("logistic_regression", "decision_tree"))
                                  | stacking_rows["config_b"].str.startswith(("logistic_regression", "decision_tree"))]
        if len(baselines):
            # In the statistics file the baseline is configuration A; present it as "stacking minus baseline".
            shown = pd.DataFrame({
                "context": baselines["context"], "baseline": baselines["config_a"].str.split(" / ").str[0],
                "pr_auc_stacking": baselines["mean_b"], "pr_auc_baseline": baselines["mean_a"],
                "difference": -baselines["mean_difference"], "ci_low": -baselines["ci_high"],
                "ci_high": -baselines["ci_low"], "nb_p_adjusted": baselines["nb_p_adjusted"],
                "wilcoxon_p_adjusted": baselines["wilcoxon_p_adjusted"],
                "decision": baselines["decision"].map({"A_superior": "baseline_superior",
                                                       "B_superior": "stacking_superior"}).fillna(baselines["decision"])})
            add("Stacking ensemble vs the interpretable baselines (PR-AUC difference = stacking minus baseline):")
            add("")
            add(markdown_table(shown, headers=["Imbalance / feature set", "Baseline", "PR-AUC stacking",
                                               "PR-AUC baseline", "Diff.", "CI low", "CI high", "NB p (BH)",
                                               "Wilcoxon p (BH)", "Decision"]))
            add("")

    add("## 6. RQ4 - Explainability and explanation faithfulness")
    add("")
    chosen = selection.get("explained_model")
    if chosen:
        add(f"Explained model (selected by mean inner-CV PR-AUC = {chosen['mean_inner_pr_auc']:.4f}; selection status "
            f"`{selection['status']}`): **{chosen['learner']} / {chosen['imbalance']} / {chosen['feature_set']}**, "
            f"hyperparameters from {chosen['hyperparameters_from_fold']}, refitted on the complete dataset.")
        add("")
    if "selected" not in explanation:
        add("_No explanation results are available yet (run the `explain` stage after the main grid is complete)._")
    for role in ("selected", "counterpart"):
        if role not in explanation:
            continue
        info = explanation[role]
        model = info["explained_model"]
        add(f"### 6.{1 if role == 'selected' else 2} {role.capitalize()} model: {model['learner']} / "
            f"{model['imbalance']} / {model['feature_set']}")
        add("")
        shap_info = info["shap"]
        add(f"- SHAP explainer: {shap_info['explainer']} ({shap_info['variant']}); attributions decompose the "
            f"**{shap_info['output_space']}** output. Background: {shap_info['n_background_rows']} original rows.")
        for note in shap_info.get("notes", []):
            add(f"- Note: {note}")
        data = info["explanation_data"]
        add(f"- Explanation data (original, non-resampled): global aggregation set {data['n_global_aggregation']} rows; "
            f"faithfulness hold-out {data['n_faithfulness_holdout']} rows ({data['n_holdout_laundering']} laundering); "
            f"top-K = {data['top_k_positive']} highest-scoring predictions ({data['n_top_k_true_laundering']} truly laundering).")
        check = info["representation_check"]
        add(f"- Representation check (explained vectors are the model inputs): **{'passed' if check['consistent'] else 'FAILED'}** "
            f"(max prediction difference {check['max_abs_prediction_difference_on_explained_rows']:.2e}).")
        add(f"- Share of total mean |SHAP| carried by graph features: {shap_info['graph_feature_share_of_mean_abs_shap']:.4f}")
        add("")
        path = cfg.results_dir / "explanations" / role / "shap_global_importance.csv"
        if path.exists():
            add(markdown_table(pd.read_csv(path), ["rank", "feature", "mean_abs_shap", "share_of_total", "is_graph_feature"],
                               ["Rank", "Feature", "Mean abs. SHAP", "Share", "Graph feature"], max_rows=15, digits=5))
            add("")
        add("Faithfulness (reported independently of the classification metrics):")
        add("")
        rows = []
        labels = {
            "shap_additivity_abs_error": "SHAP local accuracy: abs(sum(phi) + base - f(x))",
            "shap_effect_spearman": "SHAP vs single-feature effect (Spearman)",
            "shap_deletion_drop_topk": "SHAP top-k deletion: output change",
            "shap_deletion_drop_random_mean": "random-k deletion: output change (SHAP space)",
            "lime_r2": "LIME surrogate R^2",
            "lime_local_abs_error": "LIME abs(surrogate - model) at the instance",
            "lime_effect_spearman": "LIME vs single-feature effect (Spearman)",
            "lime_stability_topk_jaccard": "LIME stability: top-k Jaccard over repeats",
            "lime_stability_spearman": "LIME stability: Spearman over repeats",
            "shap_stability_topk_jaccard": "SHAP stability: top-k Jaccard over background re-draws",
            "shap_stability_spearman": "SHAP stability: Spearman over background re-draws",
            "agreement_topk_jaccard": "SHAP-LIME top-k Jaccard",
            "agreement_abs_spearman": "SHAP-LIME absolute-attribution Spearman",
            "agreement_sign_on_shap_topk": "SHAP-LIME sign agreement on SHAP top-k",
        }
        for key, label in labels.items():
            row = {"Measure": label}
            for subset, title in (("representative_holdout", "Hold-out"), ("top_k_positive", "Top-K positives")):
                stats_entry = info["faithfulness"].get(subset, {}).get(key, {})
                row[f"{title} mean"] = stats_entry.get("mean")
                row[f"{title} median"] = stats_entry.get("median")
                row[f"{title} min"] = stats_entry.get("min")
            rows.append(row)
        add(markdown_table(pd.DataFrame(rows), digits=4))
        add("")
        for subset, title in (("representative_holdout", "hold-out"), ("top_k_positive", "top-K positives")):
            entry = info["faithfulness"].get(subset, {})
            for key, text in (("shap_deletion_topk_exceeds_random", "SHAP top-k deletion changes the output more than random-k"),
                              ("lime_deletion_topk_exceeds_random", "LIME top-k deletion changes the output more than random-k"),
                              ("agreement_top1_same_feature", "SHAP and LIME agree on the top-1 feature")):
                share = entry.get(key, {}).get("mean")
                if share is not None:
                    add(f"- {text} in {100 * share:.1f}% of {title} instances (n = {entry.get('n_instances')}).")
        add("")
        add("Limitations stated by the protocol: " + " ".join(f"({i + 1}) {t}" for i, t in enumerate(info["limitations"])))
        add("")
    if "comparison" in explanation:
        comparison = explanation["comparison"]
        add("### 6.3 How explanations change when graph features are added")
        add("")
        add(f"- Graph features carry {comparison['graph_feature_share_of_mean_abs_shap']:.4f} of total mean |SHAP| in the graph-augmented model.")
        add(f"- Share by family: `{ {k: round(v, 4) for k, v in comparison['share_by_graph_family'].items()} }`")
        add(f"- Graph features among the top-10: {comparison['n_graph_features_in_top10']}.")
        add(f"- Rank correlation (Spearman) of the shared conventional features between the two models: "
            f"{_cell(comparison['conventional_feature_rank_spearman'])}.")
        add(f"- Top-10, graph-augmented model: {', '.join(comparison['top10_graph_model'])}")
        add(f"- Top-10, conventional model: {', '.join(comparison['top10_conventional_model'])}")
        add("")
    add("Classification performance (sections 3-5) and explanation faithfulness (this section) are separate "
        "dimensions; where they point to different configurations both are reported and neither is collapsed into "
        "a single ranking.")
    add("")

    add("## 7. RQ5 - Integrated, reproducible framework")
    add("")
    add(f"- Units complete: {status['unit_states'].get('complete', 0)} of {status['n_units_expected']}; "
        f"failed: {status['unit_states'].get('failed', 0)}; stale: {status['unit_states'].get('stale', 0)}; "
        f"missing: {status['unit_states'].get('missing', 0)}.")
    add("- Every unit checkpoint is fingerprinted with the configuration, dataset hash and fold identity "
        "(`artifacts/.../checkpoints`); seeds, package versions and file hashes are in `run_manifest.json`.")
    add("- Leakage audit per outer fold: `artifacts/.../audit/*_leakage_audit.json`.")
    if len(main):
        top = main[main["all_folds_complete"]].sort_values("pr_auc_ap_mean", ascending=False).head(10)
        add("")
        add("Ten highest mean outer-fold PR-AUC configurations (descriptive ranking; see the pairwise tests for inference):")
        add("")
        rows = [{"Learner": r.learner, "Imbalance": r.imbalance, "Feature set": r.feature_set,
                 "PR-AUC": _mean_sd(pd.Series(r._asdict()), "pr_auc_ap"),
                 "PR-AUC 95% CI": f"[{_cell(r.pr_auc_ap_ci_low)}, {_cell(r.pr_auc_ap_ci_high)}]",
                 "MCC": _mean_sd(pd.Series(r._asdict()), "mcc"), "F2": _mean_sd(pd.Series(r._asdict()), "f2"),
                 "F1": _mean_sd(pd.Series(r._asdict()), "f1"), "ROC-AUC": _mean_sd(pd.Series(r._asdict()), "roc_auc")}
                for r in top.itertuples(index=False)]
        add(markdown_table(pd.DataFrame(rows)))
    add("")

    add("## 8. Runtime and memory")
    add("")
    if len(per_fold):
        runtime = (per_fold.groupby(["stage", "learner"], sort=False)
                   .agg(units=("learner", "size"), mean_search_minutes=("search_seconds", lambda s: s.mean() / 60),
                        mean_final_fit_minutes=("final_fit_seconds", lambda s: s.mean() / 60),
                        total_hours=("search_seconds", lambda s: s.sum() / 3600),
                        max_peak_rss_gb=("peak_rss_gb", "max")).reset_index())
        add(markdown_table(runtime, digits=3))
    add("")
    add("## 9. Files")
    add("")
    add("- `metrics/per_fold_metrics.csv`, `metrics/summary_metrics.csv` - per-fold and aggregated metrics")
    add("- `metrics/hyperparameter_search_candidates.csv`, `metrics/selected_hyperparameters.csv` - full search log")
    add("- `metrics/resampling_log.csv` - class counts before/after resampling (training partitions only)")
    add("- `metrics/completion_status.csv` - state of every expected unit")
    add("- `statistics/pairwise_comparisons.csv` - test statistics, raw and adjusted p-values, CIs, decisions")
    add("- `report/tables/*.csv` - research-question tables; `report/figures/*.png` - figures: " + ", ".join(figures))
    add("- `explanations/` - SHAP, LIME and faithfulness outputs; `models/selection.json` - model selection record")
    add("")
    return "\n".join(lines) + "\n"
