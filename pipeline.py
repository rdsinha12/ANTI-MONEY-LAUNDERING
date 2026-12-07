"""Stage orchestration: main grid, stacking, selection, ablation, explainability.

Stages (each is resumable and skips completed, fingerprint-valid units):

``main``      six individually tuned learners x four imbalance strategies x
              {conventional, graph} x 15 outer folds;
``stacking``  the stacking ensemble for the same cells, from stored predictions;
``selection`` strongest configuration from INNER-CV results only (explained
              model + ablation reference);
``ablation``  leave-one-graph-family-out re-fits of the strongest graph-augmented
              configuration, evaluated on the same outer folds;
``explain``   SHAP + LIME + faithfulness for the selected configuration;
``report``    tables, statistics, plots and the Markdown report.
"""

from __future__ import annotations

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
from aml_pipeline.nested_cv import BudgetExhausted, DependencyMissing, Experiment
from aml_pipeline.reproducibility import atomic_write_json, environment_snapshot, get_logger, read_json, utc_now

log = get_logger("pipeline")

STAGES = ("main", "stacking", "selection", "ablation", "explain", "report")


# --------------------------------------------------------------------------- unit bookkeeping

def unit_fingerprint(exp: Experiment, tag: str, feature_set: str, imbalance: str, learner: str,
                     fixed_from: str | None) -> str | None:
    """Expected fingerprint of a unit under the current configuration (``None`` if not yet determinable)."""
    try:
        if learner == STACKING:
            base_order = list(exp.cfg.get("stacking.base_learners"))
            base_fps = {b: exp.single_fingerprint(tag, feature_set, imbalance, b,
                                                  exp._reference_params(tag, fixed_from, imbalance, b))
                        for b in base_order}
            if any(v is None for v in base_fps.values()):
                return None
            return exp.stacking_fingerprint(tag, feature_set, imbalance, base_fps,
                                            exp._reference_params(tag, fixed_from, imbalance, STACKING))
        return exp.single_fingerprint(tag, feature_set, imbalance, learner,
                                      exp._reference_params(tag, fixed_from, imbalance, learner))
    except DependencyMissing:
        return None


def stacking_imbalance_strategies(exp: Experiment) -> tuple[list[str], dict[str, Any]]:
    """Imbalance strategies for which the stacking ensemble is run.

    All configured strategies by default.  With the explicit contingency
    ``contingency.restrict_stacking_to_best_imbalance`` (proposal 9.2) only the
    strategy with the highest mean inner-CV PR-AUC of the base learners is used;
    the decision uses inner results only and is recorded as a deviation.
    """
    cfg = exp.cfg
    strategies = cfg.imbalance_strategies
    if not bool(cfg.get("contingency.restrict_stacking_to_best_imbalance")):
        return strategies, {"contingency_active": False}
    base_order = list(cfg.get("stacking.base_learners"))
    means: dict[str, float] = {}
    for imbalance in strategies:
        values = []
        for outer in exp.outer_folds:
            for feature_set in cfg.main_feature_sets:
                for b in base_order:
                    fp = exp.single_fingerprint(outer.tag, feature_set, imbalance, b, None)
                    if exp.unit_state(outer.tag, feature_set, imbalance, b, fp) != "complete":
                        return [], {"contingency_active": True, "status": "waiting for base-learner units",
                                    "missing_example": f"{outer.tag}/{feature_set}/{imbalance}/{b}"}
                    values.append(exp.load_unit(outer.tag, feature_set, imbalance, b)["inner_mean_primary"])
        means[imbalance] = float(np.mean(values))
    best = max(strategies, key=lambda name: (means[name], -strategies.index(name)))
    info = {"contingency_active": True, "status": "decided", "selected_strategy": best,
            "mean_inner_pr_auc_of_base_learners": means,
            "basis": "mean inner-CV PR-AUC of the stacking base learners over all outer folds and both feature sets",
            "proposal_reference": "section 9.2 (shrinkage of model x imbalance matrix)"}
    atomic_write_json(cfg.results_dir / "deviations.json", {
        "run_profile": cfg.profile, "recorded_at": utc_now(),
        "deviations": [{"id": "contingency.restrict_stacking_to_best_imbalance", **info}]})
    return [best], info


def expected_units(exp: Experiment, selection: dict[str, Any] | None, stacking_strategies: list[str] | None = None
                   ) -> list[dict[str, Any]]:
    """Every unit the configured experiment consists of (main grid, stacking, ablation)."""
    cfg = exp.cfg
    units: list[dict[str, Any]] = []
    stacking_strategies = cfg.imbalance_strategies if stacking_strategies is None else stacking_strategies
    for outer in exp.outer_folds:
        for feature_set in cfg.main_feature_sets:
            for imbalance in cfg.imbalance_strategies:
                for learner in cfg.single_learners:
                    units.append({"stage": "main", "outer": outer, "feature_set": feature_set,
                                  "imbalance": imbalance, "learner": learner, "fixed_from": None})
                if cfg.stacking_enabled and imbalance in stacking_strategies:
                    units.append({"stage": "stacking", "outer": outer, "feature_set": feature_set,
                                  "imbalance": imbalance, "learner": STACKING, "fixed_from": None})
    reference = (selection or {}).get("ablation_reference")
    if bool(cfg.get("ablation.enabled")) and reference:
        fixed_from = None if bool(cfg.get("ablation.retune")) else FEATURE_SET_GRAPH
        learners = (list(cfg.get("stacking.base_learners")) + [STACKING]
                    if reference["learner"] == STACKING else [reference["learner"]])
        for outer in exp.outer_folds:
            for family in GRAPH_FAMILIES:
                for learner in learners:
                    units.append({"stage": "ablation", "outer": outer, "feature_set": ablation_feature_set(family),
                                  "imbalance": reference["imbalance"], "learner": learner, "fixed_from": fixed_from})
    return units


def completion_table(exp: Experiment, selection: dict[str, Any] | None,
                     stacking_strategies: list[str] | None = None) -> pd.DataFrame:
    """State (complete / failed / stale / missing) of every expected unit."""
    rows = []
    for unit in expected_units(exp, selection, stacking_strategies):
        outer = unit["outer"]
        fp = unit_fingerprint(exp, outer.tag, unit["feature_set"], unit["imbalance"], unit["learner"], unit["fixed_from"])
        state = exp.unit_state(outer.tag, unit["feature_set"], unit["imbalance"], unit["learner"], fp)
        error = None
        if state == "failed":
            error = (exp.load_unit(outer.tag, unit["feature_set"], unit["imbalance"], unit["learner"]) or {}).get("error")
        rows.append({"run_profile": exp.cfg.profile, "stage": unit["stage"], "repeat": outer.repeat, "fold": outer.fold,
                     "fold_tag": outer.tag, "feature_set": unit["feature_set"], "imbalance": unit["imbalance"],
                     "learner": unit["learner"], "state": state, "error": error})
    return pd.DataFrame(rows)


def load_complete_units(exp: Experiment, table: pd.DataFrame) -> list[dict[str, Any]]:
    """``unit.json`` records of all complete units listed in ``table`` (with their stage)."""
    records = []
    for row in table[table["state"] == "complete"].itertuples(index=False):
        unit = exp.load_unit(row.fold_tag, row.feature_set, row.imbalance, row.learner)
        if unit is not None:
            unit["stage"] = row.stage
            records.append(unit)
    return records


def _unit_seconds(unit: dict[str, Any]) -> float:
    timings = unit.get("timings", {})
    measured = float(timings.get("search_seconds", 0.0)) + float(timings.get("final_fit_seconds", 0.0))
    return max(measured, float(timings.get("unit_wall_seconds_this_invocation", 0.0)))


def progress_estimate(exp: Experiment, table: pd.DataFrame) -> dict[str, Any]:
    """Compute time spent so far and a rough estimate of the remaining time, from completed units.

    A remaining unit is estimated from completed units of the same learner, imbalance strategy and feature
    set; failing that, from the same learner with the factors used by the preflight (x2 for an oversampling
    strategy, x1.5 for the graph-augmented feature set). Units with no comparable completed unit are counted
    as ``n_without_estimate``. Rough planning figure only.
    """
    complete = table[table["state"] == "complete"]
    records = []
    for row in complete.itertuples(index=False):
        unit = exp.load_unit(row.fold_tag, row.feature_set, row.imbalance, row.learner)
        if unit is not None:
            graph_like = row.feature_set != "conventional"
            records.append({"learner": row.learner, "imbalance": row.imbalance, "graph_like": graph_like,
                            "seconds": _unit_seconds(unit)})
    done = pd.DataFrame(records, columns=["learner", "imbalance", "graph_like", "seconds"])
    exact = done.groupby(["learner", "imbalance", "graph_like"])["seconds"].mean().to_dict()
    normalised = {}
    for learner, group in done.groupby("learner"):
        scale = [(1.0 if imb == "none" else 2.0) * (1.5 if graph else 1.0)
                 for imb, graph in zip(group["imbalance"], group["graph_like"])]
        normalised[learner] = float(np.mean(group["seconds"].to_numpy() / np.array(scale)))
    remaining_seconds, without = 0.0, 0
    pending = table[table["state"] != "complete"]
    for row in pending.itertuples(index=False):
        graph_like = row.feature_set != "conventional"
        key = (row.learner, row.imbalance, graph_like)
        if key in exact:
            remaining_seconds += exact[key]
        elif row.learner in normalised:
            remaining_seconds += normalised[row.learner] * (1.0 if row.imbalance == "none" else 2.0) \
                * (1.5 if graph_like else 1.0)
        else:
            without += 1
    return {
        "n_complete": int(len(complete)), "n_remaining": int(len(pending)),
        "compute_hours_done": round(float(done["seconds"].sum()) / 3600, 3),
        "estimated_hours_remaining": round(remaining_seconds / 3600, 1),
        "n_without_estimate": int(without),
        "note": "rough; based on completed units of this run; excludes stages whose units are not listed yet "
                "(ablation before selection, explanations)",
    }


# --------------------------------------------------------------------------- selection

def select_configurations(exp: Experiment, table: pd.DataFrame) -> dict[str, Any]:
    """Choose the strongest configuration from inner-CV PR-AUC only.

    ``explained_model``     - highest mean inner-CV PR-AUC over all
                              (learner x imbalance x feature set);
    ``ablation_reference``  - highest among graph-augmented configurations;
    hyperparameters         - those of the outer fold whose inner-CV PR-AUC for
                              the chosen configuration is highest.
    No outer-test metric is read by this function.
    """
    cfg = exp.cfg
    main = table[table["stage"].isin(["main", "stacking"])]
    n_outer = len(exp.outer_folds)
    rows = []
    for row in main[main["state"] == "complete"].itertuples(index=False):
        unit = exp.load_unit(row.fold_tag, row.feature_set, row.imbalance, row.learner)
        rows.append({"feature_set": row.feature_set, "imbalance": row.imbalance, "learner": row.learner,
                     "repeat": row.repeat, "fold": row.fold, "fold_tag": row.fold_tag,
                     "inner_mean_primary": unit["inner_mean_primary"]})
    all_complete = bool(len(main) > 0 and (main["state"] == "complete").all())
    selection: dict[str, Any] = {
        "run_profile": cfg.profile, "created_at": utc_now(),
        "basis": "mean inner-CV PR-AUC (search.primary_metric) averaged over the outer training folds; "
                 "no outer-test statistic is used",
        "status": "complete" if all_complete else "provisional",
        "n_main_units_expected": int(len(main)), "n_main_units_complete": int((main["state"] == "complete").sum()),
        "explained_model": None, "explained_model_counterpart": None, "ablation_reference": None, "ranking": [],
    }
    if not rows:
        selection["status"] = "unavailable"
        return _save_selection(cfg, selection)
    frame = pd.DataFrame(rows)
    grouped = (frame.groupby(["feature_set", "imbalance", "learner"], sort=False)["inner_mean_primary"]
               .agg(mean_inner_pr_auc="mean", sd_inner_pr_auc="std", n_folds="count").reset_index())
    grouped["eligible"] = grouped["n_folds"] == n_outer
    learner_order = {name: i for i, name in enumerate(cfg.learners)}
    imbalance_order = {name: i for i, name in enumerate(cfg.imbalance_strategies)}
    set_order = {FEATURE_SET_CONVENTIONAL: 0, FEATURE_SET_GRAPH: 1}
    grouped["_key"] = [(-m, learner_order[l], imbalance_order[i], set_order[f]) for m, l, i, f in
                       zip(grouped["mean_inner_pr_auc"], grouped["learner"], grouped["imbalance"], grouped["feature_set"])]
    grouped = grouped.sort_values("_key", kind="mergesort").drop(columns="_key").reset_index(drop=True)
    selection["ranking"] = grouped.to_dict("records")
    selection["tie_break"] = "higher mean inner PR-AUC, then learner order, imbalance order, feature-set order of the configuration"
    eligible = grouped[grouped["eligible"]]

    def entry(feature_set: str, imbalance: str, learner: str) -> dict[str, Any] | None:
        folds = frame[(frame["feature_set"] == feature_set) & (frame["imbalance"] == imbalance)
                      & (frame["learner"] == learner)].sort_values(["repeat", "fold"])
        if len(folds) != n_outer:
            return None
        best = folds.loc[folds["inner_mean_primary"].idxmax()]
        unit = exp.load_unit(best["fold_tag"], feature_set, imbalance, learner)
        return {"learner": learner, "imbalance": imbalance, "feature_set": feature_set,
                "mean_inner_pr_auc": float(folds["inner_mean_primary"].mean()),
                "hyperparameters_from_fold": best["fold_tag"],
                "hyperparameters_fold_inner_pr_auc": float(best["inner_mean_primary"]),
                "selected_params": unit["selected_params"],
                "base_selected_params": unit.get("base_selected_params"),
                "basis": selection["basis"]}

    if len(eligible):
        top = eligible.iloc[0]
        selection["explained_model"] = entry(top["feature_set"], top["imbalance"], top["learner"])
        other = FEATURE_SET_CONVENTIONAL if top["feature_set"] == FEATURE_SET_GRAPH else FEATURE_SET_GRAPH
        selection["explained_model_counterpart"] = entry(other, top["imbalance"], top["learner"])
        graph_eligible = eligible[eligible["feature_set"] == FEATURE_SET_GRAPH]
        if len(graph_eligible):
            reference = graph_eligible.iloc[0]
            selection["ablation_reference"] = {
                "learner": reference["learner"], "imbalance": reference["imbalance"], "feature_set": FEATURE_SET_GRAPH,
                "mean_inner_pr_auc": float(reference["mean_inner_pr_auc"]),
                "basis": "strongest learner x imbalance among graph-augmented configurations by mean inner-CV PR-AUC"}
    return _save_selection(cfg, selection)


def _save_selection(cfg: Config, selection: dict[str, Any]) -> dict[str, Any]:
    atomic_write_json(cfg.results_dir / "models" / "selection.json", selection)
    return selection


# --------------------------------------------------------------------------- manifest

def update_manifest(cfg: Config, exp: Experiment | None, command: str, stages: list[str], status: str,
                    extra: dict[str, Any] | None = None) -> None:
    """Append one invocation record to ``results/run_manifest.json``."""
    path = cfg.results_dir / "run_manifest.json"
    manifest = read_json(path) if path.exists() else {"run_profile": cfg.profile, "invocations": []}
    manifest.update({
        "run_profile": cfg.profile, "label": cfg.get("run.label"), "config_path": cfg.config_path.as_posix(),
        "project_root": cfg.root.as_posix(), "configuration": cfg.raw, "environment": environment_snapshot(),
        "seeds": {"cv.repeat_seeds": cfg.get("cv.repeat_seeds"), "cv.inner_seed": cfg.get("cv.inner_seed"),
                  "search.tuning_seed": cfg.get("search.tuning_seed"),
                  "graph.betweenness.pivot_seed": cfg.get("graph.betweenness.pivot_seed"), **cfg.section("seeds")},
        "updated_at": utc_now(),
    })
    if exp is not None:
        manifest["dataset_hashes"] = exp.dataset.meta["dataset_hashes"]
        manifest["splits_digest"] = exp.splits_digest
        manifest["n_model_population_rows"] = int(len(exp.y))
        manifest["row_sampling"] = exp.sample_info
    manifest["invocations"].append({"command": command, "stages": stages, "status": status, "at": utc_now(),
                                    **(extra or {})})
    atomic_write_json(path, manifest)


# --------------------------------------------------------------------------- orchestration

def run_pipeline(cfg: Config, stages: list[str], command: str = "run", max_units: int | None = None,
                 retry_failed: bool = False, allow_provisional: bool = False) -> dict[str, Any]:
    """Run the requested stages; every stage is idempotent and resumable."""
    unknown = [s for s in stages if s not in STAGES]
    if unknown:
        raise ValueError(f"Unknown stages {unknown}; allowed: {STAGES}")
    exp = Experiment(cfg)
    exp.unit_budget = max_units
    exp.retry_failed = retry_failed
    update_manifest(cfg, exp, command, stages, "started")
    status = "finished"
    selection: dict[str, Any] | None = None
    stacking_strategies: list[str] | None = None
    try:
        if "main" in stages:
            exp.run_single_pass(cfg.main_feature_sets, cfg.imbalance_strategies, cfg.single_learners)
        if cfg.stacking_enabled:
            stacking_strategies, contingency = stacking_imbalance_strategies(exp)
            if contingency.get("contingency_active"):
                log.warning("CONTINGENCY ACTIVE (proposal 9.2): stacking restricted -> %s", contingency)
            if "stacking" in stages:
                exp.run_stacking_pass(cfg.main_feature_sets, stacking_strategies)
        table = completion_table(exp, None, stacking_strategies)
        selection = select_configurations(exp, table)
        usable = selection["status"] == "complete" or (allow_provisional and selection["status"] == "provisional")
        if "ablation" in stages and bool(cfg.get("ablation.enabled")):
            if usable and selection["ablation_reference"]:
                _run_ablation(exp, selection)
            else:
                log.warning("Ablation skipped: selection status is '%s' (main grid incomplete).", selection["status"])
        if "explain" in stages and bool(cfg.get("explainability.enabled")):
            if usable and selection["explained_model"]:
                from aml_pipeline.explainability import run_explainability

                run_explainability(exp, selection)
            else:
                log.warning("Explainability skipped: selection status is '%s'.", selection["status"])
    except BudgetExhausted as exc:
        status = "stopped_by_unit_budget"
        log.warning("%s Re-run `resume` to continue.", exc)
    except KeyboardInterrupt:
        update_manifest(cfg, exp, command, stages, "interrupted", {"units_computed": exp.units_computed})
        raise
    summary: dict[str, Any] = {"status": status, "units_computed": exp.units_computed}
    if "report" in stages:
        from aml_pipeline.reporting import generate_report

        summary["report"] = generate_report(exp, stacking_strategies)
    update_manifest(cfg, exp, command, stages, status, {"units_computed": exp.units_computed})
    return summary


def _run_ablation(exp: Experiment, selection: dict[str, Any]) -> None:
    """Leave-one-graph-family-out re-fits of the strongest graph-augmented configuration."""
    cfg = exp.cfg
    reference = selection["ablation_reference"]
    feature_sets = [ablation_feature_set(family) for family in GRAPH_FAMILIES]
    fixed_from = None if bool(cfg.get("ablation.retune")) else FEATURE_SET_GRAPH
    imbalance = [reference["imbalance"]]
    log.info("Ablation reference: %s / %s (graph feature set); %s", reference["learner"], reference["imbalance"],
             "re-tuned" if fixed_from is None else "re-fit with the hyperparameters selected for the full graph set")
    if reference["learner"] == STACKING:
        exp.run_single_pass(feature_sets, imbalance, list(cfg.get("stacking.base_learners")), fixed_from=fixed_from)
        exp.run_stacking_pass(feature_sets, imbalance, fixed_from=fixed_from)
    else:
        exp.run_single_pass(feature_sets, imbalance, [reference["learner"]], fixed_from=fixed_from)
