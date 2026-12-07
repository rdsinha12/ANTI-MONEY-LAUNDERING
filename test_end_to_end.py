"""End-to-end execution on a small synthetic fixture: isolation, checkpoints, resume, reporting.

The experiment is run once per test session (module-scoped fixture) with a
reduced grid; the assertions inspect the artifacts it leaves behind.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from aml_pipeline.config import GRAPH_FAMILIES, STACKING
from aml_pipeline.evaluation import evaluate_predictions, select_threshold
from aml_pipeline.graph_features import graph_feature_names
from aml_pipeline.nested_cv import Experiment
from aml_pipeline.pipeline import completion_table, run_pipeline, unit_fingerprint
from aml_pipeline.reproducibility import read_json
from conftest import make_config

pytestmark = [pytest.mark.integration, pytest.mark.slow]

OVERRIDES = {
    "imbalance": {"strategies": ["none", "smote"]},
    "cv": {"outer_splits": 2, "outer_repeats": 1, "repeat_seeds": [2026], "inner_splits": 2},
    "explainability": {"background_size": 30, "representative_size": 36, "faithfulness_holdout_size": 10,
                       "top_k_positive": 3, "local_plots": 1,
                       "lime": {"num_samples": 200, "training_sample_size": 300, "stability_repeats": 2}},
}


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    root = tmp_path_factory.mktemp("e2e")
    cfg = make_config(root, OVERRIDES)
    first = run_pipeline(cfg, ["main"], command="run", max_units=5)          # interrupted after 5 units
    exp = Experiment(cfg)
    table = completion_table(exp, None)
    done = table[table["state"] == "complete"]
    mtimes = {(r.fold_tag, r.feature_set, r.imbalance, r.learner):
              (exp.unit_dir(r.fold_tag, r.feature_set, r.imbalance, r.learner) / "unit.json").stat().st_mtime_ns
              for r in done.itertuples()}
    second = run_pipeline(cfg, ["main", "stacking", "selection", "ablation", "explain", "report"], command="resume")
    return {"cfg": cfg, "first": first, "second": second, "mtimes": mtimes, "n_done_first": len(done),
            "exp": Experiment(cfg)}


def _units(exp, stage=None):
    selection = read_json(exp.cfg.results_dir / "models" / "selection.json")
    table = completion_table(exp, selection)
    return table if stage is None else table[table["stage"] == stage]


def test_interrupted_run_resumes_without_recomputing_completed_units(run):
    exp = run["exp"]
    assert run["first"]["status"] == "stopped_by_unit_budget" and run["first"]["units_computed"] == 5
    assert run["n_done_first"] == 5
    assert run["second"]["status"] == "finished"
    table = _units(exp)
    assert (table["state"] == "complete").all(), table[table["state"] != "complete"]
    assert run["second"]["units_computed"] == len(table) - 5
    for key, mtime in run["mtimes"].items():                                 # the 5 early units were not rewritten
        assert (exp.unit_dir(*key) / "unit.json").stat().st_mtime_ns == mtime
    third = run_pipeline(run["cfg"], ["main", "stacking", "selection", "ablation", "explain"], command="resume")
    assert third["units_computed"] == 0                                      # nothing left to do


def test_expected_grid_contains_all_learners_feature_sets_and_ablations(run):
    exp = run["exp"]
    table = _units(exp)
    main = table[table["stage"].isin(["main", "stacking"])]
    assert set(main["learner"]) == set(exp.cfg.learners) and STACKING in set(main["learner"])
    assert set(main["feature_set"]) == {"conventional", "graph"} and set(main["imbalance"]) == {"none", "smote"}
    assert len(main) == 2 * 2 * 2 * 7
    ablation = table[table["stage"] == "ablation"]
    assert set(ablation["feature_set"]) == {f"graph_minus_{family}" for family in GRAPH_FAMILIES}


def test_outer_test_rows_are_never_resampled_and_prevalence_is_unchanged(run):
    exp = run["exp"]
    for outer in exp.outer_folds:
        for learner in ("lightgbm", STACKING):
            unit = exp.load_unit(outer.tag, "graph", "smote", learner)
            predictions = exp.load_predictions(outer.tag, "graph", "smote", learner)
            assert np.array_equal(predictions["test_row_position"], outer.test_rows)
            assert unit["outer_metrics"]["n_evaluated"] == len(outer.test_rows)
            assert unit["outer_metrics"]["n_positive"] == int(exp.y[outer.test_rows].sum())
            assert unit["evaluation_partition_resampled"] is False
        unit = exp.load_unit(outer.tag, "graph", "smote", "lightgbm")
        resampling = unit["outer_resampling"]
        assert resampling["partition_role"] == "training" and resampling["after"]["n_positive"] > resampling["before"]["n_positive"]
        assert resampling["before"]["n_negative"] + resampling["before"]["n_positive"] == unit["n_outer_train_rows"]
        assert unit["n_outer_train_rows"] <= unit["n_outer_train_rows_before_dedup"]
        assert len(unit["inner_resampling"]) == 2
        original = exp.load_unit(outer.tag, "graph", "none", "lightgbm")["outer_resampling"]
        assert original["before"] == original["after"]


def test_threshold_comes_from_inner_out_of_fold_predictions_and_metrics_are_reproducible(run):
    exp = run["exp"]
    for outer in exp.outer_folds:
        for learner in ("random_forest", STACKING):
            unit = exp.load_unit(outer.tag, "conventional", "none", learner)
            predictions = exp.load_predictions(outer.tag, "conventional", "none", learner)
            assert not set(predictions["oof_row_position"]) & set(outer.test_rows)      # OOF rows are training-side
            assert np.array_equal(np.sort(predictions["oof_row_position"]), outer.train_rows)
            recomputed = select_threshold(predictions["oof_y"], predictions["oof_score"], "inner_oof_max_f2")
            assert recomputed["threshold"] == pytest.approx(unit["threshold"]["threshold"])
            metrics = evaluate_predictions(predictions["test_y"], predictions["test_score"], unit["threshold"]["threshold"])
            for name in ("pr_auc_ap", "roc_auc", "mcc", "f1", "f2", "precision", "recall"):
                assert metrics[name] == pytest.approx(unit["outer_metrics"][name]), name


def test_leakage_audit_and_feature_set_isolation(run):
    exp = run["exp"]
    graph_columns = set(graph_feature_names())
    for outer in exp.outer_folds:
        audit = read_json(exp.cfg.artifacts_dir / "audit" / f"{outer.tag}_leakage_audit.json")
        assert audit["outer_test_rows_in_outer_training"] == 0 and audit["label_in_features"] is False
        assert audit["inner_out_of_fold_integrity"]["train_validation_overlap_per_inner_fold"] == [0, 0]
        for scope in audit["scopes"].values():
            assert scope["train_eval_overlap"] == 0 and scope["eval_rows_deduplicated"] is False
            assert scope["graph_contains_only_this_scopes_training_rows"] is True      # strict inner-fold graphs
        graph_meta = read_json(exp.cfg.artifacts_dir / "graphs" / outer.tag / "graph_outer.json")
        assert graph_meta["n_training_transactions"] == audit["scopes"]["outer"]["n_train_rows"]
        conventional = exp.load_unit(outer.tag, "conventional", "none", "xgboost")["feature_names"]
        augmented = exp.load_unit(outer.tag, "graph", "none", "xgboost")["feature_names"]
        assert not graph_columns & set(conventional) and graph_columns <= set(augmented)
        assert not any("launder" in name.lower() or name == "row_id" for name in augmented)
        assert (exp.cfg.processed_dir / "fold_preprocessing" / outer.tag / "inner1_preprocessor.json").exists()
        diagnostics = read_json(exp.cfg.artifacts_dir / "features" / outer.tag / "feature_diagnostics_graph.json")
        assert len(diagnostics["per_inner_fold"]) == 2 and "inner training folds" in diagnostics["data_scope"]


def test_stacking_meta_features_are_out_of_fold_base_predictions(run):
    exp = run["exp"]
    outer = exp.outer_folds[0]
    unit = exp.load_unit(outer.tag, "graph", "none", STACKING)
    assert unit["meta_feature_names"] == ["oof_random_forest", "oof_xgboost", "oof_lightgbm", "oof_catboost"]
    assert unit["meta_provenance"]["space_comparison"]["meta_is_shallower"] in (True, False)
    assert "out-of-fold" in unit["meta_provenance"]["meta_features"]
    index = exp.load_fold_index(outer.tag)
    assert not set(index["oof_row_position"]) & set(index["test_row_position"])
    for base in exp.cfg.get("stacking.base_learners"):
        base_unit = exp.load_unit(outer.tag, "graph", "none", base)
        assert base_unit["oof_rows_digest"] == unit["oof_rows_digest"]
        assert unit["base_selected_params"][base] == base_unit["selected_params"]
    assert unit["outer_resampling"]["meta_learner_resampled"] is False


def test_ablation_refits_reuse_the_reference_hyperparameters(run):
    exp = run["exp"]
    selection = read_json(exp.cfg.results_dir / "models" / "selection.json")
    reference = selection["ablation_reference"]
    assert selection["status"] == "complete" and "inner-CV" in selection["basis"]
    assert reference["feature_set"] == "graph"
    outer = exp.outer_folds[0]
    full = exp.load_unit(outer.tag, "graph", reference["imbalance"], reference["learner"])
    for family in GRAPH_FAMILIES:
        ablated = exp.load_unit(outer.tag, f"graph_minus_{family}", reference["imbalance"], reference["learner"])
        assert ablated["mode"] == "fixed" and ablated["n_candidates"] == 1
        assert ablated["selected_params"] == full["selected_params"]
        assert len(ablated["feature_names"]) == len(full["feature_names"]) - 2


def test_checkpoints_are_invalidated_by_config_changes_and_partial_units_are_not_complete(run, tmp_path):
    exp = run["exp"]
    outer = exp.outer_folds[0]
    key = (outer.tag, "conventional", "none", "decision_tree")
    fp = unit_fingerprint(exp, *key, None)
    assert exp.unit_state(*key, fp) == "complete"
    # a different configuration (new tuning seed) yields a different fingerprint -> stale, never reused
    raw = json.loads(json.dumps(exp.cfg.raw))
    raw["search"]["tuning_seed"] = 1
    changed = Experiment(type(exp.cfg)(raw=raw, config_path=exp.cfg.config_path, root=exp.cfg.root), dataset=exp.dataset)
    assert changed.unit_state(*key, unit_fingerprint(changed, *key, None)) == "stale"
    # a unit whose prediction file is missing is not complete
    prediction_file = exp.unit_dir(*key) / "outer_pred.npz"
    backup = prediction_file.read_bytes()
    prediction_file.unlink()
    try:
        assert exp.unit_state(*key, fp) == "missing"
    finally:
        prediction_file.write_bytes(backup)
    assert exp.unit_state(*key, fp) == "complete"


def test_stacking_contingency_is_explicit_and_decided_from_inner_results(run):
    from aml_pipeline.pipeline import expected_units, stacking_imbalance_strategies

    exp = run["exp"]
    assert stacking_imbalance_strategies(exp) == (["none", "smote"], {"contingency_active": False})   # default: OFF
    raw = json.loads(json.dumps(exp.cfg.raw))
    raw["contingency"]["restrict_stacking_to_best_imbalance"] = True
    restricted = Experiment(type(exp.cfg)(raw=raw, config_path=exp.cfg.config_path, root=exp.cfg.root),
                            dataset=exp.dataset)
    strategies, info = stacking_imbalance_strategies(restricted)
    assert len(strategies) == 1 and info["status"] == "decided" and info["selected_strategy"] == strategies[0]
    means = info["mean_inner_pr_auc_of_base_learners"]
    assert means[strategies[0]] == max(means.values()) and "inner-CV" in info["basis"]
    deviations = read_json(exp.cfg.results_dir / "deviations.json")
    assert deviations["deviations"][0]["id"] == "contingency.restrict_stacking_to_best_imbalance"
    stacking_units = [u for u in expected_units(restricted, None, strategies) if u["learner"] == STACKING]
    assert len(stacking_units) == 2 * 2 * 1                                  # folds x feature sets x ONE strategy
    (exp.cfg.results_dir / "deviations.json").unlink()                       # the default run has no deviation


def test_a_stacking_configuration_can_be_refitted_and_explained(run, tmp_path):
    from aml_pipeline.explainability import explain_model, fit_explained_model
    from aml_pipeline.stacking import StackedModel

    exp = run["exp"]
    unit = exp.load_unit(exp.outer_folds[0].tag, "graph", "none", STACKING)
    explained = fit_explained_model(exp, "selected", STACKING, "none", "graph", unit["selected_params"],
                                    unit["base_selected_params"])
    assert isinstance(explained.model, StackedModel)
    assert explained.fit_info["oof_integrity"]["validation_folds_disjoint"] is True
    assert len(explained.x_all) == len(exp.y) and explained.x_all.shape[1] == len(unit["feature_names"])
    summary = explain_model(exp, explained, tmp_path / "stacking_explanation", {"basis": "test"})
    assert summary["shap"]["explainer"] == "PermutationExplainer" and summary["shap"]["output_space"] == "probability"
    assert summary["representation_check"]["consistent"] is True
    assert summary["faithfulness"]["representative_holdout"]["shap_additivity_abs_error"]["max"] < 1e-6
    assert (tmp_path / "stacking_explanation" / "lime_explanations.csv").exists()


def test_report_statistics_and_explanations_are_generated_and_labelled_smoke(run):
    cfg = run["cfg"]
    results = cfg.results_dir
    report = (results / "report" / "report.md").read_text(encoding="utf-8")
    assert "SMOKE TEST - NOT A RESEARCH RESULT" in report
    status = read_json(results / "report" / "report_status.json")
    assert status["official_research_result"] is False and status["run_profile"] == "smoke_test"
    assert status["progress"]["n_remaining"] == 0 and status["progress"]["compute_hours_done"] > 0
    assert "search.n_iter = 2 (proposal: 30)" in status["design_deviations"]   # reduced settings are listed
    per_fold = pd.read_csv(results / "metrics" / "per_fold_metrics.csv")
    assert set(per_fold["run_profile"]) == {"smoke_test"}
    assert {"pr_auc_ap", "pr_auc_trapz", "roc_auc", "mcc", "f1", "f2", "precision", "recall", "tp", "fp", "tn", "fn"} \
        <= set(per_fold.columns)
    summary = pd.read_csv(results / "metrics" / "summary_metrics.csv")
    assert {"pr_auc_ap_mean", "pr_auc_ap_sd", "pr_auc_ap_ci_low", "pr_auc_ap_ci_high"} <= set(summary.columns)
    candidates = pd.read_csv(results / "metrics" / "hyperparameter_search_candidates.csv")
    assert candidates.groupby(["fold_tag", "feature_set", "imbalance", "learner"])["selected"].sum().eq(1).all()
    stats = pd.read_csv(results / "statistics" / "pairwise_comparisons.csv")
    assert {"RQ1_graph_vs_conventional", "RQ1_family_ablation", "RQ2_imbalance", "RQ3_learners"} == set(stats["family"])
    assert {"nb_p_value", "nb_p_adjusted", "wilcoxon_p_value", "wilcoxon_p_adjusted", "ci_low", "ci_high", "decision"} \
        <= set(stats.columns)
    assert (stats["nb_p_adjusted"].dropna() >= stats.loc[stats["nb_p_adjusted"].notna(), "nb_p_value"] - 1e-12).all()
    resampling = pd.read_csv(results / "metrics" / "resampling_log.csv")
    assert not resampling["evaluation_partition_resampled"].any()
    for role in ("selected", "counterpart"):
        summary_json = read_json(results / "explanations" / role / "explanation_summary.json")
        assert summary_json["representation_check"]["consistent"] is True
        assert summary_json["explanation_data"]["distribution"] == "original, non-resampled transactions"
        assert summary_json["faithfulness"]["representative_holdout"]["n_instances"] == 10
        assert summary_json["faithfulness"]["representative_holdout"]["shap_additivity_abs_error"]["max"] < 1e-3
        lime = pd.read_csv(results / "explanations" / role / "lime_explanations.csv")
        assert {"row_id", "prediction_score", "lime_weight", "surrogate_r2", "num_samples", "seed"} <= set(lime.columns)
        assert (results / "explanations" / role / "shap_global_importance.png").exists()
    assert (results / "explanations" / "graph_vs_conventional_importance.csv").exists()
    manifest = read_json(results / "run_manifest.json")
    assert manifest["dataset_hashes"]["combined_sha256"] and manifest["environment"]["packages"]["numpy"]
    assert manifest["seeds"]["search.tuning_seed"] == 7919 and len(manifest["invocations"]) >= 4
