"""Optional stratified row sampling with full-network graph context (deviation D-31)."""

from __future__ import annotations

import numpy as np
import pytest

from aml_pipeline.config import ConfigError
from aml_pipeline.data_io import load_dataset
from aml_pipeline.nested_cv import Experiment, stratified_sample_positions
from aml_pipeline.reproducibility import read_json
from conftest import make_config

pytestmark = pytest.mark.integration

SMALL_CV = {"cv": {"outer_splits": 2, "outer_repeats": 1, "repeat_seeds": [2026], "inner_splits": 2}}


def _sample(fraction, graph_scope="full_minus_evaluation", seed=7):
    return {**SMALL_CV, "dataset": {"sample": {"fraction": fraction, "seed": seed, "graph_scope": graph_scope}}}


def test_stratified_sample_preserves_prevalence_and_is_seeded():
    rng = np.random.default_rng(0)
    y = (rng.random(100_000) < 0.01).astype(np.int8)
    positions = stratified_sample_positions(y, 0.10, seed=1)
    assert len(positions) == round(0.1 * (y == 0).sum()) + round(0.1 * (y == 1).sum())
    assert y[positions].sum() == round(0.1 * y.sum())
    assert np.all(np.diff(positions) > 0)                                   # sorted, no repeats
    assert np.array_equal(positions, stratified_sample_positions(y, 0.10, seed=1))
    assert not np.array_equal(positions, stratified_sample_positions(y, 0.10, seed=2))
    assert len(stratified_sample_positions(y, 1.0, seed=1)) == len(y)
    with pytest.raises(ValueError):
        stratified_sample_positions(y, 0.0, seed=1)


def test_no_sampling_by_default(cfg):
    exp = Experiment(cfg)
    assert exp.sample_info["active"] is False and exp._graph_context is None
    assert len(exp.y) == load_dataset(cfg).n_rows


def test_model_population_is_the_sample_and_graphs_use_the_full_network_minus_evaluation_rows(tmp_path):
    cfg = make_config(tmp_path, _sample(0.5))
    full = load_dataset(cfg)
    exp = Experiment(cfg)
    info = exp.sample_info
    assert info["active"] and info["n_rows_full_population"] == full.n_rows
    assert len(exp.y) == info["n_rows_sample"] == round(0.5 * (full.y == 0).sum()) + round(0.5 * (full.y == 1).sum())
    assert exp.y.sum() == round(0.5 * full.y.sum())
    assert set(exp.row_ids) <= set(full.frame["row_id"])                    # original row identifiers kept
    outer = exp.outer_folds[0]
    assert len(outer.train_rows) + len(outer.test_rows) == len(exp.y)        # folds are over the sample only
    scopes = exp.build_scopes(outer)
    audit = read_json(cfg.artifacts_dir / "audit" / f"{outer.tag}_leakage_audit.json")
    context = exp._graph_context
    n_context = len(context["context_positions"])
    assert n_context == full.n_rows - len(exp.y)
    for name, scope in scopes.items():
        record = audit["scopes"][name]
        assert record["evaluation_rows_in_graph"] == 0                       # leakage rule still holds
        assert record["n_graph_context_rows"] == n_context
        assert len(scope.train_rows) < record["n_graph_transactions"] <= n_context + len(scope.train_rows)
        # nodes = accounts of (context + this scope's training rows), which is more than the sample alone provides
        sample_accounts = np.unique(np.concatenate([exp.sender[scope.train_rows], exp.beneficiary[scope.train_rows]]))
        assert set(sample_accounts) <= set(scope.node_table["account_code"])
        assert len(scope.node_table) > len(sample_accounts)
        assert scope.x_train.shape[0] == len(scope.train_rows)               # models train on sampled rows only
    # the graphs of different scopes differ (different training rows), so nothing is one global graph
    assert not scopes["outer"].node_table.equals(scopes["inner1"].node_table)


def test_sample_training_scope_builds_graphs_from_sampled_training_rows_only(tmp_path):
    cfg = make_config(tmp_path, _sample(0.5, "sample_training"))
    exp = Experiment(cfg)
    assert exp.sample_info["active"] and exp._graph_context is None
    outer = exp.outer_folds[0]
    scope = exp.build_scope(outer.tag, "outer", outer.train_rows, outer.test_rows)
    accounts = np.unique(np.concatenate([exp.sender[scope.train_rows], exp.beneficiary[scope.train_rows]]))
    assert np.array_equal(scope.node_table["account_code"].to_numpy(), accounts)
    assert scope.audit["n_graph_context_rows"] == 0


def test_sampling_changes_fingerprints_and_bad_settings_are_rejected(tmp_path):
    plain = Experiment(make_config(tmp_path / "a", SMALL_CV))
    sampled = Experiment(make_config(tmp_path / "b", _sample(0.5)))
    other_seed = Experiment(make_config(tmp_path / "c", _sample(0.5, seed=8)))
    key = (plain.outer_folds[0].tag, "graph", "none", "lightgbm", None)
    prints = {plain.single_fingerprint(*key), sampled.single_fingerprint(*key), other_seed.single_fingerprint(*key)}
    assert len(prints) == 3
    with pytest.raises(ConfigError):
        make_config(tmp_path / "d", _sample(1.5), with_fixture=False)
    with pytest.raises(ConfigError):
        make_config(tmp_path / "e", _sample(0.5, "everything"), with_fixture=False)


@pytest.mark.slow
def test_reduced_design_runs_end_to_end(tmp_path):
    from aml_pipeline.pipeline import run_pipeline

    cfg = make_config(tmp_path, {**_sample(0.6), "imbalance": {"strategies": ["none", "smote"]},
                                 "learners": {"enabled": ["logistic_regression", "decision_tree", "lightgbm"]},
                                 "explainability": {"background_size": 20, "representative_size": 24,
                                                    "faithfulness_holdout_size": 8, "top_k_positive": 2, "local_plots": 0,
                                                    "explain_counterpart_feature_set": False,
                                                    "lime": {"num_samples": 150, "training_sample_size": 200,
                                                             "stability_repeats": 2}}})
    summary = run_pipeline(cfg, ["main", "stacking", "selection", "ablation", "explain", "report"])
    assert summary["status"] == "finished" and summary["report"]["unit_states"] == {
        "complete": summary["report"]["n_units_expected"]}
    report = (cfg.results_dir / "report" / "report.md").read_text(encoding="utf-8")
    assert "DEVIATION FROM THE PROPOSAL - row sampling" in report and "60% random sample" in report
    manifest = read_json(cfg.results_dir / "run_manifest.json")
    assert manifest["row_sampling"]["active"] is True and manifest["row_sampling"]["fraction"] == 0.6
    explanation = read_json(cfg.results_dir / "explanations" / "selected" / "explanation_summary.json")
    assert explanation["representation_check"]["consistent"] is True
