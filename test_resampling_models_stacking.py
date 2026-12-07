"""Imbalance strategies, the seven-learner inventory and stacking integrity."""

from __future__ import annotations

import numpy as np
import pytest

from aml_pipeline.config import GRAPH_FAMILIES, IMBALANCE_STRATEGIES, SINGLE_LEARNERS, STACKING
from aml_pipeline.feature_selection import (
    assert_no_graph_leak,
    correlation_diagnostics,
    feature_set_names,
    fold_diagnostics,
    vif_diagnostics,
)
from aml_pipeline.graph_features import family_feature_names, graph_feature_names, history_indicator_names
from aml_pipeline.models import build_estimator, positive_scores, sample_candidates
from aml_pipeline.resampling import ResamplingError, resample_training
from aml_pipeline.stacking import (
    StackedModel,
    StackingIntegrityError,
    assert_aligned,
    assert_out_of_fold,
    build_meta_features,
    fit_meta_learner,
    meta_is_shallower,
)

IMBALANCE_CFG = {"sampling_strategy": "auto", "smote_k_neighbors": 5, "adasyn_n_neighbors": 5,
                 "enn_n_neighbors": 3, "enn_kind_sel": "all"}


# --------------------------------------------------------------------------- resampling

def test_four_strategies_are_the_proposals(research_cfg):
    assert tuple(research_cfg.imbalance_strategies) == IMBALANCE_STRATEGIES == ("none", "smote", "adasyn", "smote_enn")


def test_original_distribution_is_returned_untouched(toy_classification):
    x, y = toy_classification
    x_out, y_out, info = resample_training(x, y, "none", IMBALANCE_CFG, seed=1)
    assert x_out is x and np.array_equal(y_out, y)
    assert info["before"] == info["after"] and info["n_rows_added"] == 0


@pytest.mark.parametrize("strategy", ["smote", "adasyn", "smote_enn"])
def test_resamplers_change_only_the_training_partition_and_log_counts(toy_classification, strategy):
    x, y = toy_classification
    train, evaluation = np.arange(0, 400), np.arange(400, 600)
    x_eval_before, y_eval_before = x[evaluation].copy(), y[evaluation].copy()
    x_res, y_res, info = resample_training(x[train], y[train], strategy, IMBALANCE_CFG, seed=3)
    assert info["partition_role"] == "training"
    assert info["before"] == {"n_negative": int((y[train] == 0).sum()), "n_positive": int((y[train] == 1).sum())}
    assert info["after"]["n_positive"] > info["before"]["n_positive"]           # minority was oversampled
    assert info["after"] == {"n_negative": int((y_res == 0).sum()), "n_positive": int((y_res == 1).sum())}
    assert x_res.dtype == np.float32 and len(x_res) == len(y_res) == info["n_rows_after"]
    # evaluation partition: same rows, same prevalence, no synthetic observation
    assert np.array_equal(x[evaluation], x_eval_before) and np.array_equal(y[evaluation], y_eval_before)
    if strategy == "smote":
        assert info["after"]["n_positive"] == info["after"]["n_negative"]       # 1:1 with sampling_strategy=auto
        assert np.array_equal(x_res[: len(train)], x[train])                    # originals kept, synthetic appended


def test_resampling_is_reproducible_for_a_fixed_seed(toy_classification):
    x, y = toy_classification
    first = resample_training(x, y, "smote", IMBALANCE_CFG, seed=9)
    second = resample_training(x, y, "smote", IMBALANCE_CFG, seed=9)
    third = resample_training(x, y, "smote", IMBALANCE_CFG, seed=10)
    assert np.array_equal(first[0], second[0]) and not np.array_equal(first[0], third[0])


def test_resampler_failure_is_reported_not_hidden():
    x = np.random.default_rng(0).random((50, 3)).astype(np.float32)
    y = np.zeros(50, dtype=np.int8)
    y[:3] = 1                                                                    # too few minority rows for k=5
    with pytest.raises(ResamplingError, match="minority"):
        resample_training(x, y, "smote", IMBALANCE_CFG, seed=0)


# --------------------------------------------------------------------------- learners

def test_learner_inventory_is_the_proposals_seven(research_cfg):
    assert research_cfg.learners == list(SINGLE_LEARNERS) + [STACKING]
    assert research_cfg.get("stacking.base_learners") == ["random_forest", "xgboost", "lightgbm", "catboost"]
    assert research_cfg.get("stacking.meta_learner") == "lightgbm"
    assert research_cfg.get("search.n_iter") == 30 and research_cfg.get("cv.inner_splits") == 3
    assert research_cfg.get("cv.outer_splits") == 5 and research_cfg.get("cv.outer_repeats") == 3


def test_no_cost_sensitive_or_out_of_scope_settings_in_research_config(research_cfg):
    forbidden = {"class_weight", "scale_pos_weight", "is_unbalance", "auto_class_weights", "class_weights"}
    for section in ("learners.fixed", "learners.spaces"):
        for learner, settings in research_cfg.get(section).items():
            assert not forbidden & set(settings), f"{learner} uses cost-sensitive settings (out of scope, proposal 6)"
    assert not forbidden & (set(research_cfg.get("stacking.meta_space")) | set(research_cfg.get("stacking.meta_fixed")))


@pytest.mark.parametrize("learner", SINGLE_LEARNERS)
def test_every_single_learner_fits_and_scores(research_cfg, toy_classification, learner):
    x, y = toy_classification
    small = {"n_estimators": 15, "iterations": 15}
    candidates = sample_candidates(research_cfg.get(f"learners.spaces.{learner}"), 3, seed=7919)
    assert len(candidates) == 3
    assert candidates == sample_candidates(research_cfg.get(f"learners.spaces.{learner}"), 3, seed=7919)
    params = {**candidates[0], **{k: v for k, v in small.items() if k in candidates[0]}}
    model = build_estimator(learner, params, research_cfg.get(f"learners.fixed.{learner}", {}), seed=1, n_jobs=1)
    model.fit(x, y)
    scores = positive_scores(model, x)
    assert scores.shape == (len(y),) and np.all((scores >= 0) & (scores <= 1))
    again = build_estimator(learner, params, research_cfg.get(f"learners.fixed.{learner}", {}), seed=1, n_jobs=1).fit(x, y)
    assert np.allclose(scores, positive_scores(again, x))                        # seeded -> reproducible


def test_candidate_sampler_matches_randomized_search_cv(research_cfg):
    from sklearn.model_selection import ParameterSampler

    from aml_pipeline.models import parse_space

    spec = research_cfg.get("learners.spaces.xgboost")
    expected = list(ParameterSampler(parse_space(spec), n_iter=30, random_state=7919))
    actual = sample_candidates(spec, 30, 7919)
    assert len(actual) == 30
    for a, e in zip(actual, expected):
        assert a.keys() == e.keys() and all(a[k] == pytest.approx(e[k]) for k in a)


# --------------------------------------------------------------------------- stacking

def test_meta_learner_space_is_shallower_than_level0_lightgbm(research_cfg):
    comparison = meta_is_shallower(research_cfg.get("learners.spaces.lightgbm"), research_cfg.get("stacking.meta_space"))
    assert comparison["meta_is_shallower"] is True
    assert comparison["meta_max_num_leaves"] < comparison["level0_max_num_leaves"]


def test_meta_features_require_strictly_out_of_fold_predictions():
    train = [np.array([2, 3, 4, 5]), np.array([0, 1, 4, 5]), np.array([0, 1, 2, 3])]
    validation = [np.array([0, 1]), np.array([2, 3]), np.array([4, 5])]
    report = assert_out_of_fold(train, validation)
    assert report["n_meta_feature_rows"] == 6 and report["validation_folds_disjoint"]
    with pytest.raises(StackingIntegrityError):                                  # a model would predict its own training row
        assert_out_of_fold([np.array([0, 2, 3])] + train[1:], validation)
    with pytest.raises(StackingIntegrityError):                                  # a row predicted by two models
        assert_out_of_fold(train, [np.array([0, 1]), np.array([1, 3]), np.array([4, 5])])


def test_meta_feature_matrix_order_and_alignment():
    scores = {"xgboost": np.array([0.1, 0.2]), "random_forest": np.array([0.3, 0.4]),
              "lightgbm": np.array([0.5, 0.6]), "catboost": np.array([0.7, 0.8])}
    order = ["random_forest", "xgboost", "lightgbm", "catboost"]
    assert build_meta_features(scores, order).tolist() == [[0.3, 0.1, 0.5, 0.7], [0.4, 0.2, 0.6, 0.8]]
    with pytest.raises(StackingIntegrityError):
        build_meta_features({k: v for k, v in scores.items() if k != "catboost"}, order)
    assert_aligned({"a": np.array([1, 2, 3]), "b": np.array([1, 2, 3])})
    with pytest.raises(StackingIntegrityError):
        assert_aligned({"a": np.array([1, 2, 3]), "b": np.array([1, 3, 2])})


def test_stacked_model_passes_fresh_base_predictions_through_the_meta_learner(toy_classification):
    x, y = toy_classification
    order = ["random_forest", "lightgbm"]
    folds = np.arange(len(y)) % 3
    oof = {name: np.empty(len(y)) for name in order}
    params = {"random_forest": {"n_estimators": 20}, "lightgbm": {"n_estimators": 20, "verbose": -1}}
    for j in range(3):
        for name in order:
            base = build_estimator(name, params[name], {}, 0).fit(x[folds != j], y[folds != j])
            oof[name][folds == j] = positive_scores(base, x[folds == j])
    meta = fit_meta_learner(build_meta_features(oof, order), y, {"n_estimators": 20, "num_leaves": 4, "max_depth": 2},
                            {"verbose": -1}, seed=0)
    bases = {name: build_estimator(name, params[name], {}, 0).fit(x, y) for name in order}
    stacked = StackedModel(bases, order, meta)
    expected = positive_scores(meta, np.column_stack([positive_scores(bases[n], x) for n in order]))
    assert np.allclose(stacked.predict_scores(x), expected)
    assert stacked.predict_proba(x).shape == (len(y), 2)


# --------------------------------------------------------------------------- feature sets / selection

def test_feature_sets_and_family_ablation_remove_both_endpoints():
    conventional = ["Amount_Paid", "Payment_Format_Freq"]
    graph, indicators = graph_feature_names(), history_indicator_names("per_endpoint")
    conventional_set = feature_set_names("conventional", conventional, graph, indicators)
    full = feature_set_names("graph", conventional, graph, indicators)
    assert conventional_set == conventional and len(full) == 2 + 12 + 2
    assert_no_graph_leak("conventional", conventional_set)
    with pytest.raises(AssertionError):
        assert_no_graph_leak("conventional", conventional + ["Sender_PageRank"])
    for family in GRAPH_FAMILIES:
        ablated = feature_set_names(f"graph_minus_{family}", conventional, graph, indicators)
        removed = set(full) - set(ablated)
        assert removed == set(family_feature_names(family)) and len(removed) == 2
        assert {n.split("_", 1)[0] for n in removed} == {"Sender", "Beneficiary"}
    with pytest.raises(ValueError):
        feature_set_names("graph_minus_closeness", conventional, graph, indicators)


def test_selection_diagnostics_flag_collinearity_and_low_importance(toy_classification):
    x, y = toy_classification
    names = ["Sender_Degree", "Sender_OutDegree", "Sender_PageRank", "noise", "constant"]
    matrix = np.column_stack([x[:, 0], x[:, 0] * 2.0 + 1e-4 * x[:, 3], x[:, 1], x[:, 5], np.ones(len(y))]).astype(np.float32)
    correlation = correlation_diagnostics(matrix, names, threshold=0.95)
    assert correlation["high_correlation_pairs"][0]["feature_a"] == "Sender_Degree"
    assert correlation["constant_in_training"] == ["constant"]
    vif = vif_diagnostics(matrix, names, ["Sender_Degree", "Sender_OutDegree", "Sender_PageRank"], threshold=10.0)
    assert set(vif["flagged"]) == {"Sender_Degree", "Sender_OutDegree"} and vif["vif"]["Sender_PageRank"] < 10
    settings = {"correlation_threshold": 0.95, "vif_threshold": 10.0, "vif_columns": "graph",
                "importance": {"n_estimators": 30, "max_depth": 5, "min_samples_leaf": 2, "max_samples": 0.8},
                "importance_threshold": 0.001, "apply_exclusions": False}
    record = fold_diagnostics([(matrix[:300], y[:300]), (matrix[300:], y[300:])], names, settings, seed=0)
    assert "constant" in record["exclusion_candidates"] and record["excluded_features"] == []
    assert len(record["per_inner_fold"]) == 2 and record["mean_importance"]["Sender_PageRank"] > 0
    assert "inner training folds" in record["data_scope"]
