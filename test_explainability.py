"""SHAP / LIME output consistency and explanation-faithfulness calculations."""

from __future__ import annotations

import numpy as np
import pytest

from aml_pipeline.explainability import (
    ExplainedModel,
    ShapAdapter,
    additivity_error,
    allocate,
    amount_quintile,
    build_explanation_sets,
    deletion_drop,
    jaccard,
    lime_explain,
    make_lime_explainer,
    pairwise_stability,
    sign_agreement,
    single_feature_effects,
    spearman,
    stratified_sample,
    top_k_indices,
)
from aml_pipeline.models import build_estimator
from aml_pipeline.preprocessing import FoldPreprocessor

NAMES = ["f0", "f1", "f2", "f3", "f4", "f5"]
SHAP_CFG = {"tree_feature_perturbation": "interventional", "tree_model_output": "probability",
            "agnostic_background_size": 30, "agnostic_max_evals": "auto", "stability_repeats": 2}


def _explained(learner: str, params: dict, toy) -> ExplainedModel:
    x, y = toy
    fixed = {"verbose": -1} if learner == "lightgbm" else {}
    model = build_estimator(learner, params, fixed, seed=0).fit(x, y)
    pre = FoldPreprocessor(scale=False)
    return ExplainedModel(role="selected", learner=learner, imbalance="none", feature_set="conventional",
                          params=params, names=NAMES, model=model, x_all=x, row_positions=np.arange(len(y)),
                          preprocessor=pre, fit_info={})


# --------------------------------------------------------------------------- sampling

def test_allocation_is_proportional_with_a_minimum_per_stratum():
    counts = np.array([5000, 3000, 1500, 400, 3, 0])
    allocation = allocate(counts, 100, minimum=1)
    assert allocation.sum() == 100 and allocation[-1] == 0 and allocation[4] >= 1
    assert np.all(allocation <= counts) and allocation[0] > allocation[1] > allocation[2]
    assert allocate(np.array([2, 2]), 10).tolist() == [2, 2]            # cannot draw more than exist


def test_representative_sample_is_stratified_on_label_and_amount_quintile():
    rng = np.random.default_rng(0)
    y = (rng.random(20_000) < 0.002).astype(np.int8)
    amounts = np.exp(rng.normal(7, 2, 20_000))
    quintiles = amount_quintile(amounts)
    assert set(quintiles) == {0, 1, 2, 3, 4} and abs((quintiles == 0).mean() - 0.2) < 0.01
    cfg = {"representative_size": 1000, "representative_allocation": "proportional_min1",
           "faithfulness_holdout_size": 200, "background_size": 1000}
    sets = build_explanation_sets(y, amounts, cfg, seed=91011)
    assert len(sets["representative"]) == 1000 and len(sets["background"]) == 1000 and len(sets["holdout"]) == 200
    represented = set(sets["strata"][sets["representative"]])
    assert represented == set(np.unique(sets["strata"]))                # every label x quintile stratum is present
    assert y[sets["representative"]].sum() >= len({s for s in np.unique(sets["strata"]) if s >= 10})
    # hold-out is part of the representative sample and excluded from global aggregation
    assert set(sets["holdout"]) <= set(sets["representative"])
    assert not set(sets["holdout"]) & set(sets["aggregation"])
    assert len(sets["aggregation"]) == 800
    assert not set(sets["background"]) & set(sets["representative"])
    again = build_explanation_sets(y, amounts, cfg, seed=91011)
    assert all(np.array_equal(sets[k], again[k]) for k in ("representative", "holdout", "background"))
    assert not np.array_equal(sets["representative"], build_explanation_sets(y, amounts, cfg, seed=1)["representative"])
    equal = stratified_sample(sets["strata"], 100, np.random.default_rng(0), allocation="equal")
    assert len(equal) <= 100 and y[equal].sum() > y[sets["representative"]].sum() / 10


# --------------------------------------------------------------------------- primitive measures

def test_agreement_and_stability_primitives():
    a = np.array([0.5, -0.4, 0.3, 0.0, 0.01])
    b = np.array([0.45, 0.35, -0.2, 0.0, 0.02])
    assert top_k_indices(a, 3).tolist() == [0, 1, 2]
    assert jaccard(np.array([0, 1, 2]), np.array([0, 1, 5])) == pytest.approx(0.5)
    assert jaccard(np.array([0, 1]), np.array([0, 1])) == 1.0
    assert sign_agreement(a, b, np.array([0, 1, 2])) == pytest.approx(1 / 3)
    assert sign_agreement(a, b, np.array([3])) is None                  # zero attributions carry no sign
    assert spearman(a, a) == pytest.approx(1.0) and spearman(a, np.ones(5)) is None
    identical = pairwise_stability([a, a.copy(), a.copy()], k=3)
    assert identical == {"topk_jaccard": 1.0, "spearman": pytest.approx(1.0), "mean_abs_std": pytest.approx(0.0, abs=1e-12)}
    different = pairwise_stability([a, b], k=3)
    assert different["topk_jaccard"] == 1.0 and different["spearman"] < 1.0 and different["mean_abs_std"] > 0
    assert pairwise_stability([a], k=3)["topk_jaccard"] is None
    values = np.array([[0.1, 0.2, -0.05], [0.0, 0.3, 0.1]])
    assert np.allclose(additivity_error(values, 0.2, np.array([0.45, 0.61])), [0.0, 0.01])


def test_single_feature_effects_and_deletion_are_exact_for_a_linear_model():
    coefficients = np.array([2.0, -1.0, 0.5])
    model = lambda data: np.asarray(data, dtype=float) @ coefficients + 0.3        # noqa: E731
    rng = np.random.default_rng(0)
    background = rng.random((40, 3)).astype(np.float32)
    row = np.array([0.9, 0.1, 0.5], dtype=np.float32)
    effects = single_feature_effects(model, row, background)
    assert np.allclose(effects, coefficients * (row - background.mean(axis=0)), atol=1e-5)
    drop = deletion_drop(model, row, background, np.array([0, 1]))
    assert drop == pytest.approx(effects[0] + effects[1], abs=1e-5)


# --------------------------------------------------------------------------- SHAP / LIME on real models

@pytest.mark.integration
@pytest.mark.parametrize("learner,params", [
    ("lightgbm", {"n_estimators": 40, "num_leaves": 8}),
    ("random_forest", {"n_estimators": 30, "max_depth": 5}),
    ("xgboost", {"n_estimators": 40, "max_depth": 3}),
    ("decision_tree", {"max_depth": 4}),
    ("catboost", {"iterations": 40, "depth": 3, "verbose": 0, "allow_writing_files": False}),
    ("logistic_regression", {"C": 10.0, "max_iter": 500}),
])
def test_shap_values_satisfy_local_accuracy_in_the_reported_output_space(toy_classification, learner, params):
    explained = _explained(learner, params, toy_classification)
    x = explained.x_all
    adapter = ShapAdapter(explained, x[:60], SHAP_CFG, seed=1)
    values, base = adapter.shap_values(x[100:130])
    assert values.shape == (30, len(NAMES))
    error = additivity_error(values, base, adapter.model_output(x[100:130]))
    assert error.max() < 1e-4, f"{learner}: SHAP additivity violated ({error.max():.2e}) in {adapter.output_space}"
    description = adapter.describe()
    assert description["explainer"] == ("LinearExplainer" if learner == "logistic_regression" else "TreeExplainer")
    assert description["output_space"] in ("probability", "log_odds")
    # the dominant simulated drivers (f0, f1, f2) outrank pure-noise features
    ranking = np.argsort(-np.abs(values).mean(axis=0))
    assert set(ranking[:2]) <= {0, 1, 2}


@pytest.mark.integration
def test_model_agnostic_shap_is_used_for_a_stacked_model(toy_classification):
    from aml_pipeline.stacking import StackedModel, fit_meta_learner

    x, y = toy_classification
    bases = {"random_forest": build_estimator("random_forest", {"n_estimators": 15, "max_depth": 4}, {}, 0).fit(x, y),
             "lightgbm": build_estimator("lightgbm", {"n_estimators": 15}, {"verbose": -1}, 0).fit(x, y)}
    order = ["random_forest", "lightgbm"]
    meta_x = np.column_stack([bases[n].predict_proba(x)[:, 1] for n in order])
    meta = fit_meta_learner(meta_x, y, {"n_estimators": 15, "num_leaves": 4}, {"verbose": -1}, 0)
    explained = _explained("lightgbm", {"n_estimators": 5}, toy_classification)
    explained.learner, explained.model = "stacking", StackedModel(bases, order, meta)
    adapter = ShapAdapter(explained, x[:30], SHAP_CFG, seed=1)
    values, base = adapter.shap_values(x[100:106])
    assert adapter.kind == "PermutationExplainer" and adapter.output_space == "probability"
    assert np.max(additivity_error(values, base, explained.scores(x[100:106]))) < 1e-6


@pytest.mark.integration
def test_lime_explanations_are_reproducible_and_record_surrogate_fit(toy_classification):
    explained = _explained("lightgbm", {"n_estimators": 40, "num_leaves": 8}, toy_classification)
    x = explained.x_all
    lime_cfg = {"discretize_continuous": True}
    first = lime_explain(make_lime_explainer(x[:300], NAMES, lime_cfg, seed=5), x[400], explained.predict_proba, 800)
    second = lime_explain(make_lime_explainer(x[:300], NAMES, lime_cfg, seed=5), x[400], explained.predict_proba, 800)
    third = lime_explain(make_lime_explainer(x[:300], NAMES, lime_cfg, seed=6), x[400], explained.predict_proba, 800)
    assert first["weights"].shape == (len(NAMES),) and np.count_nonzero(first["weights"]) == len(NAMES)
    assert np.array_equal(first["weights"], second["weights"]) and first["r2"] == second["r2"]   # same seed
    assert not np.array_equal(first["weights"], third["weights"])                               # new perturbations
    assert 0.0 <= first["r2"] <= 1.0 and np.isfinite(first["local_prediction"])
    stability = pairwise_stability([first["weights"], third["weights"]], k=3)
    assert 0.0 <= stability["topk_jaccard"] <= 1.0
    # the explained vector is the model input: same feature count and order
    assert explained.predict_proba(x[400:401]).shape == (1, 2)
    assert len(first["weights"]) == explained.model.n_features_in_
