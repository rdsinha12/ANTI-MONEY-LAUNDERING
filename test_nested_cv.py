"""Nested CV splits, seed reproducibility and equivalence of the search loop with RandomizedSearchCV."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.model_selection import RandomizedSearchCV, RepeatedStratifiedKFold
from sklearn.tree import DecisionTreeClassifier

from aml_pipeline.models import build_estimator, parse_space, positive_scores, sample_candidates
from aml_pipeline.nested_cv import (
    SearchFailed,
    make_inner_folds,
    make_outer_folds,
    round_scores,
    run_inner_search,
)

SPACE = {"max_depth": {"dist": "randint", "low": 1, "high": 6},
         "min_samples_leaf": {"dist": "randint", "low": 1, "high": 30}}


@pytest.fixture()
def labels():
    rng = np.random.default_rng(0)
    return (rng.random(2000) < 0.05).astype(np.int8)


def test_outer_design_is_five_folds_three_repeats_with_fixed_seeds(labels):
    folds = make_outer_folds(labels, 5, [2026, 2027, 2028])
    assert len(folds) == 15
    assert [(f.repeat, f.fold) for f in folds][:6] == [(1, 1), (1, 2), (1, 3), (1, 4), (1, 5), (2, 1)]
    prevalence = labels.mean()
    for fold in folds:
        assert np.intersect1d(fold.train_rows, fold.test_rows).size == 0
        assert len(fold.train_rows) + len(fold.test_rows) == len(labels)
        assert abs(labels[fold.test_rows].mean() - prevalence) < 0.003       # stratified: prevalence preserved
    for repeat in (1, 2, 3):
        tests = np.concatenate([f.test_rows for f in folds if f.repeat == repeat])
        assert np.array_equal(np.sort(tests), np.arange(len(labels)))        # each repeat partitions the data
    assert not np.array_equal(folds[0].test_rows, folds[5].test_rows)        # repeats differ


def test_splits_are_identical_for_every_configuration_and_seed_dependent(labels):
    first = make_outer_folds(labels, 5, [2026, 2027, 2028])
    second = make_outer_folds(labels, 5, [2026, 2027, 2028])
    assert all(np.array_equal(a.test_rows, b.test_rows) for a, b in zip(first, second))
    other = make_outer_folds(labels, 5, [1, 2, 3])
    assert not np.array_equal(first[0].test_rows, other[0].test_rows)
    # same partitions as scikit-learn's RepeatedStratifiedKFold would give per repeat seed
    reference = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=1, random_state=2026).split(labels, labels))
    assert all(np.array_equal(first[i].test_rows, np.sort(reference[i][1])) for i in range(5))


def test_inner_folds_live_inside_the_outer_training_fold(labels):
    outer = make_outer_folds(labels, 5, [2026])[0]
    inner = make_inner_folds(labels[outer.train_rows], 3, seed=4242)
    assert len(inner) == 3
    validation_union = np.sort(np.concatenate([outer.train_rows[v] for _, v in inner]))
    assert np.array_equal(validation_union, outer.train_rows)                # inner folds partition the outer train
    for train, validation in inner:
        assert np.intersect1d(train, validation).size == 0
        assert np.intersect1d(outer.train_rows[train], outer.test_rows).size == 0
        assert np.intersect1d(outer.train_rows[validation], outer.test_rows).size == 0
    again = make_inner_folds(labels[outer.train_rows], 3, seed=4242)
    assert all(np.array_equal(a[1], b[1]) for a, b in zip(inner, again))


def _search_inputs(toy):
    x, y = toy
    inner = make_inner_folds(y, 3, seed=4242)
    candidates = sample_candidates(SPACE, 12, seed=7919)

    def get_fold(j):
        train, validation = inner[j]
        return x[train], y[train], x[validation], y[validation]

    def fit_predict(params, x_train, y_train, x_validation):
        model = build_estimator("decision_tree", params, {}, seed=1234).fit(x_train, y_train)
        return positive_scores(model, x_validation)

    return x, y, inner, candidates, get_fold, fit_predict


def test_search_loop_is_equivalent_to_randomized_search_cv(toy_classification):
    x, y, inner, candidates, get_fold, fit_predict = _search_inputs(toy_classification)
    outcome = run_inner_search(candidates, 3, get_fold, fit_predict, "pr_auc_ap")
    reference = RandomizedSearchCV(DecisionTreeClassifier(random_state=1234), parse_space(SPACE), n_iter=12,
                                   scoring="average_precision", cv=inner, random_state=7919, refit=False,
                                   error_score="raise")
    reference.fit(x, y)
    assert [r["params"] for r in outcome.results] == [
        {k: int(v) for k, v in sorted(p.items())} for p in reference.cv_results_["params"]]
    ours = np.array([r["mean_primary"] for r in outcome.results])
    assert np.allclose(ours, reference.cv_results_["mean_test_score"], atol=1e-6)
    assert outcome.best_index == reference.best_index_
    assert outcome.results[outcome.best_index]["params"] == {k: int(v) for k, v in reference.best_params_.items()}
    assert all(r["mean_mcc_at_0.5"] is None or -1 <= r["mean_mcc_at_0.5"] <= 1 for r in outcome.results)


def test_out_of_fold_predictions_of_the_selected_candidate_are_returned(toy_classification):
    x, y, inner, candidates, get_fold, fit_predict = _search_inputs(toy_classification)
    outcome = run_inner_search(candidates, 3, get_fold, fit_predict, "pr_auc_ap")
    best = outcome.results[outcome.best_index]["params"]
    for j, (train, validation) in enumerate(inner):
        expected = round_scores(fit_predict(best, x[train], y[train], x[validation]))
        assert np.array_equal(outcome.best_oof[j], expected) and len(outcome.best_oof[j]) == len(validation)


def test_search_resumes_from_a_candidate_level_checkpoint(toy_classification, tmp_path):
    x, y, inner, candidates, get_fold, fit_predict = _search_inputs(toy_classification)
    calls = {"n": 0}

    def crashing(params, x_train, y_train, x_validation):
        calls["n"] += 1
        if calls["n"] > 15:                                             # dies during the 6th candidate
            raise KeyboardInterrupt
        return fit_predict(params, x_train, y_train, x_validation)

    with pytest.raises(KeyboardInterrupt):
        run_inner_search(candidates, 3, get_fold, crashing, "pr_auc_ap", tmp_path, "fp-1")
    assert (tmp_path / "partial_search.json").exists()

    resumed_calls = {"n": 0}

    def counting(params, x_train, y_train, x_validation):
        resumed_calls["n"] += 1
        return fit_predict(params, x_train, y_train, x_validation)

    resumed = run_inner_search(candidates, 3, get_fold, counting, "pr_auc_ap", tmp_path, "fp-1")
    assert resumed_calls["n"] == (12 - 5) * 3                           # 5 finished candidates were not refitted
    fresh = run_inner_search(candidates, 3, get_fold, fit_predict, "pr_auc_ap")
    assert resumed.best_index == fresh.best_index
    assert np.allclose([r["mean_primary"] for r in resumed.results], [r["mean_primary"] for r in fresh.results])
    assert all(np.array_equal(a, b) for a, b in zip(resumed.best_oof, fresh.best_oof))

    stale_calls = {"n": 0}

    def counting_again(params, x_train, y_train, x_validation):
        stale_calls["n"] += 1
        return fit_predict(params, x_train, y_train, x_validation)

    run_inner_search(candidates, 3, get_fold, counting_again, "pr_auc_ap", tmp_path, "different-fingerprint")
    assert stale_calls["n"] == 12 * 3                                   # a checkpoint of another configuration is ignored


def test_failed_candidates_cannot_be_selected_and_total_failure_is_an_error(toy_classification):
    x, y, inner, candidates, get_fold, fit_predict = _search_inputs(toy_classification)

    def flaky(params, x_train, y_train, x_validation):
        if params["max_depth"] >= 4:
            raise ValueError("simulated failure")
        return fit_predict(params, x_train, y_train, x_validation)

    outcome = run_inner_search(candidates, 3, get_fold, flaky, "pr_auc_ap")
    failed = [r for r in outcome.results if r["error"]]
    assert failed and all(r["mean_primary"] is None for r in failed)
    assert outcome.results[outcome.best_index]["params"]["max_depth"] < 4

    def always_failing(params, x_train, y_train, x_validation):
        raise ValueError("boom")

    with pytest.raises(SearchFailed):
        run_inner_search(candidates[:3], 3, get_fold, always_failing, "pr_auc_ap")
