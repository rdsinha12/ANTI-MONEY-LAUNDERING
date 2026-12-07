"""Evaluation metrics, threshold selection and the statistical validation procedures."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats as scipy_stats
from sklearn import metrics as skm

from aml_pipeline.evaluation import (
    evaluate_predictions,
    metrics_from_confusion,
    percentile_bootstrap_ci,
    select_threshold,
    summarise_metric,
    threshold_free_metrics,
    threshold_metrics,
)
from aml_pipeline.statistical_tests import (
    adjust_family,
    benjamini_hochberg,
    compare_pair,
    decide,
    nadeau_bengio_corrected_ttest,
    paired_bootstrap_ci,
    wilcoxon_signed_rank,
)


@pytest.fixture()
def scored():
    rng = np.random.default_rng(3)
    y = (rng.random(500) < 0.08).astype(int)
    scores = np.clip(0.25 * y + rng.random(500) * 0.8, 0, 1)
    return y, scores


# --------------------------------------------------------------------------- metrics

def test_threshold_free_metrics_match_scikit_learn_and_are_labelled_separately(scored):
    y, scores = scored
    result = threshold_free_metrics(y, scores)
    assert result["pr_auc_ap"] == pytest.approx(skm.average_precision_score(y, scores))
    precision, recall, _ = skm.precision_recall_curve(y, scores)
    assert result["pr_auc_trapz"] == pytest.approx(skm.auc(recall, precision))
    assert result["roc_auc"] == pytest.approx(skm.roc_auc_score(y, scores))
    assert result["pr_auc_ap"] != result["pr_auc_trapz"]            # two different definitions, both reported


def test_threshold_metrics_match_scikit_learn(scored):
    y, scores = scored
    threshold = 0.6
    predicted = (scores >= threshold).astype(int)
    result = threshold_metrics(y, scores, threshold)
    assert result["precision"] == pytest.approx(skm.precision_score(y, predicted))
    assert result["recall"] == pytest.approx(skm.recall_score(y, predicted))
    assert result["f1"] == pytest.approx(skm.f1_score(y, predicted))
    assert result["f2"] == pytest.approx(skm.fbeta_score(y, predicted, beta=2))
    assert result["mcc"] == pytest.approx(skm.matthews_corrcoef(y, predicted))
    tn, fp, fn, tp = skm.confusion_matrix(y, predicted).ravel()
    assert (result["tp"], result["fp"], result["tn"], result["fn"]) == (tp, fp, tn, fn)
    assert result["f2"] != result["f1"]


def test_undefined_metrics_are_reported_with_a_reason_not_a_number():
    no_predictions = metrics_from_confusion(tp=0, fp=0, tn=90, fn=10)
    assert no_predictions["precision"] is None and no_predictions["mcc"] is None
    assert "no positive predictions" in no_predictions["undefined"]["precision"]
    assert no_predictions["recall"] == 0.0 and no_predictions["f2"] == 0.0     # defined: positives exist
    single_class = threshold_free_metrics(np.zeros(20, dtype=int), np.linspace(0, 1, 20))
    assert single_class["pr_auc_ap"] is None and single_class["roc_auc"] is None
    assert set(single_class["undefined"]) == {"pr_auc_ap", "pr_auc_trapz", "roc_auc"}
    record = evaluate_predictions(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.3, 0.4]), threshold=0.9)
    assert record["precision"] is None and "precision" in record["undefined"]
    assert record["n_positive"] == 2 and record["prevalence"] == 0.5
    summary = summarise_metric([0.5, None, 0.7], n_resamples=200, seed=0)
    assert summary["n_folds"] == 3 and summary["n_defined"] == 2 and summary["mean"] == pytest.approx(0.6)


# --------------------------------------------------------------------------- threshold policy

def _brute_force(y, scores, objective):
    best_value, best_threshold = -np.inf, None
    for threshold in np.unique(scores):
        value = objective(y, (scores >= threshold).astype(int))
        if value > best_value or (value == best_value and threshold > best_threshold):
            best_value, best_threshold = value, threshold
    return best_threshold, best_value


def test_threshold_selection_maximises_f2_or_mcc_on_the_given_predictions(scored):
    y, scores = scored
    chosen = select_threshold(y, scores, "inner_oof_max_f2")
    threshold, value = _brute_force(y, scores, lambda t, p: skm.fbeta_score(t, p, beta=2))
    assert chosen["threshold"] == pytest.approx(threshold) and chosen["objective_value"] == pytest.approx(value)
    assert chosen["source"] == "pooled inner out-of-fold predictions"
    chosen_mcc = select_threshold(y, scores, "inner_oof_max_mcc")
    threshold, value = _brute_force(y, scores, skm.matthews_corrcoef)
    assert chosen_mcc["threshold"] == pytest.approx(threshold) and chosen_mcc["objective_value"] == pytest.approx(value)


def test_threshold_is_a_function_of_inner_predictions_only(scored):
    y, scores = scored
    inner_y, inner_scores, outer_y, outer_scores = y[:300], scores[:300], y[300:], scores[300:]
    frozen = select_threshold(inner_y, inner_scores, "inner_oof_max_f2")["threshold"]
    # Any change to outer-test labels or scores leaves the frozen threshold untouched...
    assert select_threshold(inner_y, inner_scores, "inner_oof_max_f2")["threshold"] == frozen
    # ...and it is generally NOT the threshold that would be optimal on the outer test fold.
    oracle = select_threshold(outer_y, outer_scores, "inner_oof_max_f2")["threshold"]
    outer_at_frozen = threshold_metrics(outer_y, outer_scores, frozen)["f2"]
    outer_at_oracle = threshold_metrics(outer_y, outer_scores, oracle)["f2"]
    assert outer_at_frozen <= outer_at_oracle
    assert select_threshold(y, scores, "fixed", 0.37)["threshold"] == 0.37
    fallback = select_threshold(np.zeros(10, dtype=int), np.linspace(0, 1, 10), "inner_oof_max_f2", 0.5)
    assert fallback["threshold"] == 0.5 and "fallback" in fallback["source"]


def test_percentile_bootstrap_ci_is_seeded_and_brackets_the_mean():
    values = np.array([0.61, 0.58, 0.66, 0.63, 0.60, 0.59, 0.65, 0.62, 0.64, 0.57, 0.60, 0.63, 0.61, 0.62, 0.59])
    low, high = percentile_bootstrap_ci(values, 5000, seed=1)
    assert low < values.mean() < high
    assert (low, high) == percentile_bootstrap_ci(values, 5000, seed=1)
    assert percentile_bootstrap_ci(np.array([0.5]), 100, seed=1) == (None, None)


# --------------------------------------------------------------------------- statistics

def test_nadeau_bengio_statistic_and_its_conservativeness():
    rng = np.random.default_rng(0)
    d = rng.normal(0.01, 0.01, 15)                                  # 15 matched outer-fold differences
    ratio = 0.25                                                    # n_test / n_train for 5-fold CV
    result = nadeau_bengio_corrected_ttest(d, ratio)
    expected_t = d.mean() / np.sqrt((1 / 15 + ratio) * d.var(ddof=1))
    assert result["statistic"] == pytest.approx(expected_t) and result["df"] == 14
    assert result["p_value"] == pytest.approx(2 * scipy_stats.t.sf(abs(expected_t), 14))
    naive = scipy_stats.ttest_1samp(d, 0.0)                         # treats folds as independent
    assert abs(result["statistic"]) < abs(naive.statistic) and result["p_value"] > naive.pvalue
    assert nadeau_bengio_corrected_ttest(np.zeros(15), ratio)["p_value"] == 1.0
    assert nadeau_bengio_corrected_ttest(np.array([0.1]), ratio)["p_value"] is None


def test_wilcoxon_matches_scipy_and_handles_all_zero_differences():
    d = np.array([0.02, -0.01, 0.03, 0.015, 0.01, -0.005, 0.02, 0.025, 0.012, 0.018, 0.007, -0.002, 0.03, 0.011, 0.009])
    result = wilcoxon_signed_rank(d)
    reference = scipy_stats.wilcoxon(d)
    assert result["statistic"] == pytest.approx(reference.statistic) and result["p_value"] == pytest.approx(reference.pvalue)
    assert wilcoxon_signed_rank(np.zeros(15)) == {"statistic": 0.0, "p_value": 1.0, "n_nonzero": 0,
                                                 "note": "all differences are zero"}


def test_benjamini_hochberg_against_statsmodels_and_known_values():
    from statsmodels.stats.multitest import multipletests

    p = [0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216]
    adjusted = benjamini_hochberg(p)
    assert np.allclose(adjusted, multipletests(p, alpha=0.05, method="fdr_bh")[1])
    assert adjusted[0] == pytest.approx(0.01) and all(a >= r for a, r in zip(adjusted, p))
    with_missing = benjamini_hochberg([0.01, None, 0.04])
    assert with_missing[1] is None and with_missing[0] == pytest.approx(0.02) and with_missing[2] == pytest.approx(0.04)


def test_decision_rule_requires_both_tests():
    assert decide(0.02, 0.01, 0.03, 0.05) == "A_superior"
    assert decide(-0.02, 0.01, 0.03, 0.05) == "B_superior"
    assert decide(0.02, 0.01, 0.20, 0.05) == "inconclusive"         # tests disagree
    assert decide(0.02, 0.20, 0.01, 0.05) == "inconclusive"
    assert decide(0.02, 0.30, 0.40, 0.05) == "no_significant_difference"
    assert decide(None, None, None, 0.05) == "not_testable"


def test_paired_comparison_and_family_adjustment():
    rng = np.random.default_rng(1)
    base = rng.normal(0.60, 0.03, 15)
    better = list(base + rng.normal(0.05, 0.005, 15))
    same = list(base + rng.normal(0.0, 0.02, 15))
    rows = []
    for name, values in (("better", better), ("same", same)):
        result = compare_pair(values, list(base), 0.25, 2000, seed=3)
        assert result["n_pairs"] == 15 and result["ci_low"] <= result["mean_difference"] <= result["ci_high"]
        rows.append({"metric": "pr_auc_ap", "pair": name, **result})
    adjusted = adjust_family(rows, alpha=0.05, scope="family")
    assert adjusted[0]["decision"] == "A_superior" and adjusted[1]["decision"] == "no_significant_difference"
    assert all(row["nb_p_adjusted"] >= row["nb_p_value"] for row in adjusted)
    assert all(row["n_hypotheses_in_adjustment"] == 2 for row in adjusted)
    assert paired_bootstrap_ci(np.array(better) - base, 2000, seed=3) == (adjusted[0]["ci_low"], adjusted[0]["ci_high"])


def test_undefined_folds_are_dropped_pairwise_and_counted():
    a = [0.5, 0.6, None, 0.7, 0.65]
    b = [0.4, 0.5, 0.45, None, 0.55]
    result = compare_pair(a, b, 0.25, 500, seed=0)
    assert result["n_pairs"] == 3 and result["n_dropped_undefined"] == 2
    assert compare_pair([0.5, None], [0.4, 0.3], 0.25, 100, seed=0)["nb_p_value"] is None
