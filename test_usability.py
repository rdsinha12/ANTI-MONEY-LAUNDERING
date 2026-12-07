"""Run-time helpers: design-deviation labelling, keep-awake, progress estimate."""

from __future__ import annotations

import sys

import pandas as pd
import pytest

from aml_pipeline.nested_cv import Experiment
from aml_pipeline.pipeline import progress_estimate
from aml_pipeline.reporting import design_deviations
from aml_pipeline.reproducibility import keep_system_awake
from conftest import make_config

PROPOSAL_DESIGN = {"cv": {"outer_splits": 5, "outer_repeats": 3, "repeat_seeds": [2026, 2027, 2028], "inner_splits": 3},
                   "search": {"n_iter": 30}, "graph": {"betweenness": {"k_pivots": 1000}}}


@pytest.mark.integration
def test_proposal_design_has_no_deviation_and_reduced_design_lists_each_one(tmp_path):
    proposal = Experiment(make_config(tmp_path / "a", PROPOSAL_DESIGN))
    assert design_deviations(proposal.cfg, proposal) == []
    reduced = Experiment(make_config(tmp_path / "b", {
        **PROPOSAL_DESIGN, "search": {"n_iter": 10},
        "dataset": {"sample": {"fraction": 0.5, "seed": 1, "graph_scope": "full_minus_evaluation"}}}))
    deviations = design_deviations(reduced.cfg, reduced)
    assert len(deviations) == 2
    assert deviations[0].startswith("stratified 50% row sample") and "search.n_iter = 10 (proposal: 30)" in deviations[1]


def test_keep_awake_is_scoped_to_the_block():
    with keep_system_awake(enabled=False) as active:
        assert active is False
    with keep_system_awake(enabled=True) as active:
        assert active is (sys.platform == "win32")


def test_progress_estimate_extrapolates_from_comparable_completed_units():
    class FakeExperiment:
        units = {("f1", "conventional", "none", "lightgbm"): 100.0, ("f1", "graph", "smote", "lightgbm"): 300.0}

        def load_unit(self, tag, feature_set, imbalance, learner):
            seconds = self.units.get((tag, feature_set, imbalance, learner))
            return None if seconds is None else {"timings": {"search_seconds": seconds - 10, "final_fit_seconds": 10}}

    rows = [("f1", "conventional", "none", "lightgbm", "complete"), ("f1", "graph", "smote", "lightgbm", "complete"),
            ("f2", "graph", "smote", "lightgbm", "missing"),          # exact match: 300 s
            ("f2", "conventional", "adasyn", "lightgbm", "missing"),   # normalised 100 s x 2 = 200 s
            ("f2", "graph", "none", "catboost", "missing")]            # no comparable unit
    table = pd.DataFrame(rows, columns=["fold_tag", "feature_set", "imbalance", "learner", "state"])
    progress = progress_estimate(FakeExperiment(), table)
    assert progress["n_complete"] == 2 and progress["n_remaining"] == 3 and progress["n_without_estimate"] == 1
    assert progress["compute_hours_done"] == round(400 / 3600, 3)
    assert progress["estimated_hours_remaining"] == round(500 / 3600, 1)
