"""Configuration switches that change the data flow: graph policy for inner folds, history indicator."""

from __future__ import annotations

import numpy as np
import pytest

from aml_pipeline.graph_features import COMBINED_HISTORY, SENDER_HISTORY
from aml_pipeline.nested_cv import Experiment
from aml_pipeline.reproducibility import read_json
from conftest import make_config

pytestmark = pytest.mark.integration

SMALL_CV = {"cv": {"outer_splits": 2, "outer_repeats": 1, "repeat_seeds": [2026], "inner_splits": 2}}


def test_strict_policy_builds_one_graph_per_inner_training_fold(tmp_path):
    cfg = make_config(tmp_path, {**SMALL_CV, "graph": {"inner_fold_policy": "inner_train_graph"}})
    exp = Experiment(cfg)
    outer = exp.outer_folds[0]
    scopes = exp.build_scopes(outer)
    audit = read_json(cfg.artifacts_dir / "audit" / f"{outer.tag}_leakage_audit.json")
    assert set(scopes) == {"outer", "inner1", "inner2"}
    for name, scope in scopes.items():
        assert audit["scopes"][name]["graph_built_from_scope"] == name
        assert audit["scopes"][name]["graph_contains_only_this_scopes_training_rows"] is True
        assert (cfg.artifacts_dir / "features" / outer.tag / f"graph_features_{name}.parquet").exists()
        # the graph's node set is exactly the accounts of this scope's (deduplicated) training rows
        accounts = np.unique(np.concatenate([exp.sender[scope.train_rows], exp.beneficiary[scope.train_rows]]))
        assert np.array_equal(scope.node_table["account_code"].to_numpy(), accounts)
    # every training row has graph history; some evaluation rows may not (documented asymmetry, D-02)
    column = scopes["outer"].names.index(SENDER_HISTORY)
    assert np.all(scopes["inner1"].x_train[:, column] == scopes["inner1"].x_train[0, column])
    assert not np.array_equal(scopes["inner1"].node_table["account_code"].to_numpy(),
                              scopes["outer"].node_table["account_code"].to_numpy())


def test_proposal_literal_policy_reuses_the_outer_graph_and_is_flagged_in_the_audit(tmp_path):
    cfg = make_config(tmp_path, {**SMALL_CV, "graph": {"inner_fold_policy": "outer_train_graph"}})
    exp = Experiment(cfg)
    outer = exp.outer_folds[0]
    scopes = exp.build_scopes(outer)
    audit = read_json(cfg.artifacts_dir / "audit" / f"{outer.tag}_leakage_audit.json")
    assert audit["graph_inner_fold_policy"] == "outer_train_graph"
    assert audit["outer_test_rows_in_outer_training"] == 0            # outer test fold is still clean
    for name in ("inner1", "inner2"):
        record = audit["scopes"][name]
        assert record["graph_built_from_scope"] == "outer"
        assert record["graph_contains_only_this_scopes_training_rows"] is False
        assert record["n_inner_validation_rows_inside_graph"] > 0     # the leakage is measured, not denied
        assert "inner-validation transactions contribute" in record["leakage_note"]
        assert scopes[name].node_table is scopes["outer"].node_table
        assert not (cfg.artifacts_dir / "features" / outer.tag / f"graph_features_{name}.parquet").exists()
        # pre-processing is still fitted on the inner training fold only
        assert record["preprocessing_fitted_on"] == "training rows of this scope only"


def test_policy_change_invalidates_unit_fingerprints(tmp_path):
    strict = Experiment(make_config(tmp_path / "a", {**SMALL_CV, "graph": {"inner_fold_policy": "inner_train_graph"}}))
    literal = Experiment(make_config(tmp_path / "b", {**SMALL_CV, "graph": {"inner_fold_policy": "outer_train_graph"}}))
    key = (strict.outer_folds[0].tag, "graph", "none", "lightgbm", None)
    assert strict.dataset_hash == literal.dataset_hash                # same deterministic fixture
    assert strict.single_fingerprint(*key) != literal.single_fingerprint(*key)


def test_combined_history_indicator_emits_the_single_literal_column(tmp_path):
    cfg = make_config(tmp_path, {**SMALL_CV, "graph": {"history_indicator": "combined"}})
    exp = Experiment(cfg)
    scope = exp.build_scope(exp.outer_folds[0].tag, "outer", exp.outer_folds[0].train_rows, exp.outer_folds[0].test_rows)
    assert scope.names[-1] == COMBINED_HISTORY and SENDER_HISTORY not in scope.names
    assert len(scope.names) == 12 + 12 + 1                             # conventional + graph + one indicator
    # In original units the indicator is 1/0.  It is constant (1) in training, so uniform min-max scaling maps
    # it to 0 (history) / -1 (no history) in model-input space.
    original = scope.preprocessor.inverse_scale(scope.x_eval[:, [-1]], [COMBINED_HISTORY])
    assert set(np.unique(np.round(original))) <= {0.0, 1.0}
    assert np.all(scope.preprocessor.inverse_scale(scope.x_train[:, [-1]], [COMBINED_HISTORY]) == 1.0)
    assert set(np.unique(scope.x_eval[:, -1])) <= {0.0, -1.0}
    assert exp.feature_names_for(exp.outer_folds[0].tag, "graph")[-1] == COMBINED_HISTORY
