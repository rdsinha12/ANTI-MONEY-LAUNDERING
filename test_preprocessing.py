"""Fold-aware pre-processing: imputation, encoding, scaling, duplicates, leakage."""

from __future__ import annotations

import numpy as np
import pytest

from aml_pipeline.preprocessing import (
    BaseTable,
    FoldPreprocessor,
    build_base_table,
    deduplicate_training_rows,
)
from aml_pipeline.data_io import load_dataset


def _base(numeric: np.ndarray, codes: np.ndarray, groups: np.ndarray | None = None) -> BaseTable:
    return BaseTable(numeric=numeric.astype(float), numeric_names=["Amount_Paid"], codes={"payment_format": codes},
                     n_codes={"payment_format": int(codes.max()) + 2},
                     duplicate_group=np.arange(len(codes)) if groups is None else groups,
                     frequency_names=["Payment_Format_Freq"])


def test_median_imputation_is_fitted_on_training_rows_only():
    numeric = np.array([[1.0], [3.0], [np.nan], [1000.0], [np.nan]])
    base = _base(numeric, np.zeros(5, dtype=np.int64))
    train, evaluation = np.array([0, 1, 2]), np.array([3, 4])
    pre = FoldPreprocessor().fit(base, train)
    assert pre.medians_[0] == 2.0                      # median of {1, 3}; the evaluation value 1000 is ignored
    assert pre.conventional_block(base, train)[2, 0] == 2.0
    assert pre.conventional_block(base, evaluation)[1, 0] == 2.0
    assert pre.conventional_block(base, evaluation)[0, 0] == 1000.0


def test_frequency_encoding_uses_training_counts_and_unseen_maps_to_zero():
    codes = np.array([0, 0, 0, 1, 2, 2])
    base = _base(np.ones((6, 1)), codes)
    train, evaluation = np.array([0, 1, 2, 3]), np.array([4, 5])
    pre = FoldPreprocessor(unseen_value=0.0).fit(base, train)
    train_block = pre.conventional_block(base, train)
    assert np.allclose(train_block[:, 1], [0.75, 0.75, 0.75, 0.25])
    assert np.all(pre.conventional_block(base, evaluation)[:, 1] == 0.0)   # category 2 never seen in training
    # refitting with the evaluation rows included WOULD change the encoding -> proves train-only fitting matters
    leaky = FoldPreprocessor().fit(base, np.arange(6))
    assert leaky.conventional_block(base, evaluation)[0, 1] > 0.0


def test_minmax_scaler_is_fitted_on_training_matrix_and_is_invertible():
    train = np.array([[0.0, 10.0], [5.0, 10.0], [10.0, 10.0]])
    evaluation = np.array([[20.0, 12.0]])
    pre = FoldPreprocessor(scale=True, clip=False)
    pre.fit_scaler(train, ["a", "constant"])
    scaled_train, scaled_eval = pre.scale(train), pre.scale(evaluation)
    assert scaled_train.dtype == np.float32
    assert np.allclose(scaled_train[:, 0], [0.0, 0.5, 1.0])
    assert np.allclose(scaled_train[:, 1], 0.0)        # constant training column
    assert scaled_eval[0, 0] == pytest.approx(2.0)     # evaluation values are not clipped by default
    assert np.allclose(pre.inverse_scale(scaled_eval, ["a", "constant"]), evaluation)


def test_target_and_identifier_columns_cannot_enter_the_feature_matrix():
    pre = FoldPreprocessor()
    with pytest.raises(ValueError):
        pre.fit_scaler(np.zeros((3, 2)), ["Amount_Paid", "is_laundering"])
    with pytest.raises(ValueError):
        pre.fit_scaler(np.zeros((3, 2)), ["row_id", "Amount_Paid"])


def test_duplicates_are_removed_from_training_rows_only():
    groups = np.array([0, 1, 1, 2, 1, 3])              # rows 1, 2 and 4 share a composite key
    kept, removed = deduplicate_training_rows(np.array([4, 2, 0]), groups)
    assert list(kept) == [0, 2] and removed == 1       # earliest of the TRAINING rows (row 2) is kept
    # Row 1 is not in the training partition, so it neither causes nor suffers removal.
    kept_all, removed_all = deduplicate_training_rows(np.arange(6), groups)
    assert list(kept_all) == [0, 1, 3, 5] and removed_all == 2


def test_base_table_on_fixture_has_no_label_and_detects_fixture_duplicates(cfg):
    dataset = load_dataset(cfg)
    base = build_base_table(dataset.frame, cfg, dataset.meta)
    assert base.conventional_names == [
        "Amount_Received", "Amount_Paid", "Timestamp_Minutes", "Hour", "Day_Of_Week", "From_Bank_Freq",
        "To_Bank_Freq", "Sender_Account_Freq", "Beneficiary_Account_Freq", "Receiving_Currency_Freq",
        "Payment_Currency_Freq", "Payment_Format_Freq"]
    assert not any("launder" in name.lower() for name in base.conventional_names)
    _, removed = deduplicate_training_rows(np.arange(dataset.n_rows), base.duplicate_group)
    assert removed >= 5                                # the fixture plants 5 exact duplicates
    hours = base.numeric[:, base.numeric_names.index("Hour")]
    assert hours.min() >= 0 and hours.max() <= 23
    minutes = base.numeric[:, base.numeric_names.index("Timestamp_Minutes")]
    assert np.all(np.diff(minutes) >= 0)               # fixture rows are time-ordered


def test_preprocessor_state_round_trips(tmp_path):
    codes = np.array([0, 1, 1, 2])
    base = _base(np.array([[1.0], [2.0], [np.nan], [4.0]]), codes)
    pre = FoldPreprocessor().fit(base, np.arange(4))
    pre.fit_scaler(pre.conventional_block(base, np.arange(4)), base.conventional_names)
    pre.save(tmp_path, "outer", extra={"fold": "repeat1_fold1"})
    loaded = FoldPreprocessor.load(tmp_path, "outer")
    block = pre.conventional_block(base, np.arange(4))
    assert np.allclose(loaded.scale(loaded.conventional_block(base, np.arange(4))), pre.scale(block))
