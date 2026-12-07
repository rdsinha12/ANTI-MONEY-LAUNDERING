"""Dataset schema, target, hashing and ingestion checks."""

from __future__ import annotations

import pytest

from aml_pipeline.data_io import DatasetError, check_header, dataset_hashes, ingest, load_dataset, read_transactions_raw
from aml_pipeline.data_validation import validate_dataset
from aml_pipeline.fixtures import HEADER
from aml_pipeline.reproducibility import sha256_file
from conftest import make_config


def _rewrite(path, transform):
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(transform(lines)) + "\n", encoding="utf-8")


def test_duplicate_account_header_is_resolved_by_position(cfg):
    header = check_header(cfg)
    assert header["ok"]
    assert header["duplicate_raw_names"] == ["Account"]
    assert "Account.1" in header["pandas_default_mangled_names"]  # what pandas would silently do
    raw = read_transactions_raw(cfg)
    assert list(raw.columns)[1:] == header["canonical_names"]
    assert {"sender_account", "beneficiary_account"} <= set(raw.columns)
    # sender and beneficiary really are different columns of the file
    first = cfg.transactions_path.read_text(encoding="utf-8").splitlines()[1].split(",")
    assert raw.loc[0, "sender_account"] == first[2] and raw.loc[0, "beneficiary_account"] == first[4]


def test_validation_passes_and_reports_duplicates_and_hashes(cfg):
    report = validate_dataset(cfg)
    assert report["status"] in ("pass", "pass_with_warnings")
    assert report["duplicates"]["n_duplicate_candidates"] >= 5
    assert report["counts"]["n_laundering"] + report["counts"]["n_legitimate"] == report["counts"]["n_transactions"]
    assert set(report["hashes"]["files"]) == {"transactions", "accounts", "patterns"}
    assert (cfg.results_dir / "data_validation" / "validation_report.md").exists()
    assert report["accounts"]["n_transacting_accounts_missing_from_accounts_file"] == 0
    assert report["timestamps"]["n_unparseable"] == 0


def test_header_mismatch_fails_validation(cfg):
    _rewrite(cfg.transactions_path, lambda lines: [lines[0].replace("Amount Paid", "Paid Amount")] + lines[1:])
    report = validate_dataset(cfg, write=False)
    assert report["status"] == "fail"
    assert report["failures"][0]["check"] == "schema"
    with pytest.raises(DatasetError):
        read_transactions_raw(cfg)


def test_invalid_target_fails_validation_and_ingest(cfg):
    def corrupt(lines):
        parts = lines[5].split(",")
        parts[-1] = "2"
        return lines[:5] + [",".join(parts)] + lines[6:]

    _rewrite(cfg.transactions_path, corrupt)
    report = validate_dataset(cfg, write=False)
    assert report["status"] == "fail"
    assert any(check["check"] == "target_values" for check in report["failures"])
    with pytest.raises(DatasetError):
        ingest(cfg)


def test_expected_statistics_produce_discrepancy_report_not_modification(tmp_path):
    cfg = make_config(tmp_path, {"dataset": {"expected": {
        "n_transactions": 1, "n_laundering": 1, "n_legitimate": 0, "laundering_prevalence_pct": 50.0,
        "n_account_records": 1, "n_unique_transacting_accounts": 1,
        "first_timestamp": "2022-09-01 00:00:00", "last_timestamp": "2022-09-18 16:18:00",
        "prevalence_tolerance_pct": 0.000001}}})
    before = sha256_file(cfg.transactions_path)
    report = validate_dataset(cfg, write=False)
    assert report["status"] == "pass_with_warnings"
    mismatched = [row["statistic"] for row in report["expected_vs_actual"] if row["match"] is False]
    assert "n_transactions" in mismatched and "n_laundering" in mismatched
    assert sha256_file(cfg.transactions_path) == before  # raw file untouched


def test_missing_identifier_rows_are_excluded_on_structure_only(cfg):
    def blank_sender(lines):
        parts = lines[3].split(",")
        parts[2] = ""
        return lines[:3] + [",".join(parts)] + lines[4:]

    _rewrite(cfg.transactions_path, blank_sender)
    report = validate_dataset(cfg, write=False)
    assert report["missing_values"]["sender_account"] == 1
    dataset = load_dataset(cfg)
    assert dataset.meta["n_rows_structurally_invalid"] == 1
    assert dataset.n_rows == dataset.meta["n_rows_raw"] - 1
    assert 2 not in set(dataset.frame["row_id"])  # row_id 2 (third data row) was the blanked one


def test_ingest_preserves_raw_files_row_ids_and_is_cached(cfg):
    hashes_before = dataset_hashes(cfg)
    meta = ingest(cfg)
    dataset = load_dataset(cfg)
    assert dataset_hashes(cfg) == hashes_before
    assert cfg.transactions_path.read_text(encoding="utf-8").splitlines()[0] == HEADER
    assert list(dataset.frame["row_id"]) == list(range(meta["n_rows_raw"]))
    assert "is_laundering" in dataset.frame and set(dataset.y) == {0, 1}
    assert ingest(cfg)["created_at"] == meta["created_at"]  # second call reuses the cache


def test_changed_raw_file_invalidates_ingest_cache(cfg):
    first = ingest(cfg)
    _rewrite(cfg.transactions_path, lambda lines: lines[:-1])  # drop the last transaction
    second = ingest(cfg)
    assert second["fingerprint"] != first["fingerprint"]
    assert second["n_rows_raw"] == first["n_rows_raw"] - 1
