"""Raw dataset access and compact ingestion.

The raw CSV/TXT files are opened read-only and are never renamed, rewritten or
moved.  Ingestion produces a compact Parquet copy with integer-coded
identifiers (a pure, label-free relabelling) so that the multi-million-row
table fits comfortably in memory during cross-validation.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from aml_pipeline.config import Config
from aml_pipeline.reproducibility import (
    atomic_write_json,
    atomic_write_parquet,
    fingerprint,
    get_logger,
    load_if_valid,
    sha256_file,
    stable_hash,
    utc_now,
)

log = get_logger("data_io")

TEXT_COLUMNS = (
    "timestamp", "from_bank", "sender_account", "to_bank", "beneficiary_account",
    "receiving_currency", "payment_currency", "payment_format",
)
AMOUNT_COLUMNS = ("amount_received", "amount_paid")
LABEL_COLUMN = "is_laundering"
EXPECTED_CANONICAL = TEXT_COLUMNS[:5] + ("amount_received", "receiving_currency", "amount_paid",
                                        "payment_currency", "payment_format", LABEL_COLUMN)


class DatasetError(RuntimeError):
    """Raised when the raw dataset cannot be used as configured."""


def canonical_names(cfg: Config) -> list[str]:
    return [str(col["name"]) for col in cfg.get("dataset.columns")]


def configured_raw_header(cfg: Config) -> list[str]:
    return [str(col["raw"]) for col in cfg.get("dataset.columns")]


def read_raw_header(path: Path) -> list[str]:
    """Return the header row exactly as written in the file (duplicates preserved)."""
    with open(path, "r", encoding="utf-8", newline="") as handle:
        return next(csv.reader(handle))


def check_header(cfg: Config) -> dict[str, Any]:
    """Compare the raw header with the configured positional mapping.

    The transactions file names two different columns ``Account``; pandas would
    silently rename the second one to ``Account.1``.  The pipeline therefore
    never relies on header names: it verifies them here and then assigns the
    configured canonical names by position.
    """
    raw = read_raw_header(cfg.transactions_path)
    expected = configured_raw_header(cfg)
    duplicates = sorted({name for name in raw if raw.count(name) > 1})
    pandas_default = list(pd.read_csv(cfg.transactions_path, nrows=0).columns)
    mismatches = [
        {"position": i, "expected": exp, "actual": raw[i] if i < len(raw) else None}
        for i, exp in enumerate(expected)
        if i >= len(raw) or raw[i].strip() != exp
    ]
    return {
        "raw_header": raw,
        "configured_header": expected,
        "canonical_names": canonical_names(cfg),
        "duplicate_raw_names": duplicates,
        "pandas_default_mangled_names": pandas_default,
        "n_columns_match": len(raw) == len(expected),
        "mismatches": mismatches,
        "ok": len(raw) == len(expected) and not mismatches,
    }


def read_transactions_raw(cfg: Config) -> pd.DataFrame:
    """Read the raw transactions file in chunks with canonical, position-based names.

    Every column is read as text so that leading zeros in bank identifiers are
    preserved and malformed numeric values can be counted rather than crash the
    parser.  Only the empty string is treated as missing.
    """
    header = check_header(cfg)
    if not header["ok"]:
        raise DatasetError(
            "Raw transactions header does not match dataset.columns in the configuration: "
            f"{header['mismatches'] or 'column count differs'}"
        )
    names = canonical_names(cfg)
    chunks = []
    reader = pd.read_csv(
        cfg.transactions_path,
        header=0,
        names=names,
        dtype=str,
        keep_default_na=False,
        na_values=[""],
        chunksize=int(cfg.get("dataset.chunk_rows")),
        encoding="utf-8",
    )
    for chunk in reader:
        chunks.append(chunk)
    frame = pd.concat(chunks, ignore_index=True)
    frame.insert(0, "row_id", np.arange(len(frame), dtype=np.int64))
    return frame


def dataset_hashes(cfg: Config) -> dict[str, Any]:
    """SHA-256 of each raw file plus a combined dataset hash."""
    files = {
        "transactions": cfg.transactions_path,
        "accounts": cfg.accounts_path,
        "patterns": cfg.patterns_path,
    }
    out: dict[str, Any] = {"files": {}}
    for role, path in files.items():
        if not path.is_file():
            raise DatasetError(f"Dataset file for role '{role}' not found: {path}")
        out["files"][role] = {
            "name": path.name,
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
    out["combined_sha256"] = stable_hash({r: v["sha256"] for r, v in out["files"].items()})
    return out


def node_keys(frame: pd.DataFrame, node_key: str) -> tuple[pd.Series, pd.Series]:
    """Sender / beneficiary node keys under the configured node definition."""
    if node_key == "account":
        return frame["sender_account"], frame["beneficiary_account"]
    sender = frame["from_bank"] + "|" + frame["sender_account"]
    beneficiary = frame["to_bank"] + "|" + frame["beneficiary_account"]
    return sender, beneficiary


def _encode(values: pd.Series, categories: np.ndarray) -> np.ndarray:
    """Integer codes of ``values`` in the sorted ``categories`` (missing -> -1)."""
    return pd.Categorical(values, categories=categories).codes.astype(np.int32)


def _sorted_unique(*series: pd.Series) -> np.ndarray:
    merged = pd.concat([s.dropna() for s in series], ignore_index=True)
    return np.sort(pd.unique(merged).astype(object))


@dataclass
class Dataset:
    """Compact transaction table restricted to structurally valid rows."""

    frame: pd.DataFrame
    meta: dict[str, Any]

    @property
    def dataset_hash(self) -> str:
        return str(self.meta["dataset_hashes"]["combined_sha256"])

    @property
    def n_accounts(self) -> int:
        return int(self.meta["n_account_codes"])

    @property
    def n_rows(self) -> int:
        return len(self.frame)

    @property
    def y(self) -> np.ndarray:
        return self.frame["is_laundering"].to_numpy(dtype=np.int8)


def _processed_paths(cfg: Config) -> dict[str, Path]:
    base = cfg.processed_dir
    return {
        "transactions": base / "transactions.parquet",
        "meta": base / "ingest_meta.json",
        "accounts": base / "dictionary_accounts.parquet",
        "banks": base / "dictionary_banks.parquet",
        "currencies": base / "dictionary_currencies.parquet",
        "formats": base / "dictionary_payment_formats.parquet",
        "excluded": base / "structurally_invalid_rows.parquet",
    }


def ingest(cfg: Config, hashes: dict[str, Any] | None = None, force: bool = False) -> dict[str, Any]:
    """Create (or reuse) the compact Parquet copy of the transactions file."""
    hashes = hashes or dataset_hashes(cfg)
    paths = _processed_paths(cfg)
    dataset_settings = cfg.section("dataset")
    dataset_settings.pop("sample", None)   # sampling happens after ingestion and must not invalidate the Parquet copy
    settings = {"dataset": dataset_settings, "paths": {
        k: cfg.get(f"paths.{k}") for k in ("transactions_file", "accounts_file", "patterns_file")}}
    fp = fingerprint("ingest", hashes["combined_sha256"], {"profile": cfg.profile}, settings)
    if not force:
        cached = load_if_valid(paths["meta"], fp, tuple(p for k, p in paths.items() if k not in ("meta", "excluded")))
        if cached is not None:
            log.info("Reusing ingested dataset at %s", paths["transactions"])
            return cached

    log.info("Ingesting raw transactions from %s", cfg.transactions_path)
    raw = read_transactions_raw(cfg)
    labels = raw[LABEL_COLUMN]
    invalid_labels = ~labels.isin(["0", "1"])
    if bool(invalid_labels.any()):
        examples = raw.loc[invalid_labels, ["row_id", LABEL_COLUMN]].head(5).to_dict("records")
        raise DatasetError(
            f"{int(invalid_labels.sum())} rows have a target outside {{0, 1}} (examples: {examples}). "
            "The supervised target cannot be repaired by the pipeline."
        )

    sender_key, beneficiary_key = node_keys(raw, str(cfg.get("dataset.node_key")))
    accounts = _sorted_unique(sender_key, beneficiary_key)
    banks = _sorted_unique(raw["from_bank"], raw["to_bank"])
    currencies = _sorted_unique(raw["receiving_currency"], raw["payment_currency"])
    formats = _sorted_unique(raw["payment_format"])

    out = pd.DataFrame({"row_id": raw["row_id"].to_numpy()})
    out["timestamp"] = pd.to_datetime(raw["timestamp"], format=str(cfg.get("dataset.timestamp_format")), errors="coerce")
    out["from_bank_code"] = _encode(raw["from_bank"], banks)
    out["to_bank_code"] = _encode(raw["to_bank"], banks)
    out["sender_id"] = _encode(sender_key, accounts)
    out["beneficiary_id"] = _encode(beneficiary_key, accounts)
    out["receiving_currency_code"] = _encode(raw["receiving_currency"], currencies)
    out["payment_currency_code"] = _encode(raw["payment_currency"], currencies)
    out["payment_format_code"] = _encode(raw["payment_format"], formats)
    for column in AMOUNT_COLUMNS:
        out[column] = pd.to_numeric(raw[column], errors="coerce").astype(np.float64)
    out[LABEL_COLUMN] = labels.astype(np.int8).to_numpy()
    # Structural validity uses identifiers only - never the label or any statistic (proposal 7.3).
    out["structurally_valid"] = (out["sender_id"] >= 0) & (out["beneficiary_id"] >= 0)

    n_invalid = int((~out["structurally_valid"]).sum())
    cfg.processed_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_parquet(paths["transactions"], out)
    atomic_write_parquet(paths["excluded"], out.loc[~out["structurally_valid"], ["row_id"]])
    for key, values in (("accounts", accounts), ("banks", banks), ("currencies", currencies), ("formats", formats)):
        atomic_write_parquet(paths[key], pd.DataFrame({"code": np.arange(len(values), dtype=np.int32),
                                                      "value": pd.Series(values, dtype="object").astype(str)}))
    meta = {
        "status": "complete",
        "fingerprint": fp,
        "created_at": utc_now(),
        "run_profile": cfg.profile,
        "dataset_hashes": hashes,
        "node_key": cfg.get("dataset.node_key"),
        "n_rows_raw": int(len(out)),
        "n_rows_structurally_invalid": n_invalid,
        "n_rows_model_population": int(len(out) - n_invalid),
        "n_laundering": int(out.loc[out["structurally_valid"], LABEL_COLUMN].sum()),
        "n_account_codes": int(len(accounts)),
        "n_bank_codes": int(len(banks)),
        "n_currency_codes": int(len(currencies)),
        "n_payment_format_codes": int(len(formats)),
        "n_unparseable_timestamps": int(out["timestamp"].isna().sum()),
        "n_missing_amount_received": int(out["amount_received"].isna().sum()),
        "n_missing_amount_paid": int(out["amount_paid"].isna().sum()),
        "columns": list(out.columns),
        "source_transactions_file": cfg.transactions_path.name,
    }
    atomic_write_json(paths["meta"], meta)
    log.info("Ingested %d rows (%d structurally invalid excluded) -> %s", len(out), n_invalid, paths["transactions"])
    return meta


def load_dataset(cfg: Config, hashes: dict[str, Any] | None = None) -> Dataset:
    """Load the model population (structurally valid rows) as a :class:`Dataset`.

    The raw file hashes are recomputed on every call, so a changed raw file
    invalidates the Parquet copy and, through the dataset hash, every
    downstream cached artifact.
    """
    hashes = hashes or dataset_hashes(cfg)
    meta = ingest(cfg, hashes)
    frame = pd.read_parquet(_processed_paths(cfg)["transactions"])
    frame = frame.loc[frame["structurally_valid"]].drop(columns=["structurally_valid"]).reset_index(drop=True)
    return Dataset(frame=frame, meta=meta)


def load_dictionary(cfg: Config, name: str) -> pd.DataFrame:
    """Load a code -> raw value dictionary (``accounts``, ``banks``, ``currencies``, ``formats``)."""
    return pd.read_parquet(_processed_paths(cfg)[name])
