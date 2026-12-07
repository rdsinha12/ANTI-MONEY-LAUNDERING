"""Fold-aware pre-processing (proposal section 7.3).

Components and where they are fitted:

* median imputer (numeric), frequency encoder (categorical) and min-max scaler
  are fitted on a *training partition only* and then applied to the matching
  evaluation partition (inner-trained -> inner validation, outer-trained ->
  outer test);
* duplicate removal on the composite key is applied to training partitions
  only - evaluation rows are never removed;
* the label never enters any of these components.

Row-local, label-free derivations (calendar features of a timestamp) carry no
fitted state and are computed once for the whole table.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from aml_pipeline.config import Config
from aml_pipeline.reproducibility import atomic_save_npz, atomic_write_json, load_npz, read_json

NUMERIC_NAMES = {"amount_received": "Amount_Received", "amount_paid": "Amount_Paid"}
TIME_NAMES = {
    "timestamp_minutes": "Timestamp_Minutes",
    "hour": "Hour",
    "day_of_week": "Day_Of_Week",
    "day_of_month": "Day_Of_Month",
    "minute_of_day": "Minute_Of_Day",
}
#: frequency-encoded attribute -> (integer-code column in the ingested table, feature name)
FREQUENCY_SOURCES = {
    "from_bank": ("from_bank_code", "From_Bank_Freq"),
    "to_bank": ("to_bank_code", "To_Bank_Freq"),
    "sender_account": ("sender_id", "Sender_Account_Freq"),
    "beneficiary_account": ("beneficiary_id", "Beneficiary_Account_Freq"),
    "receiving_currency": ("receiving_currency_code", "Receiving_Currency_Freq"),
    "payment_currency": ("payment_currency_code", "Payment_Currency_Freq"),
    "payment_format": ("payment_format_code", "Payment_Format_Freq"),
}
#: Columns that must never appear in a feature matrix (target and identifiers).
FORBIDDEN_FEATURE_NAMES = ("is_laundering", "Is Laundering", "row_id", "label", "target")


def time_feature(timestamps: pd.Series, name: str) -> np.ndarray:
    """Row-local calendar feature of a timestamp column (NaN where the timestamp is missing)."""
    if name == "timestamp_minutes":
        seconds = timestamps.to_numpy(dtype="datetime64[s]").astype(np.int64)  # NaT -> int64 min, masked below
        minutes = seconds.astype(np.float64) / 60.0
        minutes[timestamps.isna().to_numpy()] = np.nan
        return minutes
    accessor = timestamps.dt
    if name == "hour":
        return accessor.hour.to_numpy(dtype=np.float64)
    if name == "day_of_week":
        return accessor.dayofweek.to_numpy(dtype=np.float64)
    if name == "day_of_month":
        return accessor.day.to_numpy(dtype=np.float64)
    if name == "minute_of_day":
        return (accessor.hour * 60 + accessor.minute).to_numpy(dtype=np.float64)
    raise ValueError(f"Unknown time feature '{name}'")


@dataclass
class BaseTable:
    """Label-free, state-free per-row inputs shared by every fold."""

    numeric: np.ndarray                 # (n, p) raw numeric + calendar columns, NaN = missing
    numeric_names: list[str]
    codes: dict[str, np.ndarray]        # frequency-encoded attribute -> integer codes
    n_codes: dict[str, int]             # attribute -> number of distinct codes in the dictionary
    duplicate_group: np.ndarray         # id of the composite-key group of every row
    frequency_names: list[str] = field(default_factory=list)

    @property
    def conventional_names(self) -> list[str]:
        return self.numeric_names + self.frequency_names


def build_base_table(frame: pd.DataFrame, cfg: Config, meta: dict[str, Any]) -> BaseTable:
    """Assemble the label-free base inputs from the ingested transaction table."""
    columns: list[np.ndarray] = []
    names: list[str] = []
    for column in cfg.get("preprocessing.numeric_features"):
        columns.append(frame[column].to_numpy(dtype=np.float64))
        names.append(NUMERIC_NAMES[column])
    for name in cfg.get("preprocessing.time_features"):
        columns.append(time_feature(frame["timestamp"], name))
        names.append(TIME_NAMES[name])
    code_sizes = {
        "from_bank_code": meta["n_bank_codes"], "to_bank_code": meta["n_bank_codes"],
        "sender_id": meta["n_account_codes"], "beneficiary_id": meta["n_account_codes"],
        "receiving_currency_code": meta["n_currency_codes"], "payment_currency_code": meta["n_currency_codes"],
        "payment_format_code": meta["n_payment_format_codes"],
    }
    codes: dict[str, np.ndarray] = {}
    n_codes: dict[str, int] = {}
    freq_names: list[str] = []
    for attribute in cfg.get("preprocessing.frequency_encoded"):
        source, feature_name = FREQUENCY_SOURCES[attribute]
        codes[attribute] = frame[source].to_numpy(dtype=np.int64)
        n_codes[attribute] = int(code_sizes[source])
        freq_names.append(feature_name)
    key = list(cfg.get("preprocessing.duplicate_key"))
    groups = frame.groupby(key, sort=False, dropna=False).ngroup().to_numpy(dtype=np.int64)
    return BaseTable(numeric=np.column_stack(columns), numeric_names=names, codes=codes, n_codes=n_codes,
                     duplicate_group=groups, frequency_names=freq_names)


def deduplicate_training_rows(rows: np.ndarray, duplicate_group: np.ndarray) -> tuple[np.ndarray, int]:
    """Drop composite-key duplicates *within* a training partition, keeping the earliest row.

    ``rows`` are positional indices into the model population (ascending
    ``row_id`` order is preserved).  Duplicate status is evaluated only among
    the given rows, so an evaluation row can never cause - or suffer - removal.
    """
    ordered = np.sort(np.asarray(rows))
    keep = ~pd.Series(duplicate_group[ordered]).duplicated(keep="first").to_numpy()
    return ordered[keep], int((~keep).sum())


class FoldPreprocessor:
    """Median imputer + frequency encoder + min-max scaler fitted on one training partition."""

    def __init__(self, unseen_value: float = 0.0, scale: bool = True, clip: bool = False) -> None:
        self.unseen_value = float(unseen_value)
        self.scale_enabled = bool(scale)
        self.clip = bool(clip)
        self.medians_: np.ndarray | None = None
        self.frequency_tables_: dict[str, np.ndarray] = {}
        self.n_train_: int = 0
        self.min_: np.ndarray | None = None
        self.range_: np.ndarray | None = None
        self.feature_names_: list[str] = []

    # ------------------------------------------------------------------ stage 1
    def fit(self, base: BaseTable, train_rows: np.ndarray) -> "FoldPreprocessor":
        """Fit medians and frequency tables on the training rows only."""
        numeric = base.numeric[train_rows]
        with np.errstate(all="ignore"):
            medians = np.nanmedian(numeric, axis=0)
        self.medians_ = np.where(np.isnan(medians), 0.0, medians)
        self.n_train_ = int(len(train_rows))
        self.frequency_tables_ = {}
        for attribute, codes in base.codes.items():
            train_codes = codes[train_rows]
            counts = np.bincount(train_codes[train_codes >= 0], minlength=base.n_codes[attribute]).astype(np.float64)
            self.frequency_tables_[attribute] = counts / max(self.n_train_, 1)
        return self

    def conventional_block(self, base: BaseTable, rows: np.ndarray) -> np.ndarray:
        """Unscaled conventional features (imputed numerics + frequency encodings) for ``rows``."""
        if self.medians_ is None:
            raise RuntimeError("FoldPreprocessor.fit must be called before conventional_block")
        numeric = base.numeric[rows].copy()
        missing = np.isnan(numeric)
        if missing.any():
            numeric[missing] = np.take(self.medians_, np.nonzero(missing)[1])
        blocks = [numeric]
        for attribute, codes in base.codes.items():
            table = self.frequency_tables_[attribute]
            row_codes = codes[rows]
            encoded = np.full(len(rows), self.unseen_value, dtype=np.float64)
            known = row_codes >= 0
            values = table[row_codes[known]]
            # A category never seen in the training partition has count 0 -> deterministic unseen value.
            encoded[known] = np.where(values > 0, values, self.unseen_value)
            blocks.append(encoded[:, None])
        return np.hstack(blocks)

    # ------------------------------------------------------------------ stage 2
    def fit_scaler(self, train_matrix: np.ndarray, feature_names: list[str]) -> "FoldPreprocessor":
        """Fit per-column min-max parameters on the *training* matrix (all feature columns)."""
        forbidden = [name for name in feature_names if name in FORBIDDEN_FEATURE_NAMES]
        if forbidden:
            raise ValueError(f"Target/identifier columns must not enter the feature matrix: {forbidden}")
        self.feature_names_ = list(feature_names)
        self.min_ = train_matrix.min(axis=0).astype(np.float64)
        value_range = train_matrix.max(axis=0).astype(np.float64) - self.min_
        self.range_ = np.where(value_range > 0, value_range, 1.0)
        return self

    def scale(self, matrix: np.ndarray) -> np.ndarray:
        """Apply the fitted min-max scaling and return a float32 model-input matrix."""
        if not self.scale_enabled:
            return matrix.astype(np.float32)
        if self.min_ is None or self.range_ is None:
            raise RuntimeError("FoldPreprocessor.fit_scaler must be called before scale")
        scaled = (matrix - self.min_) / self.range_
        if self.clip:
            np.clip(scaled, 0.0, 1.0, out=scaled)
        return scaled.astype(np.float32)

    def inverse_scale(self, scaled: np.ndarray, feature_names: list[str] | None = None) -> np.ndarray:
        """Map model-input values back to original units (for readable explanation tables)."""
        scaled = np.asarray(scaled, dtype=np.float64)
        if not self.scale_enabled or self.min_ is None or self.range_ is None:
            return scaled
        index = self._index(feature_names)
        return scaled * self.range_[index] + self.min_[index]

    def _index(self, feature_names: list[str] | None) -> np.ndarray:
        if feature_names is None:
            return np.arange(len(self.feature_names_))
        position = {name: i for i, name in enumerate(self.feature_names_)}
        return np.array([position[name] for name in feature_names], dtype=np.int64)

    # ------------------------------------------------------------------ persistence
    def save(self, directory: Path, stem: str, extra: dict[str, Any] | None = None) -> None:
        """Persist the fitted state as a versioned artifact (JSON summary + NPZ tables)."""
        arrays = {f"freq__{name}": table for name, table in self.frequency_tables_.items()}
        arrays["medians"] = np.asarray(self.medians_)
        arrays["min"] = np.asarray(self.min_)
        arrays["range"] = np.asarray(self.range_)
        atomic_save_npz(directory / f"{stem}_preprocessor.npz", **arrays)
        summary = {
            "status": "complete",
            "n_train_rows": self.n_train_,
            "unseen_category_value": self.unseen_value,
            "minmax_scaling": self.scale_enabled,
            "minmax_clip": self.clip,
            "feature_names": self.feature_names_,
            "medians": self.medians_,
            "min": self.min_,
            "range": self.range_,
            "frequency_tables": {
                name: {"n_categories": int(len(table)), "n_seen_in_training": int((table > 0).sum())}
                for name, table in self.frequency_tables_.items()
            },
        }
        summary.update(extra or {})
        atomic_write_json(directory / f"{stem}_preprocessor.json", summary)

    @classmethod
    def load(cls, directory: Path, stem: str) -> "FoldPreprocessor":
        summary = read_json(directory / f"{stem}_preprocessor.json")
        arrays = load_npz(directory / f"{stem}_preprocessor.npz")
        instance = cls(summary["unseen_category_value"], summary["minmax_scaling"], summary["minmax_clip"])
        instance.n_train_ = int(summary["n_train_rows"])
        instance.feature_names_ = list(summary["feature_names"])
        instance.medians_ = arrays["medians"]
        instance.min_ = arrays["min"]
        instance.range_ = arrays["range"]
        instance.frequency_tables_ = {k[len("freq__"):]: v for k, v in arrays.items() if k.startswith("freq__")}
        return instance


def make_preprocessor(cfg: Config) -> FoldPreprocessor:
    return FoldPreprocessor(
        unseen_value=float(cfg.get("preprocessing.unseen_category_value")),
        scale=bool(cfg.get("preprocessing.minmax_scaling")),
        clip=bool(cfg.get("preprocessing.minmax_clip")),
    )
