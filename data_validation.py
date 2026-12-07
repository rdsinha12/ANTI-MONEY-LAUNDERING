"""Dataset validation against the raw files (proposal section 7.2).

The checks read the raw files directly (not the ingested Parquet copy), compare
the observed statistics with the reference values recorded in the proposal and
write a discrepancy report.  Reference values are *checked*, never imposed:
nothing here modifies the data to make a count match.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from aml_pipeline.config import Config
from aml_pipeline.data_io import (
    AMOUNT_COLUMNS,
    LABEL_COLUMN,
    DatasetError,
    check_header,
    dataset_hashes,
    node_keys,
    read_transactions_raw,
)
from aml_pipeline.reproducibility import atomic_write_json, atomic_write_text, get_logger, utc_now

log = get_logger("data_validation")

FAIL, WARN, OK = "fail", "warning", "ok"


def _check(name: str, status: str, detail: str, **data: Any) -> dict[str, Any]:
    return {"check": name, "status": status, "detail": detail, **data}


def _compare(name: str, expected: Any, actual: Any, tolerance: float = 0.0) -> dict[str, Any]:
    """Expected-vs-actual comparison row for the discrepancy table."""
    if expected is None:
        return {"statistic": name, "expected": None, "actual": actual, "match": None}
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        match = abs(float(expected) - float(actual)) <= tolerance
    else:
        match = str(expected) == str(actual)
    return {"statistic": name, "expected": expected, "actual": actual, "match": bool(match)}


def summarise_patterns(path: Path) -> dict[str, Any]:
    """Count laundering attempts per typology in the patterns file."""
    attempts: dict[str, int] = {}
    n_rows = 0
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("BEGIN LAUNDERING ATTEMPT"):
                kind = stripped.split("-", 1)[1].split(":")[0].strip() if "-" in stripped else "UNKNOWN"
                attempts[kind] = attempts.get(kind, 0) + 1
            elif stripped.startswith("END LAUNDERING ATTEMPT"):
                continue
            else:
                n_rows += 1
    return {"n_attempts": int(sum(attempts.values())), "attempts_by_type": attempts, "n_pattern_transaction_rows": n_rows}


def validate_dataset(cfg: Config, write: bool = True) -> dict[str, Any]:
    """Run every dataset check and return (and optionally write) the report."""
    checks: list[dict[str, Any]] = []
    report: dict[str, Any] = {
        "run_profile": cfg.profile,
        "generated_at": utc_now(),
        "dataset_dir": cfg.dataset_dir.as_posix(),
        "checks": checks,
    }

    # ---------------------------------------------------------------- files and hashes
    try:
        hashes = dataset_hashes(cfg)
    except DatasetError as exc:
        checks.append(_check("files_readable", FAIL, str(exc)))
        return _finalise(cfg, report, write)
    report["hashes"] = hashes
    checks.append(_check("files_readable", OK, "All three dataset files are present and readable.",
                         files={r: v["name"] for r, v in hashes["files"].items()}))

    # ---------------------------------------------------------------- schema
    header = check_header(cfg)
    report["header"] = header
    if not header["ok"]:
        checks.append(_check("schema", FAIL, "Raw header does not match the configured positional mapping.",
                             mismatches=header["mismatches"]))
        return _finalise(cfg, report, write)
    detail = "Raw header matches the configured positional mapping."
    if header["duplicate_raw_names"]:
        detail += (f" Duplicate raw column names {header['duplicate_raw_names']} are resolved by position "
                   f"(pandas would otherwise rename them to {header['pandas_default_mangled_names']}).")
    checks.append(_check("schema", OK, detail))

    raw = read_transactions_raw(cfg)
    n = len(raw)

    # ---------------------------------------------------------------- target
    label_values = raw[LABEL_COLUMN].value_counts(dropna=False).to_dict()
    label_values = {("<missing>" if pd.isna(k) else str(k)): int(v) for k, v in label_values.items()}
    invalid_labels = {k: v for k, v in label_values.items() if k not in ("0", "1")}
    n_pos = int(label_values.get("1", 0))
    n_neg = int(label_values.get("0", 0))
    if invalid_labels:
        checks.append(_check("target_values", FAIL, "Target contains values outside {0, 1}.", invalid=invalid_labels))
    elif n_pos == 0 or n_neg == 0:
        checks.append(_check("target_values", FAIL, "Target has a single class.", counts=label_values))
    else:
        checks.append(_check("target_values", OK, "Target is binary {0, 1} with both classes present.", counts=label_values))

    # ---------------------------------------------------------------- missing values / types
    missing = {col: int(raw[col].isna().sum()) for col in raw.columns if col != "row_id"}
    numeric_problems: dict[str, Any] = {}
    amounts: dict[str, pd.Series] = {}
    for column in AMOUNT_COLUMNS:
        parsed = pd.to_numeric(raw[column], errors="coerce")
        amounts[column] = parsed
        numeric_problems[column] = {
            "non_numeric": int((parsed.isna() & raw[column].notna()).sum()),
            "negative": int((parsed < 0).sum()),
            "zero": int((parsed == 0).sum()),
            "non_finite": int(np.isinf(parsed).sum()),
            "min": float(parsed.min()) if parsed.notna().any() else None,
            "median": float(parsed.median()) if parsed.notna().any() else None,
            "max": float(parsed.max()) if parsed.notna().any() else None,
        }
    report["missing_values"] = missing
    report["numeric_columns"] = numeric_problems
    id_missing = {c: missing[c] for c in ("sender_account", "beneficiary_account", "from_bank", "to_bank")}
    checks.append(_check(
        "missing_identifiers", WARN if any(id_missing.values()) else OK,
        "Rows with a missing sender or beneficiary are excluded on structural validity alone (proposal 7.3)."
        if any(id_missing.values()) else "No missing sender / beneficiary / bank identifiers.",
        counts=id_missing))
    bad_numeric = sum(v["non_numeric"] + v["non_finite"] + v["negative"] for v in numeric_problems.values())
    n_missing_numeric = sum(missing[c] for c in AMOUNT_COLUMNS)
    checks.append(_check(
        "numeric_values", WARN if (bad_numeric or n_missing_numeric) else OK,
        "Non-numeric, missing or negative amounts found; missing/unparseable amounts are median-imputed per training fold."
        if (bad_numeric or n_missing_numeric) else "All amounts are numeric, finite and non-negative.",
        details=numeric_problems, missing={c: missing[c] for c in AMOUNT_COLUMNS}))

    # ---------------------------------------------------------------- timestamps
    timestamps = pd.to_datetime(raw["timestamp"], format=str(cfg.get("dataset.timestamp_format")), errors="coerce")
    n_bad_ts = int(timestamps.isna().sum())
    per_day = timestamps.dt.strftime("%Y-%m-%d").value_counts().sort_index()
    positive = raw[LABEL_COLUMN] == "1"
    per_day_pos = timestamps[positive].dt.strftime("%Y-%m-%d").value_counts().sort_index()
    report["timestamps"] = {
        "first": str(timestamps.min()), "last": str(timestamps.max()),
        "n_unparseable": n_bad_ts,
        "n_calendar_days": int(per_day.shape[0]),
        "per_day_transactions": {k: int(v) for k, v in per_day.items()},
        "per_day_laundering": {k: int(v) for k, v in per_day_pos.items()},
    }
    checks.append(_check("timestamp_validity", WARN if n_bad_ts else OK,
                         f"{n_bad_ts} timestamps could not be parsed with the configured format."
                         if n_bad_ts else "All timestamps parse with the configured format.",
                         first=str(timestamps.min()), last=str(timestamps.max())))

    # ---------------------------------------------------------------- duplicates
    sender_key, beneficiary_key = node_keys(raw, str(cfg.get("dataset.node_key")))
    key_frame = pd.DataFrame({
        "sender_id": sender_key, "beneficiary_id": beneficiary_key,
        "amount_paid": amounts["amount_paid"], "amount_received": amounts["amount_received"],
        "timestamp": raw["timestamp"],
    })
    composite_key = list(cfg.get("preprocessing.duplicate_key"))
    dup_mask = key_frame.duplicated(subset=composite_key, keep="first")
    label_conflicts = int((raw.groupby([key_frame[c] for c in composite_key], observed=True)[LABEL_COLUMN]
                           .nunique() > 1).sum())
    report["duplicates"] = {
        "composite_key": composite_key,
        "n_duplicate_candidates": int(dup_mask.sum()),
        "n_laundering_among_candidates": int((dup_mask & positive).sum()),
        "n_fully_identical_rows": int(raw.drop(columns=["row_id"]).duplicated().sum()),
        "n_key_groups_with_conflicting_labels": label_conflicts,
        "example_row_ids": [int(v) for v in raw.loc[dup_mask, "row_id"].head(20)],
        "policy": "Reported here for audit only. Duplicates are removed inside the CV loop, from training partitions "
                  "only; evaluation partitions are never de-duplicated (proposal 7.3).",
    }
    checks.append(_check("duplicate_candidates", WARN if dup_mask.any() else OK,
                         f"{int(dup_mask.sum())} duplicate candidates on the composite key {composite_key}.",
                         label_conflicts=label_conflicts))

    # ---------------------------------------------------------------- accounts coverage
    accounts = pd.read_csv(cfg.accounts_path, dtype=str, keep_default_na=False, na_values=[""], encoding="utf-8")
    expected_cols = list(cfg.get("dataset.accounts_columns"))
    id_col = str(cfg.get("dataset.accounts_id_column"))
    accounts_ok = list(accounts.columns) == expected_cols
    checks.append(_check("accounts_schema", OK if accounts_ok else FAIL,
                         "Accounts file columns match the configuration." if accounts_ok
                         else f"Accounts columns {list(accounts.columns)} != configured {expected_cols}."))
    transacting = pd.unique(pd.concat([raw["sender_account"], raw["beneficiary_account"]]).dropna())
    bank_qualified = pd.concat([raw["from_bank"] + "|" + raw["sender_account"],
                                raw["to_bank"] + "|" + raw["beneficiary_account"]]).nunique()
    coverage: dict[str, Any] = {
        "n_account_records": int(len(accounts)),
        "n_unique_transacting_accounts": int(len(transacting)),
        "n_unique_bank_qualified_accounts": int(bank_qualified),
        "n_unique_senders": int(raw["sender_account"].nunique()),
        "n_unique_beneficiaries": int(raw["beneficiary_account"].nunique()),
        "n_self_transfers": int((raw["sender_account"] == raw["beneficiary_account"]).sum()),
    }
    if accounts_ok:
        account_ids = set(accounts[id_col].dropna())
        transacting_set = set(transacting)
        coverage.update({
            "n_unique_account_ids_in_accounts_file": int(len(account_ids)),
            "n_transacting_accounts_missing_from_accounts_file": int(len(transacting_set - account_ids)),
            "n_account_ids_never_transacting": int(len(account_ids - transacting_set)),
            "n_account_records_minus_transacting_accounts": int(len(accounts) - len(transacting)),
            "accounts_file_missing_values": {c: int(accounts[c].isna().sum()) for c in accounts.columns},
        })
        n_uncovered = coverage["n_transacting_accounts_missing_from_accounts_file"]
        checks.append(_check("account_coverage", WARN if n_uncovered else OK,
                             f"{n_uncovered} transacting accounts are absent from the accounts file."
                             if n_uncovered else "Every sender and beneficiary account appears in the accounts file."))
    report["accounts"] = coverage

    # ---------------------------------------------------------------- patterns
    report["patterns"] = summarise_patterns(cfg.patterns_path)

    # ---------------------------------------------------------------- counts & expected statistics
    prevalence = 100.0 * n_pos / n if n else float("nan")
    report["counts"] = {
        "n_transactions": int(n), "n_laundering": n_pos, "n_legitimate": n_neg,
        "laundering_prevalence_pct": prevalence,
        "legitimate_to_laundering_ratio": (n_neg / n_pos) if n_pos else None,
    }
    expected = cfg.get("dataset.expected", None)
    comparisons: list[dict[str, Any]] = []
    if expected:
        comparisons = [
            _compare("n_transactions", expected.get("n_transactions"), int(n)),
            _compare("n_laundering", expected.get("n_laundering"), n_pos),
            _compare("n_legitimate", expected.get("n_legitimate"), n_neg),
            _compare("laundering_prevalence_pct", expected.get("laundering_prevalence_pct"), round(prevalence, 6),
                     float(expected.get("prevalence_tolerance_pct", 0.0))),
            _compare("n_account_records", expected.get("n_account_records"), coverage["n_account_records"]),
            _compare("n_unique_transacting_accounts", expected.get("n_unique_transacting_accounts"),
                     coverage["n_unique_transacting_accounts"]),
            _compare("first_timestamp", expected.get("first_timestamp"), str(timestamps.min())),
            _compare("last_timestamp", expected.get("last_timestamp"), str(timestamps.max())),
        ]
        bad = [c for c in comparisons if c["match"] is False]
        checks.append(_check(
            "expected_statistics", WARN if bad else OK,
            f"{len(bad)} statistic(s) differ from the proposal's reference values; see 'discrepancies'."
            if bad else "All reference statistics recorded in the proposal (7.2) are reproduced exactly.",
            discrepancies=bad))
    else:
        checks.append(_check("expected_statistics", OK,
                             "No reference statistics configured for this dataset (dataset.expected is null)."))
    report["expected_vs_actual"] = comparisons

    notes = []
    if accounts_ok and expected:
        gap_records = coverage["n_account_records_minus_transacting_accounts"]
        gap_ids = coverage["n_account_ids_never_transacting"]
        if gap_records != gap_ids:
            notes.append(
                f"The accounts file holds {coverage['n_account_records']} records but only "
                f"{coverage['n_unique_account_ids_in_accounts_file']} distinct account numbers "
                f"(some account numbers are listed under more than one bank). Records minus transacting accounts "
                f"= {gap_records}; distinct account numbers that never transact = {gap_ids}.")
    if coverage["n_unique_bank_qualified_accounts"] != coverage["n_unique_transacting_accounts"]:
        notes.append(
            f"{coverage['n_unique_bank_qualified_accounts']} distinct (bank, account) pairs versus "
            f"{coverage['n_unique_transacting_accounts']} distinct account identifiers: the configured node key "
            f"'{cfg.get('dataset.node_key')}' determines the node count of the transaction graph.")
    report["integrity_notes"] = notes
    return _finalise(cfg, report, write)


def _finalise(cfg: Config, report: dict[str, Any], write: bool) -> dict[str, Any]:
    statuses = [c["status"] for c in report["checks"]]
    report["status"] = "fail" if FAIL in statuses else ("pass_with_warnings" if WARN in statuses else "pass")
    report["warnings"] = [c for c in report["checks"] if c["status"] == WARN]
    report["failures"] = [c for c in report["checks"] if c["status"] == FAIL]
    if write:
        out_dir = cfg.results_dir / "data_validation"
        atomic_write_json(out_dir / "validation_report.json", report)
        atomic_write_text(out_dir / "validation_report.md", render_markdown(report))
        log.info("Dataset validation status: %s (report: %s)", report["status"], out_dir / "validation_report.md")
    return report


def render_markdown(report: dict[str, Any]) -> str:
    """Human-readable validation report."""
    lines = [
        "# Dataset validation report",
        "",
        f"- Run profile: **{report['run_profile']}**",
        f"- Generated: {report['generated_at']}",
        f"- Dataset directory: `{report['dataset_dir']}`",
        f"- Overall status: **{report['status'].upper()}**",
        "",
        "## Checks",
        "",
        "| Check | Status | Detail |",
        "|---|---|---|",
    ]
    for check in report["checks"]:
        lines.append(f"| {check['check']} | {check['status']} | {check['detail']} |")
    if "hashes" in report:
        lines += ["", "## File hashes (SHA-256)", "", "| Role | File | Bytes | SHA-256 |", "|---|---|---|---|"]
        for role, info in report["hashes"]["files"].items():
            lines.append(f"| {role} | `{info['name']}` | {info['size_bytes']} | `{info['sha256']}` |")
        lines.append(f"\nCombined dataset hash: `{report['hashes']['combined_sha256']}`")
    if report.get("expected_vs_actual"):
        lines += ["", "## Proposal reference statistics vs. actual", "",
                  "| Statistic | Expected (proposal 7.2) | Actual | Match |", "|---|---|---|---|"]
        for row in report["expected_vs_actual"]:
            lines.append(f"| {row['statistic']} | {row['expected']} | {row['actual']} | {row['match']} |")
    if "counts" in report:
        lines += ["", "## Counts", ""]
        lines += [f"- {k}: {v}" for k, v in report["counts"].items()]
    if "accounts" in report:
        lines += ["", "## Sender / beneficiary coverage", ""]
        lines += [f"- {k}: {v}" for k, v in report["accounts"].items() if not isinstance(v, dict)]
    if "duplicates" in report:
        lines += ["", "## Duplicate candidates", ""]
        lines += [f"- {k}: {v}" for k, v in report["duplicates"].items()]
    if "timestamps" in report:
        ts = report["timestamps"]
        lines += ["", "## Timestamps", "", f"- first: {ts['first']}", f"- last: {ts['last']}",
                  f"- calendar days: {ts['n_calendar_days']}", f"- unparseable: {ts['n_unparseable']}", "",
                  "| Day | Transactions | Laundering |", "|---|---|---|"]
        for day, count in ts["per_day_transactions"].items():
            lines.append(f"| {day} | {count} | {ts['per_day_laundering'].get(day, 0)} |")
    if "patterns" in report:
        lines += ["", "## Laundering patterns file", "", f"- attempts: {report['patterns']['n_attempts']}",
                  f"- pattern transaction rows: {report['patterns']['n_pattern_transaction_rows']}",
                  f"- by type: {report['patterns']['attempts_by_type']}"]
    if report.get("integrity_notes"):
        lines += ["", "## Data integrity notes", ""] + [f"- {note}" for note in report["integrity_notes"]]
    return "\n".join(lines) + "\n"
