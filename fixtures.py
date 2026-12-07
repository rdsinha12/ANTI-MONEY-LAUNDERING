"""Deterministic SYNTHETIC fixture for the smoke test.

The fixture mimics the schema of the IT-AML HI-Small files (including the
duplicated ``Account`` header) on a few thousand rows so that the whole
pipeline can be exercised in minutes.  It is NOT the IBM dataset and nothing
computed from it is a research result.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from aml_pipeline.config import Config
from aml_pipeline.reproducibility import atomic_write_text, get_logger

log = get_logger("fixtures")

HEADER = ("Timestamp,From Bank,Account,To Bank,Account,Amount Received,Receiving Currency,"
          "Amount Paid,Payment Currency,Payment Format,Is Laundering")
CURRENCIES = ["US Dollar", "Euro", "Yuan", "UK Pound"]
FORMATS = ["Cheque", "Credit Card", "ACH", "Cash", "Wire", "Bitcoin"]
FORMAT_PROBABILITIES = [0.38, 0.27, 0.14, 0.10, 0.06, 0.05]
PATTERN_TYPES = ["FAN-OUT", "FAN-IN", "CYCLE", "STACK"]


def _format_row(ts: pd.Timestamp, from_bank: str, sender: str, to_bank: str, beneficiary: str, amount: float,
                currency: str, payment_format: str, label: int) -> str:
    return (f"{ts.strftime('%Y/%m/%d %H:%M')},{from_bank},{sender},{to_bank},{beneficiary},{amount:.2f},{currency},"
            f"{amount:.2f},{currency},{payment_format},{label}")


def generate_fixture(cfg: Config, force: bool = False) -> dict[str, Any]:
    """Write the three synthetic fixture files configured in ``cfg`` (idempotent, seeded)."""
    spec = cfg.get("fixture", None)
    if not spec:
        raise ValueError("The configuration has no 'fixture' section; fixtures are only generated for the smoke profile.")
    if cfg.profile != "smoke_test":
        raise ValueError("Refusing to generate a synthetic fixture for a non-smoke profile.")
    directory = cfg.dataset_dir
    paths = (cfg.transactions_path, cfg.accounts_path, cfg.patterns_path)
    if all(p.exists() for p in paths) and not force:
        return {"created": False, "directory": directory.as_posix()}
    rng = np.random.default_rng(int(spec["seed"]))
    n_accounts = int(spec["n_accounts"])
    banks = [f"0{code}" for code in rng.choice(np.arange(10, 4000), size=12, replace=False)]
    accounts = [f"8{value:07X}0" for value in rng.choice(np.arange(16**6, 16**7), size=n_accounts + 10, replace=False)]
    account_bank = {account: banks[int(rng.integers(len(banks)))] for account in accounts}
    transacting = accounts[:n_accounts]
    activity = rng.zipf(1.6, size=n_accounts).astype(float)
    activity /= activity.sum()
    start = pd.Timestamp("2022-09-01 00:00")
    minutes_span = 10 * 24 * 60
    rows: list[tuple[pd.Timestamp, str]] = []

    def add(ts: pd.Timestamp, sender: str, beneficiary: str, amount: float, currency: str, payment_format: str,
            label: int) -> str:
        line = _format_row(ts, account_bank[sender], sender, account_bank[beneficiary], beneficiary, amount, currency,
                           payment_format, label)
        rows.append((ts, line))
        return line

    for _ in range(int(spec["n_legitimate"])):
        sender = transacting[int(rng.choice(n_accounts, p=activity))]
        beneficiary = transacting[int(rng.choice(n_accounts, p=activity))]
        ts = start + pd.Timedelta(minutes=int(rng.integers(minutes_span)))
        add(ts, sender, beneficiary, float(np.exp(rng.normal(6.5, 1.8))), CURRENCIES[int(rng.choice(4, p=[0.5, 0.3, 0.1, 0.1]))],
            FORMATS[int(rng.choice(len(FORMATS), p=FORMAT_PROBABILITIES))], 0)
    for _ in range(int(spec["n_self_transfers"])):
        account = transacting[int(rng.choice(n_accounts, p=activity))]
        ts = start + pd.Timedelta(minutes=int(rng.integers(minutes_span)))
        add(ts, account, account, float(np.exp(rng.normal(7.0, 1.5))), CURRENCIES[int(rng.integers(4))], "Reinvestment", 0)

    mules = [transacting[int(i)] for i in rng.choice(n_accounts, size=max(n_accounts // 8, 12), replace=False)]
    pattern_lines: list[str] = []
    for index in range(int(spec["n_laundering_patterns"])):
        kind = PATTERN_TYPES[index % len(PATTERN_TYPES)]
        size = int(rng.integers(4, 9))
        members = [mules[int(i)] for i in rng.choice(len(mules), size=size + 1, replace=False)]
        ts = start + pd.Timedelta(minutes=int(rng.integers(minutes_span - 600)))
        currency = CURRENCIES[int(rng.integers(4))]
        pattern_lines.append(f"BEGIN LAUNDERING ATTEMPT - {kind}:  Max {size}-degree")
        for step in range(size):
            if kind == "FAN-OUT":
                sender, beneficiary = members[0], members[step + 1]
            elif kind == "FAN-IN":
                sender, beneficiary = members[step + 1], members[0]
            elif kind == "CYCLE":
                sender, beneficiary = members[step], members[(step + 1) % size]
            else:
                sender, beneficiary = members[step], members[step + 1]
            ts = ts + pd.Timedelta(minutes=int(rng.integers(5, 90)))
            payment_format = "ACH" if rng.random() < 0.8 else FORMATS[int(rng.integers(len(FORMATS)))]
            pattern_lines.append(add(ts, sender, beneficiary, float(np.exp(rng.normal(8.5, 1.2))), currency,
                                     payment_format, 1))
        pattern_lines.append("END LAUNDERING ATTEMPT - " + kind)
        pattern_lines.append("")

    legitimate = [line for _, line in rows if line.endswith(",0")]
    duplicate_index = rng.choice(len(legitimate), size=int(spec["n_exact_duplicates"]), replace=False)
    for i in duplicate_index:
        line = legitimate[int(i)]
        rows.append((pd.Timestamp(line.split(",")[0].replace("/", "-")), line))

    rows.sort(key=lambda item: item[0])
    directory.mkdir(parents=True, exist_ok=True)
    atomic_write_text(cfg.transactions_path, HEADER + "\n" + "\n".join(line for _, line in rows) + "\n")
    account_lines = ["Bank Name,Bank ID,Account Number,Entity ID,Entity Name"]
    for i, account in enumerate(accounts):
        account_lines.append(f"Synthetic Bank #{account_bank[account]},{account_bank[account]},{account},"
                             f"E{i:06d},Synthetic Entity #{i}")
    atomic_write_text(cfg.accounts_path, "\n".join(account_lines) + "\n")
    atomic_write_text(cfg.patterns_path, "\n".join(pattern_lines) + "\n")
    atomic_write_text(directory / "README.txt",
                      "SYNTHETIC SMOKE-TEST FIXTURE\n"
                      "Generated by `python -m aml_pipeline make-fixture`. This is NOT the IBM IT-AML dataset.\n"
                      "It exists only to verify that the software runs end-to-end.\n")
    n_positive = sum(1 for _, line in rows if line.endswith(",1"))
    log.info("Synthetic fixture written to %s (%d rows, %d laundering)", directory, len(rows), n_positive)
    return {"created": True, "directory": directory.as_posix(), "n_rows": len(rows), "n_laundering": n_positive}


def ensure_fixture(cfg: Config) -> None:
    """Generate the smoke fixture when the smoke profile is used and the files are absent."""
    if cfg.profile == "smoke_test" and cfg.get("fixture", None):
        if not all(Path(p).exists() for p in (cfg.transactions_path, cfg.accounts_path, cfg.patterns_path)):
            generate_fixture(cfg)
