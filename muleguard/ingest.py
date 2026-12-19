"""Check and clean transaction data that did not come from our generator.

The detector needs two tables. This module turns whatever a user uploads into
exactly the shape `compute_features` expects, and says in plain words what it
changed or why it refused. It never reads or needs fraud labels.

accounts:      account_id, bank, opened_at
transactions:  timestamp, src, dst, amount   (required)
               channel, reported, txn_id     (optional)

Conventions the detector relies on, stated here so a user can meet them:

* a cash withdrawal has channel ``ATM`` and a crypto purchase has channel
  ``CRYPTO``; these are the "money leaves the banking system" signals;
* `reported` marks a payment the sender reported as fraud. Without any
  reported payment the "linked to reported fraud" signal stays at zero and the
  other signals still work;
* `src` / `dst` values that are not in the accounts table are treated as
  outside parties (other institutions, cash, exchanges). They are never scored.
"""

from __future__ import annotations

import pandas as pd

ACCOUNT_COLUMNS = ["account_id", "bank", "opened_at"]
TXN_REQUIRED = ["timestamp", "src", "dst", "amount"]
TXN_COLUMNS = ["txn_id", "timestamp", "src", "dst", "amount", "channel", "reported"]
MAX_TRANSACTIONS = 500_000  # keeps the hosted demo responsive; not a limit of the method
_TRUE = {"true", "1", "yes", "y", "t"}
_FALSE = {"false", "0", "no", "n", "f", "", "nan", "none"}


class InputError(ValueError):
    """The upload cannot be used. `problems` lists every reason found."""

    def __init__(self, problems: list[str]):
        super().__init__("; ".join(problems))
        self.problems = problems


def _clean_names(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [str(c).strip().lower() for c in out.columns]
    return out


def _naive_times(values: pd.Series) -> pd.Series:
    """Parse timestamps row by row, so a file may mix date formats. Ambiguous
    dates such as 01/02/2024 are read month first. Time zones are converted to
    UTC and dropped."""
    parsed = pd.to_datetime(values, errors="coerce", utc=True, format="mixed")
    return parsed.dt.tz_localize(None).astype("datetime64[ns]")


def _as_bool(values: pd.Series) -> tuple[pd.Series, int]:
    """Read true/false written in the usual ways. Returns (flags, unreadable count)."""
    if values.dtype == bool:
        return values, 0
    text = values.fillna("").astype(str).str.strip().str.lower()
    unreadable = int((~text.isin(_TRUE | _FALSE)).sum())
    return text.isin(_TRUE), unreadable


def prepare_inputs(accounts: pd.DataFrame,
                   transactions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Validate and clean an upload.

    Returns (accounts, transactions, notes). `notes` lists every repair made
    (rows dropped, columns filled in), so nothing is changed silently. Raises
    `InputError` when the data cannot be used at all.
    """
    acc, tx = _clean_names(accounts), _clean_names(transactions)
    problems = [f"accounts file has no '{c}' column" for c in ACCOUNT_COLUMNS if c not in acc.columns]
    problems += [f"transactions file has no '{c}' column" for c in TXN_REQUIRED if c not in tx.columns]
    if problems:
        raise InputError(problems)
    notes: list[str] = []

    # ---- accounts ----
    acc = acc[ACCOUNT_COLUMNS].copy()
    acc["account_id"] = acc["account_id"].astype(str).str.strip()
    acc["bank"] = acc["bank"].astype(str).str.strip()
    acc["opened_at"] = _naive_times(acc["opened_at"])
    bad = acc["account_id"].isin(["", "nan"]) | acc["opened_at"].isna()
    if bad.any():
        notes.append(f"Dropped {int(bad.sum()):,} account rows with a missing id or unreadable opening date.")
        acc = acc[~bad]
    dup = acc["account_id"].duplicated()
    if dup.any():
        notes.append(f"Dropped {int(dup.sum()):,} repeated account ids (kept the first of each).")
        acc = acc[~dup]
    if acc.empty:
        raise InputError(["no usable rows in the accounts file"])
    acc = acc.sort_values("account_id").reset_index(drop=True)

    # ---- transactions ----
    if "channel" not in tx.columns:
        tx["channel"] = "UNKNOWN"
        notes.append("No 'channel' column: cash and crypto exits cannot be recognised, "
                     "so the exit signals will stay at zero.")
    if "reported" not in tx.columns:
        tx["reported"] = False
        notes.append("No 'reported' column: the 'linked to reported fraud' signal will stay at zero.")
    if "txn_id" not in tx.columns:
        tx["txn_id"] = [f"U{i:08d}" for i in range(1, len(tx) + 1)]
    tx = tx[TXN_COLUMNS].copy()
    tx["timestamp"] = _naive_times(tx["timestamp"])
    tx["amount"] = pd.to_numeric(tx["amount"], errors="coerce")
    for col in ("src", "dst", "txn_id"):
        tx[col] = tx[col].astype(str).str.strip()
    tx["channel"] = tx["channel"].astype(str).str.strip().str.upper()
    tx["reported"], unreadable = _as_bool(tx["reported"])
    if unreadable:
        notes.append(f"{unreadable:,} 'reported' values were not true/false and were read as false.")
    bad = (tx["timestamp"].isna() | tx["amount"].isna() | (tx["amount"] <= 0)
           | tx["src"].isin(["", "nan"]) | tx["dst"].isin(["", "nan"]))
    if bad.any():
        notes.append(f"Dropped {int(bad.sum()):,} transactions with an unreadable time, "
                     "a missing party, or an amount that is not above zero.")
        tx = tx[~bad]
    same = tx["src"] == tx["dst"]
    if same.any():
        notes.append(f"Dropped {int(same.sum()):,} transactions where sender and receiver are the same.")
        tx = tx[~same]
    dup = tx["txn_id"].duplicated()
    if dup.any():
        notes.append(f"Dropped {int(dup.sum()):,} repeated transaction ids (kept the first of each).")
        tx = tx[~dup]
    if tx.empty:
        raise InputError(["no usable rows in the transactions file"])
    if len(tx) > MAX_TRANSACTIONS:
        raise InputError([f"{len(tx):,} transactions is above this demo's limit of {MAX_TRANSACTIONS:,}"])

    known = set(acc["account_id"])
    touches = tx["src"].isin(known) | tx["dst"].isin(known)
    if not touches.any():
        raise InputError(["no transaction has a sender or receiver listed in the accounts file; "
                          "check that the account ids use the same format in both files"])
    if (~touches).any():
        notes.append(f"{int((~touches).sum()):,} transactions involve no listed account and do not affect any score.")
    if not tx["reported"].any():
        notes.append("No payment is marked as reported fraud, so scores rest on money movement alone.")
    if not tx["channel"].isin(["ATM", "CRYPTO"]).any():
        notes.append("No transaction uses channel ATM or CRYPTO, so no exit from the banking system is visible.")

    tx = tx.astype({"txn_id": "str", "src": "str", "dst": "str", "channel": "str",
                    "amount": "float64", "reported": bool})
    acc = acc.astype({"account_id": "str", "bank": "str"})
    tx = tx.sort_values(["timestamp", "txn_id"], kind="stable").reset_index(drop=True)
    return acc, tx, notes
