"""Per-account behavioural features for money-mule detection.

Every feature answers a question an investigator would ask about one account
("does money leave as soon as it lands?", "is it linked to reported fraud?").
The detector never reads labels: this module only sees `accounts` and
`transactions` (schemas in the build contract).

Two money-tracing conventions, chosen deliberately
-------------------------------------------------
When money is mixed inside an account we cannot know *which* rupee left. The
fund-tracing literature offers named conventions; we use two, each for the
question it answers best:

* FIFO ("first in, first out", the rule from Clayton's Case) for **dwell time**.
  Question: "how long did money stay here?". FIFO matches each outgoing rupee to
  the oldest unspent incoming rupee, which gives one well-defined holding time
  per matched rupee. A mule's money stays hours; a merchant's stays days.

* Pro-rata, also called the "haircut" convention, for **taint**.
  Question: "what share of this money is linked to reported fraud?". Every
  outgoing payment carries the sender's tainted fraction *at that moment*. With
  FIFO taint, the answer would depend on the arbitrary order of deposits that
  arrived close together (a payment would be 100% clean or 100% tainted by
  accident of ordering); pro-rata spreads the taint evenly over the mixed
  balance, which is stable and conservative.

Both are processed in time order, so money can never be "tainted" by a reported
payment that arrived after it had already left. Known difference for payments
with the SAME timestamp: taint follows (timestamp, txn_id) order, while the FIFO
match lets a debit use any credit stamped at or before it. This
fixes the known simplification in the original plan, which ignored order.
"""

from __future__ import annotations

from collections import deque

import numpy as np
import pandas as pd

# Transfers at or above this amount count towards `large_cp_banks` (rupees).
LARGE_TRANSFER_RS = 5_000.0
# Windows (hours) for the fast-forward shares.
FWD_WINDOWS_H = (6, 24, 72)
# Windows (hours) for the newest-first "quick out" shares.
QUICK_WINDOWS_H = (24, 72)
# Window (hours) for `in_burst_share`.
BURST_WINDOW_H = 48.0
# Pass-through is clipped so a few huge outflows (opening balance we cannot see)
# do not dominate the scale.
PASS_THROUGH_CAP = 1.5
# External ids starting with this prefix are employers paying salaries.
# STATED DATA ASSUMPTION (used only by `salary_in_share`, i.e. reduction M3): the bank can
# tell that a credit is a salary, as real banks can from the corporate sender or a
# "SALARY" narration. The simulator encodes that knowledge in the counterparty id. The
# README reports results with M3 switched off, so the cost of dropping this assumption
# is visible.
SALARY_SOURCE_PREFIX = "EXT_EMPLOYER_"
# An in-network account counts as a payroll (bulk payer) from BEHAVIOUR alone: it is
# funded by at most this many sources and pays at least this many people Rs 5,000+.
BULK_PAYER_MIN_PAYEES = 10
PAYROLL_MAX_TAINT = 0.05   # an account fed by reported fraud is not a payroll account
BULK_PAYER_MAX_FUNDERS = 2
# A sender counts as a pass-through account for `in_from_fast_share` when it
# forwards at least this share within 72 h and pays out at least this share of inflow.
FAST_SENDER_FWD72 = 0.6
# The share used for that test is the newest-first one, so a sender that holds an old
# balance (a rented account) still counts as passing money on.
FAST_SENDER_SHARE_COL = "quick_out_share_72h"
FAST_SENDER_PASS = 0.8

FEATURE_COLUMNS = [
    "total_in", "total_out", "n_in", "n_out",
    "n_in_sources", "n_out_dests", "avg_in_amount", "median_in_amount",
    "pass_through",
    "fwd_share_6h", "fwd_share_24h", "fwd_share_72h",
    "median_dwell_hours",
    "taint", "tainted_in_amount",
    "large_cp_banks",
    "cash_out_share", "offramp_share", "exit_share",
    "account_age_days",
    "in_burst_share", "active_days",
    # Added with the scorecard (appended so earlier columns keep their positions):
    "n_large_out_dests", "salary_in_share", "in_from_fast_share",
    "quick_out_share_24h", "quick_out_share_72h",
]


# --------------------------------------------------------------------------- #
# Small numeric helpers
# --------------------------------------------------------------------------- #
def _safe_div(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    """num / den with 0 where den == 0 (no warnings): an account with no inflow
    has no share of anything."""
    num = np.asarray(num, dtype=float)
    den = np.asarray(den, dtype=float)
    out = np.zeros_like(num, dtype=float)
    np.divide(num, den, out=out, where=den > 0)
    return out


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """Amount-weighted median: the value below which half of the money lies.
    Weighting by amount means one Rs 50,000 transfer counts more than a Rs 10 one."""
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if values.size == 0 or weights.sum() <= 0:
        return float("nan")
    order = np.argsort(values, kind="stable")
    cum = np.cumsum(weights[order])
    return float(values[order][np.searchsorted(cum, cum[-1] / 2.0)])


# --------------------------------------------------------------------------- #
# FIFO dwell
# --------------------------------------------------------------------------- #
def fifo_matches(
    credit_times: np.ndarray,
    credit_amounts: np.ndarray,
    debit_times: np.ndarray,
    debit_amounts: np.ndarray,
    newest_first: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Match each debit to the oldest unspent credits (FIFO queue).

    With `newest_first=True` each debit is matched to the NEWEST unspent credit
    instead (LIFO). That answers a different question: "when money arrives, how
    soon does a matching amount leave?". It matters for accounts that already
    hold a balance (a rented account with months of salary in it): FIFO pairs
    the outgoing mule money with the old salary and reports a long stay, while
    newest-first pairs it with the payment that actually triggered it.

    Inputs are times in hours and amounts, each pair already in time order.
    A credit is available to a debit if it arrived at or before the debit.
    Returns (matched_amounts, dwell_hours), one entry per (credit, debit) piece.

    If a debit is larger than the unspent credits seen so far, the account is
    spending money we cannot see (an opening balance before our data starts);
    that shortfall is simply left unmatched rather than invented.
    """
    queue: deque[list[float]] = deque()  # [arrival_time, remaining_amount]
    amounts: list[float] = []
    dwells: list[float] = []
    next_credit = 0
    n_credits = len(credit_times)
    for d_time, d_amount in zip(debit_times, debit_amounts, strict=True):
        while next_credit < n_credits and credit_times[next_credit] <= d_time:
            queue.append([float(credit_times[next_credit]),
                          float(credit_amounts[next_credit])])
            next_credit += 1
        need = float(d_amount)
        while need > 1e-9 and queue:
            head = queue[-1] if newest_first else queue[0]
            take = min(need, head[1])
            amounts.append(take)
            dwells.append(float(d_time) - head[0])
            head[1] -= take
            need -= take
            if head[1] <= 1e-9:
                queue.pop() if newest_first else queue.popleft()
    return np.asarray(amounts, dtype=float), np.asarray(dwells, dtype=float)


def _burst_share(times: np.ndarray, amounts: np.ndarray, total: float) -> float:
    """Largest inflow landing in any BURST_WINDOW_H window, as a share of all
    inflow. Collectors receive many victim payments in a short campaign."""
    if total <= 0 or times.size == 0:
        return 0.0
    cum = np.concatenate([[0.0], np.cumsum(amounts)])
    # Window starting at each credit i covers credits i .. end_i - 1.
    end = np.searchsorted(times, times + BURST_WINDOW_H, side="right")
    best = np.max(cum[end] - cum[np.arange(times.size)])
    return float(min(best / total, 1.0))


def _dwell_features(
    acct_idx_in: np.ndarray, acct_idx_out: np.ndarray,
    hours: np.ndarray, amount: np.ndarray, n_accounts: int, total_in: np.ndarray,
) -> dict[str, np.ndarray]:
    """Run FIFO for every account over its own (time-ordered) transactions."""
    fwd = {w: np.zeros(n_accounts) for w in FWD_WINDOWS_H}
    quick = {w: np.zeros(n_accounts) for w in QUICK_WINDOWS_H}
    median_dwell = np.full(n_accounts, np.nan)
    burst = np.zeros(n_accounts)

    def split_by_account(idx: np.ndarray) -> dict[int, np.ndarray]:
        """Row positions per account, keeping time order (stable sort)."""
        rows = np.flatnonzero(idx >= 0)
        if rows.size == 0:          # nobody on this side: np.split would return one empty piece
            return {}
        rows = rows[np.argsort(idx[rows], kind="stable")]
        keys, starts = np.unique(idx[rows], return_index=True)
        return dict(zip(keys.tolist(), np.split(rows, starts[1:]), strict=True))

    credits = split_by_account(acct_idx_in)
    debits = split_by_account(acct_idx_out)
    empty = np.array([], dtype=int)
    for a in credits:
        c_rows = credits[a]
        burst[a] = _burst_share(hours[c_rows], amount[c_rows], total_in[a])
        d_rows = debits.get(a, empty)
        if d_rows.size == 0:
            continue
        m_amt, m_dwell = fifo_matches(hours[c_rows], amount[c_rows],
                                      hours[d_rows], amount[d_rows])
        if m_amt.size == 0:
            continue
        for w in FWD_WINDOWS_H:
            fwd[w][a] = m_amt[m_dwell <= w].sum()
        median_dwell[a] = weighted_median(m_dwell, m_amt)
        q_amt, q_dwell = fifo_matches(hours[c_rows], amount[c_rows],
                                      hours[d_rows], amount[d_rows], newest_first=True)
        for w in QUICK_WINDOWS_H:
            quick[w][a] = q_amt[q_dwell <= w].sum()

    out = {f"fwd_share_{w}h": np.clip(_safe_div(fwd[w], total_in), 0, 1)
           for w in FWD_WINDOWS_H}
    for w in QUICK_WINDOWS_H:
        out[f"quick_out_share_{w}h"] = np.clip(_safe_div(quick[w], total_in), 0, 1)
    out["median_dwell_hours"] = median_dwell
    out["in_burst_share"] = burst
    return out


# --------------------------------------------------------------------------- #
# Time-respecting taint (pro-rata / haircut)
# --------------------------------------------------------------------------- #
def propagate_taint(
    src_idx: np.ndarray, dst_idx: np.ndarray, amount: np.ndarray,
    reported: np.ndarray, n_accounts: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Walk all transactions in time order and move taint with the money.

    Inputs are already sorted by (timestamp, txn_id); index -1 = external.
    Returns (tainted_in_amount, balance, tainted_balance) per account.

    Rules (pro-rata / haircut convention):
    * a reported payment arrives 100% tainted, whatever the sender held;
    * otherwise a payment carries the sender's tainted fraction at that moment;
      external senders are clean (we cannot see their history);
    * if a sender pays more than its visible balance (unseen opening balance),
      the shortfall is treated as clean money and the balance clips at 0.
    Invariant: 0 <= tainted_balance <= balance, so taint never exceeds 100%
    and cycles (A -> B -> A) only move existing taint, never create it.
    """
    balance = [0.0] * n_accounts
    tainted = [0.0] * n_accounts
    tainted_in = [0.0] * n_accounts
    for s, d, a, rep in zip(src_idx.tolist(), dst_idx.tolist(),
                            amount.tolist(), reported.tolist(), strict=True):
        part = 0.0  # tainted part of this payment taken from the sender
        if s >= 0:
            bal = balance[s]
            if bal > 0:
                # Only the visible part min(a, bal) can carry taint.
                part = tainted[s] * min(a, bal) / bal
            balance[s] = max(bal - a, 0.0)
            tainted[s] = min(max(tainted[s] - part, 0.0), balance[s])
        if d >= 0:
            arriving = a if rep else part
            balance[d] += a
            tainted[d] += arriving
            tainted_in[d] += arriving
    return np.asarray(tainted_in), np.asarray(balance), np.asarray(tainted)


# --------------------------------------------------------------------------- #
# Simple aggregates
# --------------------------------------------------------------------------- #
def _flow_aggregates(tx: pd.DataFrame, ids: pd.Index) -> pd.DataFrame:
    """Totals, counts and distinct counterparties in each direction."""
    incoming = tx[tx["dst_idx"] >= 0].groupby("dst")
    outgoing = tx[tx["src_idx"] >= 0].groupby("src")
    agg = pd.DataFrame(index=ids)
    agg["total_in"] = incoming["amount"].sum()
    agg["n_in"] = incoming["amount"].size()
    agg["n_in_sources"] = incoming["src"].nunique()
    agg["median_in_amount"] = incoming["amount"].median()
    agg["total_out"] = outgoing["amount"].sum()
    agg["n_out"] = outgoing["amount"].size()
    agg["n_out_dests"] = outgoing["dst"].nunique()
    for channel, col in (("ATM", "atm_out"), ("CRYPTO", "crypto_out")):
        agg[col] = tx[(tx["src_idx"] >= 0) & (tx["channel"] == channel)] \
            .groupby("src")["amount"].sum()
    return agg.fillna(0.0)


def _large_cp_banks(tx: pd.DataFrame, accounts: pd.DataFrame,
                    ids: pd.Index) -> pd.Series:
    """Distinct banks among account counterparties of large transfers.
    Externals have no bank and are ignored. Mules move big sums across banks
    to make tracing harder for any single bank."""
    big = tx[(tx["amount"] >= LARGE_TRANSFER_RS)
             & (tx["src_idx"] >= 0) & (tx["dst_idx"] >= 0)]
    pairs = pd.concat([
        pd.DataFrame({"acct": big["src"].to_numpy(), "cp": big["dst"].to_numpy()}),
        pd.DataFrame({"acct": big["dst"].to_numpy(), "cp": big["src"].to_numpy()}),
    ])
    pairs = pairs[pairs["acct"] != pairs["cp"]]
    bank_of = pd.Series(accounts["bank"].to_numpy(), index=ids)
    pairs["bank"] = pairs["cp"].map(bank_of)
    return pairs.groupby("acct")["bank"].nunique().reindex(ids, fill_value=0)


def _large_out_dests(tx: pd.DataFrame, ids: pd.Index) -> pd.Series:
    """Distinct destinations (accounts or externals) of outgoing transfers of
    Rs 5,000 or more. Payroll pays dozens of people large sums; a mule passes
    large sums to one to three next hops; everyday shopping is small."""
    big = tx[(tx["src_idx"] >= 0) & (tx["amount"] >= LARGE_TRANSFER_RS)
             & (tx["src"] != tx["dst"])]
    return big.groupby("src")["dst"].nunique().reindex(ids, fill_value=0)


def _inflow_share_from(tx: pd.DataFrame, ids: pd.Index, total_in: np.ndarray,
                       mask: pd.Series) -> np.ndarray:
    """Share of each account's inflow carried by the transactions in `mask`."""
    got = tx[mask & (tx["dst_idx"] >= 0)].groupby("dst")["amount"].sum() \
        .reindex(ids, fill_value=0.0).to_numpy()
    return np.clip(_safe_div(got, total_in), 0, 1)


def _payroll_mask(n_in_sources: np.ndarray, n_large_out: pd.Series,
                  taint: np.ndarray) -> np.ndarray:
    """In-network bulk payers, recognised by behaviour only: one or two funding
    sources and at least 10 people paid Rs 5,000 or more. No counterparty names
    are read here, so the chain signal (R8) does not depend on the salary
    assumption.

    An account whose own inflow is linked to reported fraud is never treated as
    payroll. Without this a ring could route stolen money through one hub that
    pays ten or more mules, and every mule would look salary-funded."""
    return (n_in_sources <= BULK_PAYER_MAX_FUNDERS) \
        & (n_large_out.to_numpy() >= BULK_PAYER_MIN_PAYEES) \
        & (taint < PAYROLL_MAX_TAINT)


def _salary_in_share(tx: pd.DataFrame, ids: pd.Index, total_in: np.ndarray,
                     is_payroll: np.ndarray) -> np.ndarray:
    """Share of inflow that is salary: paid by an external employer or by an
    in-network payroll account. A remitter forwards its own pay; a mule forwards
    money from strangers or from other fast-forwarding accounts."""
    salary_src = tx["src"].str.startswith(SALARY_SOURCE_PREFIX) \
        | (tx["src_idx"] >= 0) & is_payroll[tx["src_idx"].clip(lower=0).to_numpy()]
    return _inflow_share_from(tx, ids, total_in, salary_src)


def _in_from_fast_share(tx: pd.DataFrame, ids: pd.Index, total_in: np.ndarray,
                        fwd72: np.ndarray, pass_through: np.ndarray,
                        is_payroll: np.ndarray) -> np.ndarray:
    """Share of inflow sent by in-network accounts that themselves pass money on
    (forward >= 60% within 72 h and pay out >= 80% of what they receive),
    excluding payroll accounts. This is the 'chain' signal: in a mule network
    money arrives from an account that has just passed it on."""
    s = tx["src_idx"].to_numpy()
    s_safe = np.clip(s, 0, None)
    fast_sender = (s >= 0) & (fwd72[s_safe] >= FAST_SENDER_FWD72) \
        & (pass_through[s_safe] >= FAST_SENDER_PASS) & ~is_payroll[s_safe]
    mask = pd.Series(fast_sender, index=tx.index) & (tx["src"] != tx["dst"])
    return _inflow_share_from(tx, ids, total_in, mask)


def _active_days(tx: pd.DataFrame, ids: pd.Index) -> pd.Series:
    """Distinct calendar days with any activity (either direction)."""
    day = tx["timestamp"].dt.floor("D")
    both = pd.concat([
        pd.DataFrame({"acct": tx.loc[tx["src_idx"] >= 0, "src"],
                      "day": day[tx["src_idx"] >= 0]}),
        pd.DataFrame({"acct": tx.loc[tx["dst_idx"] >= 0, "dst"],
                      "day": day[tx["dst_idx"] >= 0]}),
    ])
    return both.groupby("acct")["day"].nunique().reindex(ids, fill_value=0)


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #
def compute_features(
    accounts: pd.DataFrame,
    transactions: pd.DataFrame,
    as_of: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Compute one row of features per account (index: account_id).

    `as_of` is "today" for account age; default is the last transaction time.

    Censoring caveat: money that arrived less than a window before `as_of` has
    not had the full window to leave, so fwd_share_* slightly under-states
    recent accounts. We keep the simple definition and state it openly.
    """
    ids = pd.Index(accounts["account_id"].astype(str), name="account_id")
    n = len(ids)

    tx = transactions.copy()
    tx["src"] = tx["src"].astype(str)
    tx["dst"] = tx["dst"].astype(str)
    tx["txn_id"] = tx["txn_id"].astype(str)
    tx["amount"] = tx["amount"].astype(float)
    if tx["reported"].map(lambda v: isinstance(v, str)).any():
        # "False" as text would become True below and taint every account.
        raise ValueError("'reported' must be true/false values, not text; "
                         "use muleguard.ingest.prepare_inputs to clean uploaded data")
    tx["reported"] = tx["reported"].fillna(False).astype(bool)
    tx = tx.sort_values(["timestamp", "txn_id"], kind="stable").reset_index(drop=True)
    tx["src_idx"] = ids.get_indexer(tx["src"])
    tx["dst_idx"] = ids.get_indexer(tx["dst"])

    if as_of is None:
        as_of = tx["timestamp"].max() if len(tx) else pd.Timestamp.now()
    t0 = tx["timestamp"].min() if len(tx) else as_of
    hours = ((tx["timestamp"] - t0) / pd.Timedelta(hours=1)).to_numpy(dtype=float)
    amount = tx["amount"].to_numpy(dtype=float)
    src_idx = tx["src_idx"].to_numpy()
    dst_idx = tx["dst_idx"].to_numpy()

    feats = _flow_aggregates(tx, ids)
    total_in = feats["total_in"].to_numpy()
    total_out = feats["total_out"].to_numpy()

    feats["avg_in_amount"] = _safe_div(total_in, feats["n_in"].to_numpy())
    feats["pass_through"] = np.clip(_safe_div(total_out, total_in), 0, PASS_THROUGH_CAP)

    for col, values in _dwell_features(dst_idx, src_idx, hours, amount,
                                       n, total_in).items():
        feats[col] = values

    tainted_in, _, _ = propagate_taint(src_idx, dst_idx, amount,
                                       tx["reported"].to_numpy(), n)
    feats["tainted_in_amount"] = tainted_in
    feats["taint"] = np.clip(_safe_div(tainted_in, total_in), 0, 1)

    feats["large_cp_banks"] = _large_cp_banks(tx, accounts, ids)
    feats["cash_out_share"] = _safe_div(feats["atm_out"].to_numpy(), total_out)
    feats["offramp_share"] = _safe_div(feats["crypto_out"].to_numpy(), total_out)
    feats["exit_share"] = feats["cash_out_share"] + feats["offramp_share"]

    opened = pd.Series(pd.to_datetime(accounts["opened_at"]).to_numpy(), index=ids)
    feats["account_age_days"] = ((as_of - opened) / pd.Timedelta(days=1)).clip(lower=0)
    feats["active_days"] = _active_days(tx, ids)
    feats["n_large_out_dests"] = _large_out_dests(tx, ids)
    is_payroll = _payroll_mask(feats["n_in_sources"].to_numpy(), feats["n_large_out_dests"],
                               feats["taint"].to_numpy())
    feats["salary_in_share"] = _salary_in_share(tx, ids, total_in, is_payroll)
    feats["in_from_fast_share"] = _in_from_fast_share(
        tx, ids, total_in, feats[FAST_SENDER_SHARE_COL].to_numpy(),
        feats["pass_through"].to_numpy(), is_payroll)

    int_cols = ["n_in", "n_out", "n_in_sources", "n_out_dests",
                "large_cp_banks", "active_days", "n_large_out_dests"]
    feats[int_cols] = feats[int_cols].astype("int64")
    float_cols = [c for c in FEATURE_COLUMNS if c not in int_cols]
    feats[float_cols] = feats[float_cols].astype("float64")
    return feats[FEATURE_COLUMNS]
