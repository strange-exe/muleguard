"""Replay the period day by day: when would each alert first have been raised?

The benchmark scores a finished month. An analyst does not have the finished
month; they have the data up to today. `replay` re-runs the unchanged detector
on the transactions up to each checkpoint, so we can ask the question a fraud
team cares about: how much of a ring's cash-out was still ahead when the ring
was first flagged?

Nothing here reads labels. A checkpoint sees only transactions at or before its
cut-off and only accounts already opened, so no future information leaks back.
The scorecard was tuned on full 30-day windows; early checkpoints have less
history and are noisier, and we show them as they come out.
"""

from __future__ import annotations

import pandas as pd

from .features import compute_features
from .scoring import DEFAULT_THRESHOLD, score_accounts

EXIT_CHANNELS = ("ATM", "CRYPTO")
RING_MIN_ALERTS = 2  # a ring is raised when this many of its accounts are flagged


def checkpoints(transactions: pd.DataFrame, step_days: int = 1) -> list[pd.Timestamp]:
    """End-of-day cut-offs every `step_days`, always ending at the last transaction."""
    if transactions.empty:
        return []
    first, last = transactions["timestamp"].min(), transactions["timestamp"].max()
    cuts: list[pd.Timestamp] = []
    cut = first.normalize() + pd.Timedelta(days=step_days)
    while cut < last:
        cuts.append(cut)
        cut += pd.Timedelta(days=step_days)
    cuts.append(last)
    return cuts


def replay(accounts: pd.DataFrame, transactions: pd.DataFrame,
           threshold: float = DEFAULT_THRESHOLD,
           step_days: int = 1) -> tuple[pd.DataFrame, pd.Series]:
    """Run the detector at each checkpoint.

    Returns
    -------
    timeline: one row per checkpoint: as_of, day (1 = first day), transactions
        seen so far, flagged (accounts at or above the threshold then),
        new_flagged (flagged for the first time at this checkpoint).
    first_alert: account_id -> the first checkpoint at which it was flagged
        (accounts never flagged are absent). An account can drop below the
        threshold later; its first alert still stands, as it would in a real queue.
    """
    rows = []
    first_alert: dict[str, pd.Timestamp] = {}
    if transactions.empty:
        return (pd.DataFrame(columns=["as_of", "day", "transactions", "flagged", "new_flagged"]),
                pd.Series(first_alert, dtype="datetime64[ns]", name="first_alert"))
    start = transactions["timestamp"].min().normalize()
    opened = pd.to_datetime(accounts["opened_at"])
    for cut in checkpoints(transactions, step_days):
        tx = transactions[transactions["timestamp"] <= cut]
        acc = accounts[opened <= cut]
        scored = score_accounts(compute_features(acc, tx, as_of=cut))
        flagged = scored.index[scored["score"] >= threshold].astype(str)
        new = [a for a in flagged if a not in first_alert]
        for a in new:
            first_alert[a] = cut
        rows.append({"as_of": cut, "day": int((cut - start) / pd.Timedelta(days=1) + 0.999),
                     "transactions": int(len(tx)), "flagged": int(len(flagged)),
                     "new_flagged": int(len(new))})
    return (pd.DataFrame(rows),
            pd.Series(first_alert, dtype="datetime64[ns]", name="first_alert"))


def ring_lead(members: pd.DataFrame, transactions: pd.DataFrame,
              first_alert: pd.Series) -> pd.DataFrame:
    """For each suspected ring: when it was first flagged and what cash-out was still ahead.

    `members` is the ring table from `find_rings` on the full period. A ring
    counts as raised once TWO of its flagged accounts have an alert, which is
    also the smallest group the detector calls a ring. Using the first single
    alert would flatter us: one account can be flagged for its own behaviour
    days before the ring starts moving money. Exits are ATM and crypto payments
    sent by the ring's accounts (bridges included, as in the ring summary).

    Columns: cluster_id, first_alert, exit_total, exit_after_alert,
    share_still_ahead (exit_after_alert / exit_total; NaN when the ring had no exit).
    """
    cols = ["cluster_id", "first_alert", "exit_total", "exit_after_alert", "share_still_ahead"]
    rows = []
    exits = transactions[transactions["channel"].isin(EXIT_CHANNELS)]
    for cid, grp in members.groupby("cluster_id"):
        flagged = grp.loc[~grp["is_bridge"], "account_id"]
        alerts = first_alert.reindex(flagged).dropna().sort_values()
        if len(alerts) < RING_MIN_ALERTS:
            continue
        when = alerts.iloc[RING_MIN_ALERTS - 1]
        ring_exits = exits[exits["src"].isin(set(grp["account_id"]))]
        total = float(ring_exits["amount"].sum())
        after = float(ring_exits.loc[ring_exits["timestamp"] > when, "amount"].sum())
        rows.append({"cluster_id": int(cid), "first_alert": when,
                     "exit_total": round(total, 2), "exit_after_alert": round(after, 2),
                     "share_still_ahead": after / total if total > 0 else float("nan")})
    return pd.DataFrame(rows, columns=cols)
