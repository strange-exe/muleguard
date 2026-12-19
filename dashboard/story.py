"""Plain-English summary of one suspected ring, for the analyst who must explain it.

Every sentence is a count or a sum read straight from the transactions and the
scores. Nothing here reads ground-truth labels, and nothing is an estimate.
"""

from __future__ import annotations

from collections import Counter

import pandas as pd

from muleguard.scoring import SIGNALS

_SIGNAL_NAME = {s.code: s.name for s in SIGNALS}


def _rs(x: float) -> str:
    return f"Rs {x:,.0f}"


def _plural(n: int, word: str) -> str:
    return f"{n:,} {word}" + ("" if n == 1 else "s")


def ring_story(transactions: pd.DataFrame, accounts: pd.DataFrame, scored: pd.DataFrame,
               flagged_ids: list[str], bridge_ids: list[str]) -> list[str]:
    """Sentences describing who is in the ring, and money in, through and out.

    `flagged_ids` are the ring's flagged accounts, `bridge_ids` its unflagged
    go-between accounts. "The group" below means both together.
    """
    group = set(flagged_ids) | set(bridge_ids)
    if not group:
        return []
    tx = transactions
    src_in, dst_in = tx["src"].isin(group), tx["dst"].isin(group)
    inside = tx[src_in & dst_in]
    came_in = tx[dst_in & ~src_in]
    went_out = tx[src_in & ~dst_in]
    cash = went_out[went_out["dst"] == "CASH"]
    crypto = went_out[went_out["dst"].str.startswith("EXT_EXCHANGE")]
    reported = came_in[came_in["reported"]]

    banks = sorted(accounts.loc[accounts["account_id"].isin(group), "bank"]
                   .astype(str).str.replace("BANK_", "").unique())
    lines = []
    who = (f"**Who.** {_plural(len(flagged_ids), 'flagged account')} at "
           f"{_plural(len(banks), 'bank')} ({', '.join(banks)})")
    if bridge_ids:
        who += (f", linked through {_plural(len(bridge_ids), 'unflagged go-between account')} "
                "that should be reviewed")
    lines.append(who + ".")

    money_in = f"**Money in.** {_rs(came_in['amount'].sum())} arrived from " \
               f"{_plural(came_in['src'].nunique(), 'outside sender')} in {_plural(len(came_in), 'payment')}"
    if len(reported):
        money_in += (f"; {len(reported):,} of those payments ({_rs(reported['amount'].sum())}) "
                     f"{'was' if len(reported) == 1 else 'were'} reported as fraud by the sender")
    lines.append(money_in + ".")

    lines.append(f"**Passed along.** {_rs(inside['amount'].sum())} moved between the group's own "
                 f"accounts in {_plural(len(inside), 'transfer')}.")

    total_out = float(went_out["amount"].sum())
    exit_amt = float(cash["amount"].sum() + crypto["amount"].sum())
    parts = []
    if len(cash):
        parts.append(f"{_rs(cash['amount'].sum())} was withdrawn as cash")
    if len(crypto):
        parts.append(f"{_rs(crypto['amount'].sum())} went to a crypto exchange")
    out = "**Money out.** " + (" and ".join(parts) if parts else "No cash or crypto exit seen")
    if total_out > 0 and parts:
        out += f": {exit_amt / total_out:.0%} of everything that left the group"
    lines.append(out + ".")

    active = pd.concat([inside, cash, crypto])
    if active.empty:
        active = tx[src_in | dst_in]
    if not active.empty:
        first, last = active["timestamp"].min(), active["timestamp"].max()
        days = (last.normalize() - first.normalize()).days + 1
        lines.append("**When.** Transfers inside the group and its cash or crypto exits ran from "
                     f"{first:%d %b} to {last:%d %b} ({_plural(days, 'day')}).")

    codes = Counter(c.strip() for cell in scored.loc[list(flagged_ids), "reason_codes"].astype(str)
                    for c in cell.replace(";", ",").split(",") if c.strip() in _SIGNAL_NAME)
    if codes:
        top = ", ".join(f"{_SIGNAL_NAME[c].lower()} ({n} of {len(flagged_ids)})"
                        for c, n in codes.most_common(3))
        lines.append(f"**Why flagged.** Most common signals: {top}.")
    return lines
