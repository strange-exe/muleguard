"""A downloadable case file for one suspected ring.

An alert is only useful if the analyst can hand it on: to a colleague, to the
other banks involved, or into a suspicious-transaction report. This builds a
plain Markdown document with everything the screen shows for one ring. Every
figure is a count or a sum from the transactions and the scores; no labels.
"""

from __future__ import annotations

import pandas as pd

from .story import ring_story

MAX_ROWS = 25


def _rs(x: float) -> str:
    return f"Rs {x:,.0f}"


def _table(df: pd.DataFrame) -> str:
    """A small Markdown table (kept local so we need no extra dependency)."""
    head = "| " + " | ".join(df.columns) + " |"
    rule = "| " + " | ".join("---" for _ in df.columns) + " |"
    body = ["| " + " | ".join(str(v).replace("|", "/") for v in row) + " |"
            for row in df.itertuples(index=False)]
    return "\n".join([head, rule, *body])


def case_file(cluster_id: int, members: pd.DataFrame, scored: pd.DataFrame,
              accounts: pd.DataFrame, transactions: pd.DataFrame,
              threshold: float, source: str) -> str:
    """Markdown case file for ring `cluster_id`. `source` says where the data came from."""
    grp = members[members["cluster_id"] == cluster_id]
    flagged = list(grp.loc[~grp["is_bridge"], "account_id"])
    bridges = list(grp.loc[grp["is_bridge"], "account_id"])
    group = set(flagged) | set(bridges)
    bank_of = accounts.set_index("account_id")["bank"]
    tx = transactions

    lines = [f"# MuleGuard case file: suspected ring {cluster_id}", "",
             f"Data: {source}. Alert threshold: score {threshold:.0f} or more.", "",
             "This file lists grounds for review. It is not proof that any account "
             "holder did anything wrong.", "", "## Summary", ""]
    lines += [f"- {s}" for s in ring_story(tx, accounts, scored, flagged, bridges)]

    acct = pd.DataFrame({
        "Account": flagged,
        "Bank": [bank_of.get(a, "?") for a in flagged],
        "Score": [f"{scored.loc[a, 'score']:.0f}" for a in flagged],
        "Why it was flagged": [str(scored.loc[a, "reasons"]) for a in flagged],
    }).sort_values("Score", ascending=False, key=lambda s: s.astype(float))
    lines += ["", f"## Flagged accounts ({len(flagged)})", "", _table(acct)]

    if bridges:
        br = pd.DataFrame({"Account": bridges,
                           "Bank": [bank_of.get(a, "?") for a in bridges],
                           "Score": [f"{scored.loc[a, 'score']:.0f}" for a in bridges]})
        lines += ["", f"## Go-between accounts to review ({len(bridges)})", "",
                  "Not flagged, but they link flagged accounts.", "", _table(br)]

    def moves(part: pd.DataFrame, title: str, note: str) -> list[str]:
        if part.empty:
            return []
        top = part.sort_values("amount", ascending=False).head(MAX_ROWS)
        shown = pd.DataFrame({
            "When": top["timestamp"].dt.strftime("%d %b %H:%M"),
            "From": top["src"], "To": top["dst"], "Amount": top["amount"].map(_rs),
            "Channel": top["channel"],
            "Reported": top["reported"].map({True: "yes", False: ""}),
        })
        more = f" Largest {MAX_ROWS} of {len(part):,} shown." if len(part) > MAX_ROWS else ""
        return ["", f"## {title}", "", f"{note} Total {_rs(part['amount'].sum())}.{more}", "",
                _table(shown)]

    src_in, dst_in = tx["src"].isin(group), tx["dst"].isin(group)
    lines += moves(tx[dst_in & ~src_in], "Money in", "Payments into the group from outside it.")
    lines += moves(tx[src_in & dst_in], "Transfers inside the group",
                   "Payments between the accounts listed above.")
    lines += moves(tx[src_in & tx["channel"].isin(["ATM", "CRYPTO"])], "Cash and crypto exits",
                   "Money that left the banking system.")

    banks = sorted({bank_of.get(a, "?") for a in group})
    lines += ["", "## Who needs to see this", "",
              f"Accounts at {len(banks)} bank(s): {', '.join(banks)}. No single bank holds the "
              "whole chain, so the request to hold funds has to reach each of them.", ""]
    return "\n".join(lines)
