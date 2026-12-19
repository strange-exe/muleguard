"""Explainable additive scorecard for money-mule risk.

How a score is built
--------------------
1. Each *signal* (R1..R8) turns one behaviour into points with a piecewise-linear
   ramp: 0 points at or below `lo`, full points at or above `hi`, a straight line
   in between (a ramp may run downwards, e.g. "newer account = more points").
2. The points are summed and clipped to 0..100.
3. Each *reduction* (M0..M3) is a multiplier in (0, 1] for a known innocent
   pattern that otherwise looks like a mule (a shop, a payroll account, a salaried
   remitter, an almost-idle account). The score is multiplied by all of them.

Why a scorecard and not a model: every point can be traced to one number an
analyst can check, the weights can be argued about in plain language, and the same
table works on any bank's data without training labels.

Golden rule: this module reads the feature table only. It never sees labels.
All ramp values were tuned on the `standard` scenario (seeds 1-5) only. After the
synthetic worlds were made harder, one change was made, again using standard seeds
1-5 only: R1 and R8 read the newest-first "quick out" shares instead of the FIFO
shares, because FIFO hides fast pass-through in accounts that already hold a balance.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

DEFAULT_THRESHOLD = 50.0   # score at or above this raises an alert
HIGH_THRESHOLD = 70.0      # score at or above this is "high" risk

# R1 gives slow movers partial credit: money that leaves within 72 h earns this
# fraction of the points that the same share leaving within 24 h would earn.
SLOW_CREDIT = 0.7


def ramp(x, lo: float, hi: float) -> np.ndarray:
    """Piecewise-linear 0..1 ramp: 0 at `lo`, 1 at `hi`, linear in between.

    Works in both directions (hi < lo means "smaller is riskier"). NaN counts as 0,
    i.e. "no evidence", never as risk.
    """
    if hi == lo:
        raise ValueError("ramp needs lo != hi")
    x = np.asarray(x, dtype=float)
    out = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return np.nan_to_num(out, nan=0.0)


@dataclass(frozen=True)
class Signal:
    """One additive risk signal. `feature` names the feature column it reads."""

    code: str
    name: str
    points: float
    feature: str
    lo: float
    hi: float
    description: str


@dataclass(frozen=True)
class Reduction:
    """A multiplier in (0, 1] for an innocent look-alike pattern.

    `max_cut` is the largest share of the score it can remove; `bounds` holds the
    ramp end-points of each feature it reads (for display in the dashboard).
    """

    code: str
    name: str
    max_cut: float
    feature: str
    bounds: dict[str, tuple[float, float]] = field(default_factory=dict)
    description: str = ""


# --------------------------------------------------------------------------- #
# The frozen table (values chosen on standard seeds 1-5; see README)
# --------------------------------------------------------------------------- #
SIGNALS: list[Signal] = [
    Signal("R1", "Rapid pass-through", 30, "quick_out_share_24h / quick_out_share_72h", 0.30, 0.80,
           "Share of incoming money followed by a matching outflow within 24 h (newest "
           f"money first); within 72 h earns {SLOW_CREDIT:.0%} of the credit so slow movers "
           "are not invisible."),
    Signal("R3", "Funds from reported fraud", 25, "taint", 0.05, 0.30,
           "Share of inflow traceable (pro-rata, in time order) to payments that victims reported."),
    Signal("R2", "Low retention", 10, "pass_through", 0.70, 0.95,
           "Money out divided by money in: a mule keeps only a small cut."),
    Signal("R4", "New account", 10, "account_age_days", 180, 30,
           "Recruited mules often open fresh accounts; older accounts earn no points."),
    Signal("R5", "Cross-bank spread", 10, "large_cp_banks", 1, 4,
           "Number of different banks among counterparties of transfers of Rs 5,000 or more."),
    Signal("R6", "Exit as cash or off-ramp", 10, "exit_share", 0.30, 0.80,
           "Share of outgoing money withdrawn at ATMs or sent to a crypto exchange."),
    Signal("R7", "Large incoming payments", 5, "avg_in_amount", 3_000, 15_000,
           "Average size of incoming payments (rupees)."),
    Signal("R8", "Fed by pass-through accounts", 15, "in_from_fast_share", 0.30, 0.80,
           "Share of inflow sent by accounts that themselves pass money straight on "
           "(the chain pattern of a mule network); payroll senders excluded."),
]

REDUCTIONS: list[Reduction] = [
    Reduction("M0", "Low activity floor", 0.80, "total_in",
              {"total_in": (5_000, 1_000)},
              "An account that received under Rs 5,000 in the window cannot score high "
              "from ratios alone; the cut reaches 80% at Rs 1,000 or less."),
    Reduction("M1", "Retail hub", 0.60, "n_in_sources, avg_in_amount",
              {"n_in_sources": (30, 120), "avg_in_amount": (5_000, 2_000)},
              "Many distinct payers each paying small amounts looks like a shop or a "
              "popular student, not a collector."),
    Reduction("M2", "Disbursement (payroll)", 0.60, "n_large_out_dests, n_in_sources",
              {"n_large_out_dests": (10, 40), "n_in_sources": (5, 2)},
              "One or two funders paying many people Rs 5,000+ looks like payroll; mules "
              "pass money to one to three next hops."),
    Reduction("M3", "Salary-funded", 0.60, "salary_in_share",
              {"salary_in_share": (0.50, 0.90)},
              "Inflow that is mostly salary (from an employer or payroll account) is a "
              "remitter or ordinary earner forwarding their own pay."),
]

SIGNAL_CODES = [s.code for s in SIGNALS]
REDUCTION_CODES = [r.code for r in REDUCTIONS]
_SIG = {s.code: s for s in SIGNALS}
_RED = {r.code: r for r in REDUCTIONS}

# Signals below this many points are not mentioned in the plain-English reasons.
REASON_MIN_POINTS = 1.0


# --------------------------------------------------------------------------- #
# Signal and reduction maths
# --------------------------------------------------------------------------- #
def _col(f: pd.DataFrame, name: str) -> np.ndarray:
    return f[name].to_numpy(dtype=float)


def signal_fraction(code: str, f: pd.DataFrame) -> np.ndarray:
    """0..1 strength of a signal for every row of the feature table."""
    s = _SIG[code]
    if code == "R1":
        fast = ramp(_col(f, "quick_out_share_24h"), s.lo, s.hi)
        slow = SLOW_CREDIT * ramp(_col(f, "quick_out_share_72h"), s.lo, s.hi)
        return np.maximum(fast, slow)
    return ramp(_col(f, s.feature), s.lo, s.hi)


def reduction_multiplier(code: str, f: pd.DataFrame) -> np.ndarray:
    """Multiplier in (0, 1] for every row: 1 = no reduction."""
    r = _RED[code]
    strength = np.ones(len(f))
    for feat, (lo, hi) in r.bounds.items():
        strength = strength * ramp(_col(f, feat), lo, hi)
    return 1.0 - r.max_cut * strength


# --------------------------------------------------------------------------- #
# Plain-English reasons
# --------------------------------------------------------------------------- #
def _fmt_rs(x: float) -> str:
    return f"Rs {x:,.0f}"


def _signal_text(code: str, row: pd.Series) -> str:
    if code == "R1":
        return (f"{row['quick_out_share_24h']:.0%} of incoming money was followed out within "
                f"24 hours ({row['quick_out_share_72h']:.0%} within 72 hours)")
    if code == "R2":
        if row['pass_through'] > 1.0:
            return "sent on more than it received in the period (it drew on an earlier balance)"
        return f"sent on {row['pass_through']:.0%} of the money it received"
    if code == "R3":
        return f"{row['taint']:.0%} of inflow traceable to reported fraud"
    if code == "R4":
        return f"account opened only {row['account_age_days']:.0f} days ago"
    if code == "R5":
        return f"large transfers with accounts at {int(row['large_cp_banks'])} different banks"
    if code == "R6":
        return f"{row['exit_share']:.0%} of outgoing money left as cash or crypto"
    if code == "R7":
        return f"average incoming payment {_fmt_rs(row['avg_in_amount'])}"
    if code == "R8":
        return (f"{row['in_from_fast_share']:.0%} of inflow came from accounts that "
                "themselves pass money straight on")
    raise KeyError(code)


def _reduction_text(code: str, row: pd.Series, mult: float) -> str:
    cut = f"score cut by {1 - mult:.0%}"
    if code == "M0":
        return f"{cut}: only {_fmt_rs(row['total_in'])} received in total"
    if code == "M1":
        return (f"{cut}: {int(row['n_in_sources'])} different payers averaging "
                f"{_fmt_rs(row['avg_in_amount'])} looks like a shop")
    if code == "M2":
        return (f"{cut}: pays {int(row['n_large_out_dests'])} people large sums from "
                f"{int(row['n_in_sources'])} funder(s), like payroll")
    if code == "M3":
        return f"{cut}: {row['salary_in_share']:.0%} of inflow is salary"
    raise KeyError(code)


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #
def score_accounts(features: pd.DataFrame, disabled: set[str] | None = None) -> pd.DataFrame:
    """Score every account (index of `features`, i.e. account_id).

    `disabled` switches signals (their points become 0) or reductions (their
    multiplier becomes 1) off, for ablation studies.

    Returns columns: score (0-100), band (low/medium/high), pts_<CODE> per signal,
    red_<CODE> per reduction, reason_codes (";"-joined, strongest first) and
    reasons (plain English with the actual values).
    """
    disabled = set(disabled or ())
    unknown = disabled - set(SIGNAL_CODES) - set(REDUCTION_CODES)
    if unknown:
        raise ValueError(f"unknown codes in disabled: {sorted(unknown)}")

    f = features
    out = pd.DataFrame(index=f.index)
    pts = {}
    for s in SIGNALS:
        p = 0.0 if s.code in disabled else s.points * signal_fraction(s.code, f)
        pts[s.code] = np.broadcast_to(p, (len(f),)).astype(float)
    red = {}
    for r in REDUCTIONS:
        red[r.code] = (np.ones(len(f)) if r.code in disabled
                       else reduction_multiplier(r.code, f))

    raw = np.clip(np.sum(list(pts.values()), axis=0), 0, 100) if pts else np.zeros(len(f))
    mult = np.prod(list(red.values()), axis=0) if red else np.ones(len(f))
    score = np.round(raw * mult, 1)

    out["score"] = score
    out["band"] = np.where(score >= HIGH_THRESHOLD, "high",
                           np.where(score >= DEFAULT_THRESHOLD, "medium", "low"))
    for code in SIGNAL_CODES:
        out[f"pts_{code}"] = np.round(pts[code], 2)
    for code in REDUCTION_CODES:
        out[f"red_{code}"] = np.round(red[code], 3)

    codes_col, reasons_col = [], []
    pts_df = pd.DataFrame(pts, index=f.index)
    red_df = pd.DataFrame(red, index=f.index)
    for (_acct, prow), (_, rrow), (_, frow) in zip(pts_df.iterrows(), red_df.iterrows(),
                                                  f.iterrows(), strict=True):
        active = sorted(((c, v) for c, v in prow.items() if v >= REASON_MIN_POINTS),
                        key=lambda cv: -cv[1])
        # A reduction is only a reason when there were points for it to reduce.
        cuts = [(c, v) for c, v in rrow.items() if v < 0.999] if active else []
        codes_col.append(";".join([c for c, _ in active] + [c for c, _ in cuts]))
        parts = [_signal_text(c, frow) for c, _ in active]
        parts += [_reduction_text(c, frow, v) for c, v in cuts]
        text = "; ".join(parts)
        reasons_col.append(text[:1].upper() + text[1:] if text else "No risk signals")
    out["reason_codes"] = codes_col
    out["reasons"] = reasons_col
    return out


def signal_table() -> pd.DataFrame:
    """The scorecard as a table, for the dashboard and README."""
    rows = [{"code": s.code, "name": s.name, "max_points": s.points, "feature": s.feature,
             "ramp_from": s.lo, "ramp_to": s.hi, "description": s.description}
            for s in SIGNALS]
    rows += [{"code": r.code, "name": r.name, "max_points": -r.max_cut, "feature": r.feature,
              "ramp_from": "; ".join(f"{k} {v[0]:g}" for k, v in r.bounds.items()),
              "ramp_to": "; ".join(f"{k} {v[1]:g}" for k, v in r.bounds.items()),
              "description": r.description}
             for r in REDUCTIONS]
    return pd.DataFrame(rows)
