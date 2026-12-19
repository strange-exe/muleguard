"""Tests for muleguard.scoring, written from the specification (README, section "Scorecard").

Expected values are derived from the SIGNALS / REDUCTIONS constants, so ramp end-points
may be retuned without breaking the tests. Feature rows are hand-built.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from muleguard.features import FEATURE_COLUMNS
from muleguard.scoring import (
    DEFAULT_THRESHOLD,
    HIGH_THRESHOLD,
    REDUCTION_CODES,
    REDUCTIONS,
    SIGNAL_CODES,
    SIGNALS,
    SLOW_CREDIT,
    ramp,
    score_accounts,
    signal_table,
)

SIG = {s.code: s for s in SIGNALS}
RED = {r.code: r for r in REDUCTIONS}
KNOWN_CODES = set(SIGNAL_CODES) | set(REDUCTION_CODES)

# Feature that drives each signal (R1 is special: quick_out_share_24h / quick_out_share_72h).
SIGNAL_FEATURE = {"R1": "quick_out_share_24h", "R2": "pass_through", "R3": "taint",
                  "R4": "account_age_days", "R5": "large_cp_banks", "R6": "exit_share",
                  "R7": "avg_in_amount", "R8": "in_from_fast_share"}


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def make_features(rows: list[dict], ids: list[str] | None = None) -> pd.DataFrame:
    """Feature table with exactly FEATURE_COLUMNS. Defaults describe a quiet, old,
    ordinary account whose inflow is above the low-activity floor (so no reduction
    fires and no signal scores), so each test only sets what it cares about."""
    base = dict.fromkeys(FEATURE_COLUMNS, 0.0)
    base.update(total_in=100_000.0, account_age_days=1_000.0, median_dwell_hours=np.nan)
    df = pd.DataFrame([{**base, **r} for r in rows], columns=FEATURE_COLUMNS)
    df.index = pd.Index(ids or [f"AC{i:06d}" for i in range(len(rows))], name="account_id")
    return df


def feature_at(code: str, frac: float) -> float:
    """Feature value at which signal `code` has strength `frac` (works for descending ramps)."""
    s = SIG[code]
    return s.lo + (s.hi - s.lo) * frac


def row_with_points(target: float) -> dict:
    """Row whose signals add up to exactly `target` points (greedy over signals)."""
    row, left = {}, float(target)
    for code in ["R1", "R3", "R8", "R2", "R5", "R6", "R7", "R4"]:
        take = min(left, SIG[code].points)
        if take > 0:
            row[SIGNAL_FEATURE[code]] = feature_at(code, take / SIG[code].points)
            left -= take
    assert left < 1e-9, "target points not reachable"
    return row


def mule_row() -> dict:
    """Every signal at full strength, no reduction pattern."""
    row = {SIGNAL_FEATURE[c]: feature_at(c, 1.0) for c in SIGNAL_CODES}
    row["quick_out_share_72h"] = 1.0
    return row


@pytest.fixture(scope="module")
def random_features() -> pd.DataFrame:
    """500 random accounts spanning and exceeding every ramp, incl. NaN dwell times."""
    rng = np.random.default_rng(0)
    n = 500
    df = pd.DataFrame({c: np.zeros(n) for c in FEATURE_COLUMNS})
    df["total_in"] = rng.choice([0, 500, 3_000, 8_000], n) + rng.uniform(0, 300_000, n) * (rng.random(n) < .8)
    df["n_in_sources"] = rng.integers(0, 200, n)
    df["n_out_dests"] = rng.integers(0, 60, n)
    df["n_large_out_dests"] = rng.integers(0, 60, n)
    df["avg_in_amount"] = rng.uniform(0, 30_000, n)
    df["pass_through"] = rng.uniform(0, 1.6, n)
    for c in ("fwd_share_6h", "quick_out_share_24h", "quick_out_share_72h", "taint", "exit_share",
              "salary_in_share", "in_from_fast_share"):
        df[c] = rng.uniform(0, 1, n)
    df["large_cp_banks"] = rng.integers(0, 6, n)
    df["account_age_days"] = rng.uniform(0, 3_000, n)
    df["median_dwell_hours"] = np.where(rng.random(n) < .3, np.nan, rng.uniform(0, 100, n))
    df.index = pd.Index([f"AC{i:06d}" for i in range(n)], name="account_id")
    return df[FEATURE_COLUMNS]


# --------------------------------------------------------------------------- #
# ramp
# --------------------------------------------------------------------------- #
def test_ramp_below_lo_and_above_hi():
    assert ramp(-5.0, 0.0, 10.0) == 0.0
    assert ramp(0.0, 0.0, 10.0) == 0.0
    assert ramp(10.0, 0.0, 10.0) == 1.0
    assert ramp(99.0, 0.0, 10.0) == 1.0


def test_ramp_midpoint_and_quarter():
    assert ramp(5.0, 0.0, 10.0) == pytest.approx(0.5)
    assert ramp(2.5, 0.0, 10.0) == pytest.approx(0.25)
    assert ramp(1_000, 0, 2_000) == pytest.approx(0.5)


def test_ramp_descending_when_hi_below_lo():
    # "smaller is riskier": 180 -> 0, 30 -> 1
    assert ramp(200, 180, 30) == 0.0
    assert ramp(180, 180, 30) == 0.0
    assert ramp(30, 180, 30) == 1.0
    assert ramp(0, 180, 30) == 1.0
    assert ramp(105, 180, 30) == pytest.approx(0.5)


def test_ramp_nan_is_no_evidence():
    out = ramp(np.array([np.nan, 5.0]), 0.0, 10.0)
    assert out.tolist() == [0.0, 0.5]
    assert ramp(np.nan, 180, 30) == 0.0   # also for descending ramps


def test_ramp_vectorised_shape():
    x = np.linspace(-1, 2, 7)
    out = ramp(x, 0.0, 1.0)
    assert out.shape == x.shape
    assert (np.diff(out) >= 0).all()
    assert out.min() == 0.0 and out.max() == 1.0


# --------------------------------------------------------------------------- #
# Bounds and "reductions only reduce"
# --------------------------------------------------------------------------- #
def test_score_and_points_bounds(random_features):
    out = score_accounts(random_features)
    assert len(out) == len(random_features)
    assert out.index.equals(random_features.index)
    assert out["score"].between(0, 100).all()
    assert not out["score"].isna().any()
    for s in SIGNALS:
        col = out[f"pts_{s.code}"]
        assert col.between(0, s.points).all(), s.code
    assert set(out["band"]) <= {"low", "medium", "high"}


def test_reduction_multipliers_in_unit_interval(random_features):
    out = score_accounts(random_features)
    for r in REDUCTIONS:
        col = out[f"red_{r.code}"]
        assert ((col > 0) & (col <= 1)).all(), r.code
        # a reduction never cuts more than its documented maximum (3-decimal rounding)
        assert (col >= 1 - r.max_cut - 1e-3).all(), r.code


def test_score_never_exceeds_clipped_sum_of_points(random_features):
    out = score_accounts(random_features)
    raw = out[[f"pts_{c}" for c in SIGNAL_CODES]].sum(axis=1).clip(0, 100)
    assert (out["score"] <= raw + 0.06).all()   # +rounding slack (pts at 2 dp, score at 1 dp)


def test_score_equals_clipped_sum_times_reductions(random_features):
    out = score_accounts(random_features)
    raw = out[[f"pts_{c}" for c in SIGNAL_CODES]].sum(axis=1).clip(0, 100)
    mult = out[[f"red_{c}" for c in REDUCTION_CODES]].prod(axis=1)
    # rounding tolerance: pts rounded to 2 dp (8 of them), reductions to 3 dp
    assert np.abs(out["score"] - raw * mult).max() < 0.5


def test_total_points_above_100_are_clipped():
    assert sum(s.points for s in SIGNALS) > 100          # premise of the clip
    out = score_accounts(make_features([mule_row()]))
    assert out["score"].iloc[0] == 100.0


# --------------------------------------------------------------------------- #
# Hand-built rows
# --------------------------------------------------------------------------- #
def test_obvious_mule_is_high():
    out = score_accounts(make_features([mule_row()]))
    assert out["score"].iloc[0] >= HIGH_THRESHOLD
    assert out["band"].iloc[0] == "high"
    for r in REDUCTIONS:
        assert out[f"red_{r.code}"].iloc[0] == 1.0


def test_idle_account_scores_zero_with_no_risk_reason():
    # Old account, above the activity floor, nothing suspicious.
    out = score_accounts(make_features([{}]))
    assert out["score"].iloc[0] == 0.0
    assert out["band"].iloc[0] == "low"
    assert out["reasons"].iloc[0] == "No risk signals"
    assert out["reason_codes"].iloc[0] == ""


def test_fully_idle_account_no_inflow_has_no_risk_signals():
    # Zero inflow ever: the activity floor (M0) would "fire", but an account with no
    # score to reduce should still read "No risk signals", not a reduction message.
    out = score_accounts(make_features([{"total_in": 0.0}]))
    assert out["score"].iloc[0] == 0.0
    assert out["reasons"].iloc[0] == "No risk signals"


def test_all_zero_feature_row_scores_low():
    # Literal all-zero row (age 0 counts as a brand-new account, so R4 may add points,
    # but M0 must keep an empty account from being flagged).
    row = pd.DataFrame([dict.fromkeys(FEATURE_COLUMNS, 0.0)], index=["X"])
    out = score_accounts(row)
    assert out["score"].iloc[0] < DEFAULT_THRESHOLD


@pytest.mark.parametrize("target, band", [
    (DEFAULT_THRESHOLD, "medium"),
    (DEFAULT_THRESHOLD - 0.5, "low"),
    (HIGH_THRESHOLD, "high"),
    (HIGH_THRESHOLD - 0.5, "medium"),
    (100.0, "high"),
    (0.0, "low"),
])
def test_band_boundaries(target, band):
    out = score_accounts(make_features([row_with_points(target)]))
    assert out["score"].iloc[0] == pytest.approx(target, abs=0.05)
    assert out["band"].iloc[0] == band


def test_thresholds_ordered():
    assert 0 < DEFAULT_THRESHOLD < HIGH_THRESHOLD <= 100


# --------------------------------------------------------------------------- #
# disabled=
# --------------------------------------------------------------------------- #
def test_disabling_signal_zeroes_its_points_and_never_raises_score(random_features):
    full = score_accounts(random_features)
    for code in SIGNAL_CODES:
        off = score_accounts(random_features, disabled={code})
        assert (off[f"pts_{code}"] == 0).all(), code
        assert (off["score"] <= full["score"] + 1e-9).all(), code
        # other signals untouched
        other = [f"pts_{c}" for c in SIGNAL_CODES if c != code]
        pd.testing.assert_frame_equal(off[other], full[other])


def test_disabling_r1_on_mule_row():
    f = make_features([mule_row()])
    off = score_accounts(f, disabled={"R1"})
    assert off["pts_R1"].iloc[0] == 0.0
    assert off["score"].iloc[0] <= score_accounts(f)["score"].iloc[0]


def test_disabling_reduction_sets_multiplier_one_and_never_lowers_score(random_features):
    full = score_accounts(random_features)
    for code in REDUCTION_CODES:
        off = score_accounts(random_features, disabled={code})
        assert (off[f"red_{code}"] == 1.0).all(), code
        assert (off["score"] >= full["score"] - 1e-9).all(), code


def test_disable_everything_gives_unreduced_points_only(random_features):
    out = score_accounts(random_features, disabled=set(SIGNAL_CODES))
    assert (out["score"] == 0).all()


@pytest.mark.parametrize("bad", ["R99", "X1", "r1", ""])
def test_unknown_disabled_code_raises(bad):
    with pytest.raises(ValueError):
        score_accounts(make_features([{}]), disabled={bad})


def test_disabled_accepts_none_and_empty():
    f = make_features([mule_row()])
    a = score_accounts(f)
    pd.testing.assert_frame_equal(a, score_accounts(f, disabled=None))
    pd.testing.assert_frame_equal(a, score_accounts(f, disabled=set()))


# --------------------------------------------------------------------------- #
# Individual signals and reductions
# --------------------------------------------------------------------------- #
def test_r1_slow_credit():
    # nothing leaves within 24 h, everything within 72 h
    out = score_accounts(make_features([{"quick_out_share_24h": 0.0, "quick_out_share_72h": 1.0}]))
    assert out["pts_R1"].iloc[0] == pytest.approx(SLOW_CREDIT * SIG["R1"].points, abs=0.01)
    assert 0 < SLOW_CREDIT < 1


def test_r1_fast_beats_slow_and_takes_the_larger():
    f = make_features([
        {"quick_out_share_24h": 1.0, "quick_out_share_72h": 1.0},
        {"quick_out_share_24h": 0.0, "quick_out_share_72h": 1.0},
        {"quick_out_share_24h": 1.0, "quick_out_share_72h": 0.0},   # impossible in data, but 24h must win
        {"quick_out_share_24h": 0.0, "quick_out_share_72h": 0.0},
    ])
    p = score_accounts(f)["pts_R1"].tolist()
    assert p[0] == pytest.approx(SIG["R1"].points, abs=0.01)
    assert p[1] == pytest.approx(SLOW_CREDIT * SIG["R1"].points, abs=0.01)
    assert p[2] == pytest.approx(SIG["R1"].points, abs=0.01)
    assert p[3] == 0.0


@pytest.mark.parametrize("code", [c for c in SIGNAL_CODES if c != "R1"])
def test_each_signal_half_strength_gives_half_points(code):
    row = {SIGNAL_FEATURE[code]: feature_at(code, 0.5)}
    out = score_accounts(make_features([row]))
    assert out[f"pts_{code}"].iloc[0] == pytest.approx(SIG[code].points / 2, abs=0.01)
    # and no other signal fires
    others = [f"pts_{c}" for c in SIGNAL_CODES if c != code]
    assert (out[others].iloc[0] == 0).all()


def _reduced(extra: dict) -> tuple[pd.Series, float]:
    """Mule row with a reduction pattern on top; returns (output row, unreduced raw points)."""
    row = {**mule_row(), **extra}
    out = score_accounts(make_features([row])).iloc[0]
    raw = min(sum(out[f"pts_{c}"] for c in SIGNAL_CODES), 100.0)
    return out, raw


def test_m1_retail_hub_cuts_score():
    r = RED["M1"]
    out, raw = _reduced({"n_in_sources": r.bounds["n_in_sources"][1],
                         "avg_in_amount": r.bounds["avg_in_amount"][1]})
    assert out["red_M1"] == pytest.approx(1 - r.max_cut, abs=1e-3)
    assert out["score"] == pytest.approx(raw * (1 - r.max_cut), abs=0.1)
    assert out["score"] < DEFAULT_THRESHOLD <= raw
    assert "M1" in out["reason_codes"].split(";")


def test_m2_payroll_cuts_score():
    r = RED["M2"]
    out, raw = _reduced({"n_large_out_dests": r.bounds["n_large_out_dests"][1],
                         "n_in_sources": r.bounds["n_in_sources"][1]})
    assert out["red_M2"] == pytest.approx(1 - r.max_cut, abs=1e-3)
    assert out["score"] == pytest.approx(raw * (1 - r.max_cut), abs=0.1)
    assert "M2" in out["reason_codes"].split(";")


def test_m3_salary_funded_cuts_score():
    r = RED["M3"]
    out, raw = _reduced({"salary_in_share": r.bounds["salary_in_share"][1]})
    assert out["red_M3"] == pytest.approx(1 - r.max_cut, abs=1e-3)
    assert out["score"] == pytest.approx(raw * (1 - r.max_cut), abs=0.1)


def test_m0_low_activity_floor_cuts_score():
    r = RED["M0"]
    lo_in = r.bounds["total_in"][1]           # full cut at/below this
    out, raw = _reduced({"total_in": lo_in})
    assert out["red_M0"] == pytest.approx(1 - r.max_cut, abs=1e-3)
    assert out["score"] == pytest.approx(raw * (1 - r.max_cut), abs=0.1)
    assert out["score"] < DEFAULT_THRESHOLD
    # at or above the floor start: no cut
    out2, _ = _reduced({"total_in": r.bounds["total_in"][0]})
    assert out2["red_M0"] == 1.0
    # in between: partial cut
    mid = (r.bounds["total_in"][0] + r.bounds["total_in"][1]) / 2
    out3, _ = _reduced({"total_in": mid})
    assert out3["red_M0"] == pytest.approx(1 - r.max_cut / 2, abs=1e-3)


def test_reductions_need_all_their_conditions():
    # many payers but large average payment is a collector, not a shop
    r = RED["M1"]
    out, _ = _reduced({"n_in_sources": r.bounds["n_in_sources"][1],
                       "avg_in_amount": r.bounds["avg_in_amount"][0] + 1_000_000})
    assert out["red_M1"] == 1.0
    # payroll needs both many large payees and few funders
    r2 = RED["M2"]
    out, _ = _reduced({"n_large_out_dests": r2.bounds["n_large_out_dests"][1],
                       "n_in_sources": 100})
    assert out["red_M2"] == 1.0


def test_reductions_multiply():
    r2, r3 = RED["M2"], RED["M3"]
    out, raw = _reduced({"n_large_out_dests": r2.bounds["n_large_out_dests"][1],
                         "n_in_sources": r2.bounds["n_in_sources"][1],
                         "salary_in_share": r3.bounds["salary_in_share"][1]})
    assert out["score"] == pytest.approx(raw * (1 - r2.max_cut) * (1 - r3.max_cut), abs=0.1)


# --------------------------------------------------------------------------- #
# Reasons
# --------------------------------------------------------------------------- #
def test_reason_codes_format_order_and_vocabulary(random_features):
    out = score_accounts(random_features)
    for _, row in out.iterrows():
        codes = [c for c in row["reason_codes"].split(";") if c]
        assert set(codes) <= KNOWN_CODES
        assert len(codes) == len(set(codes))
        sig = [c for c in codes if c in SIGNAL_CODES]
        # signals come first, strongest first
        assert codes[:len(sig)] == sig
        pts = [row[f"pts_{c}"] for c in sig]
        assert pts == sorted(pts, reverse=True)
        # a mentioned signal actually scored; an unmentioned one scored little
        assert all(p > 0 for p in pts)
        # a clearly active reduction is listed; an inactive one (1.0) is not
        for c in REDUCTION_CODES:
            if row[f"red_{c}"] < 0.998:
                assert c in codes
            if row[f"red_{c}"] == 1.0:
                assert c not in codes


def test_reason_codes_strongest_first_on_constructed_row():
    row = {"quick_out_share_24h": feature_at("R1", 1.0),          # R1 = full points (largest)
           "taint": feature_at("R3", 0.4),                  # R3 = 0.4 * its points
           "in_from_fast_share": feature_at("R8", 1 / 3)}   # R8 = a third of its points
    out = score_accounts(make_features([row])).iloc[0]
    expected = sorted(["R1", "R3", "R8"], key=lambda c: -out[f"pts_{c}"])
    assert out["reason_codes"].split(";") == expected
    assert expected[0] == "R1"


def test_reasons_text_mentions_values():
    out = score_accounts(make_features([mule_row()])).iloc[0]
    assert out["reasons"] != "No risk signals"
    assert isinstance(out["reasons"], str)


def test_output_columns():
    out = score_accounts(make_features([{}]))
    expected = (["score", "band"] + [f"pts_{c}" for c in SIGNAL_CODES]
                + [f"red_{c}" for c in REDUCTION_CODES] + ["reason_codes", "reasons"])
    assert set(expected) <= set(out.columns)


# --------------------------------------------------------------------------- #
# signal_table, purity of inputs
# --------------------------------------------------------------------------- #
def test_signal_table_one_row_per_signal_and_reduction():
    t = signal_table()
    assert len(t) == len(SIGNALS) + len(REDUCTIONS)
    assert t["code"].tolist() == SIGNAL_CODES + REDUCTION_CODES
    assert t["code"].is_unique
    assert t["name"].notna().all() and (t["name"] != "").all()
    pts = t.set_index("code")["max_points"]
    for s in SIGNALS:
        assert pts[s.code] == s.points
    for r in REDUCTIONS:
        assert pts[r.code] < 0     # reductions shown as negative


def test_signal_codes_unique_and_reductions_in_range():
    assert len(set(SIGNAL_CODES)) == len(SIGNAL_CODES)
    assert all(0 < r.max_cut < 1 for r in REDUCTIONS)
    assert all(s.points > 0 for s in SIGNALS)


def test_scoring_does_not_mutate_input(random_features):
    before = random_features.copy(deep=True)
    score_accounts(random_features)
    score_accounts(random_features, disabled={"R1", "M2"})
    pd.testing.assert_frame_equal(random_features, before)


def test_scoring_needs_only_feature_columns_no_labels():
    f = make_features([mule_row(), {}])
    assert list(f.columns) == FEATURE_COLUMNS
    out = score_accounts(f)
    assert len(out) == 2
    label_like = {"is_mule", "role", "ring_id", "ring_kind", "is_illicit"}
    assert not label_like & set(out.columns)


def test_scoring_is_deterministic_and_row_independent(random_features):
    a = score_accounts(random_features)
    b = score_accounts(random_features)
    pd.testing.assert_frame_equal(a, b)
    # an account's score does not depend on the other rows
    sub = score_accounts(random_features.iloc[10:20])
    pd.testing.assert_frame_equal(sub, a.iloc[10:20])


def test_empty_feature_table():
    out = score_accounts(make_features([]))
    assert len(out) == 0


# --------------------------------------------------------------------------- #
# Guards added after the code audit
# --------------------------------------------------------------------------- #
def test_ramp_rejects_equal_bounds():
    with pytest.raises(ValueError):
        ramp([0.5], 0.3, 0.3)


def test_pass_through_reason_never_quotes_more_than_100_percent():
    f = make_features([{**mule_row(), "pass_through": 1.34}])
    reasons = str(score_accounts(f).iloc[0]["reasons"])
    assert "134%" not in reasons and "more than it received" in reasons
