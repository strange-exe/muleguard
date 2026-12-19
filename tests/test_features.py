"""Tests for muleguard.features, built on tiny hand-made worlds."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import pytest

from muleguard.features import (
    FEATURE_COLUMNS,
    compute_features,
    fifo_matches,
    propagate_taint,
)

T0 = pd.Timestamp("2026-01-01")


def make_accounts(ids, banks=None) -> pd.DataFrame:
    banks = banks or {}
    return pd.DataFrame({
        "account_id": list(ids),
        "bank": [banks.get(i, "BANK_A") for i in ids],
        "opened_at": [T0 - pd.Timedelta(days=100)] * len(ids),
    })


def make_txns(rows) -> pd.DataFrame:
    """rows: (hour, src, dst, amount[, channel[, reported]])."""
    out = []
    for k, r in enumerate(rows):
        hour, src, dst, amount = r[:4]
        channel = r[4] if len(r) > 4 else "UPI"
        reported = r[5] if len(r) > 5 else False
        out.append({"txn_id": f"T{k:07d}", "timestamp": T0 + pd.Timedelta(hours=hour),
                    "src": src, "dst": dst, "amount": float(amount),
                    "channel": channel, "reported": bool(reported)})
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- #
# FIFO
# --------------------------------------------------------------------------- #
def test_fifo_plan_worked_example():
    amt, dwell = fifo_matches(np.array([0.0, 1.0]), np.array([10_000.0, 10_000.0]),
                              np.array([2.0]), np.array([9_000.0]))
    assert amt.tolist() == [9_000.0]
    assert dwell.tolist() == [2.0]

    acc = make_accounts(["A"])
    tx = make_txns([(0, "EXT_OTHER_1", "A", 10_000), (1, "EXT_OTHER_2", "A", 10_000),
                    (2, "A", "EXT_OTHER_3", 9_000)])
    f = compute_features(acc, tx).loc["A"]
    assert f["fwd_share_24h"] == pytest.approx(0.45)
    assert f["fwd_share_6h"] == pytest.approx(0.45)
    assert f["median_dwell_hours"] == pytest.approx(2.0)


def test_fifo_debit_spans_credits_and_unmatched_shortfall():
    # 100 at 0h, 100 at 10h; send 150 at 20h (100 dwelt 20h, 50 dwelt 10h);
    # then send 200 at 30h: only 50 left to match, 150 is unseen opening balance.
    amt, dwell = fifo_matches(np.array([0.0, 10.0]), np.array([100.0, 100.0]),
                              np.array([20.0, 30.0]), np.array([150.0, 200.0]))
    assert amt.tolist() == [100.0, 50.0, 50.0]
    assert dwell.tolist() == [20.0, 10.0, 20.0]


def test_fifo_debit_cannot_use_future_credit():
    amt, _ = fifo_matches(np.array([5.0]), np.array([100.0]),
                          np.array([1.0]), np.array([100.0]))
    assert amt.size == 0


# --------------------------------------------------------------------------- #
# Taint
# --------------------------------------------------------------------------- #
def test_taint_three_hop_chain_dilutes():
    # Victim V reports 10,000 to collector C. C also has 10,000 clean money
    # (arrived earlier), so its forwarding to L1 is 50% tainted. L1 adds
    # 10,000 clean, so L2 receives a 25%-tainted payment.
    acc = make_accounts(["V", "C", "L1", "L2"])
    tx = make_txns([
        (0, "EXT_EMPLOYER_1", "V", 50_000),
        (1, "EXT_OTHER_1", "C", 10_000),
        (2, "V", "C", 10_000, "UPI", True),
        (3, "C", "L1", 20_000),
        (4, "EXT_OTHER_2", "L1", 20_000),
        (5, "L1", "L2", 40_000),
    ])
    f = compute_features(acc, tx)
    assert f.loc["C", "taint"] == pytest.approx(0.5)
    assert f.loc["L1", "taint"] == pytest.approx(10_000 / 40_000)
    assert f.loc["L2", "taint"] == pytest.approx(0.25)
    assert f.loc["L2", "tainted_in_amount"] == pytest.approx(10_000)
    assert f.loc["V", "taint"] == 0.0


def test_taint_respects_time_order():
    # A sends 500 to B BEFORE the reported payment reaches A: B stays clean.
    # (Ignoring order, as in the original plan, would give B taint 0.5.)
    acc = make_accounts(["A", "B", "V"])
    tx = make_txns([
        (0, "EXT_OTHER_1", "A", 1_000),
        (1, "A", "B", 500),
        (2, "V", "A", 1_000, "UPI", True),
    ])
    f = compute_features(acc, tx)
    assert f.loc["B", "taint"] == 0.0
    assert f.loc["A", "taint"] == pytest.approx(0.5)


def test_merchant_gets_near_zero_taint():
    acc = make_accounts(["M", "C", "V"])
    rows = [(0, "V", "C", 10_000, "UPI", True), (1, "C", "M", 200)]
    rows += [(2 + i, f"EXT_OTHER_{i}", "M", 5_000) for i in range(40)]
    f = compute_features(acc, make_txns(rows))
    assert f.loc["C", "taint"] == pytest.approx(1.0)
    assert 0 < f.loc["M", "taint"] < 0.002


def test_cycle_does_not_create_taint():
    acc = make_accounts(["A", "B", "V"])
    rows = [(0, "EXT_OTHER_1", "A", 1_000), (1, "V", "A", 1_000, "UPI", True)]
    rows += [(2 + 2 * k, "A", "B", 1_500) for k in range(10)]
    rows += [(3 + 2 * k, "B", "A", 1_500) for k in range(10)]
    rows.sort(key=lambda r: r[0])
    tx = make_txns(rows)
    f = compute_features(acc, tx)
    assert f["taint"].between(0, 1).all()
    # Tainted money in the system never exceeds what was reported, at any time.
    _check_conservation(acc, tx)


# --------------------------------------------------------------------------- #
# Helpers + other columns
# --------------------------------------------------------------------------- #
def _check_conservation(acc: pd.DataFrame, tx: pd.DataFrame) -> None:
    """After every prefix of transactions, tainted balance <= balance per
    account and total tainted balance <= cumulative reported amount."""
    tx = tx.sort_values(["timestamp", "txn_id"], kind="stable")
    ids = pd.Index(acc["account_id"])
    s = ids.get_indexer(tx["src"])
    d = ids.get_indexer(tx["dst"])
    a = tx["amount"].to_numpy(float)
    r = tx["reported"].to_numpy(bool)
    for k in range(1, len(tx) + 1):
        _, bal, tb = propagate_taint(s[:k], d[:k], a[:k], r[:k], len(ids))
        assert (tb >= -1e-9).all()
        assert (tb <= bal + 1e-6).all()
        reported_so_far = a[:k][r[:k] & (d[:k] >= 0)].sum()
        assert tb.sum() <= reported_so_far + 1e-6


def test_other_columns():
    acc = make_accounts(["A", "B", "C"], banks={"A": "BANK_A", "B": "BANK_B",
                                                 "C": "BANK_C"})
    tx = make_txns([
        (0, "B", "A", 6_000),
        (1, "C", "A", 6_000),
        (2, "A", "CASH", 3_000, "ATM"),
        (3, "A", "EXT_EXCHANGE_1", 1_000, "CRYPTO"),
        (30, "A", "B", 4_000),        # below 5,000: does not count for banks
        (31, "A", "EXT_BILLER_1", 2_000),
    ])
    f = compute_features(acc, tx, as_of=T0 + pd.Timedelta(days=10))
    a = f.loc["A"]
    assert a["total_in"] == 12_000 and a["total_out"] == 10_000
    assert a["n_in"] == 2 and a["n_out"] == 4
    assert a["n_in_sources"] == 2 and a["n_out_dests"] == 4
    assert a["avg_in_amount"] == 6_000 and a["median_in_amount"] == 6_000
    assert a["pass_through"] == pytest.approx(10_000 / 12_000)
    assert a["large_cp_banks"] == 2
    assert a["cash_out_share"] == pytest.approx(0.3)
    assert a["offramp_share"] == pytest.approx(0.1)
    assert a["exit_share"] == pytest.approx(0.4)
    assert a["account_age_days"] == pytest.approx(110)
    assert a["active_days"] == 2
    assert a["in_burst_share"] == pytest.approx(1.0)
    assert f.loc["B", "large_cp_banks"] == 1


def test_inactive_account_and_columns():
    acc = make_accounts(["A", "IDLE"])
    tx = make_txns([(0, "EXT_OTHER_1", "A", 100)])
    with np.errstate(all="raise"):
        f = compute_features(acc, tx)
    assert list(f.columns) == FEATURE_COLUMNS
    assert f.index.name == "account_id"
    assert list(f.index) == ["A", "IDLE"]
    idle = f.loc["IDLE"]
    assert np.isnan(idle["median_dwell_hours"])
    assert (idle.drop("median_dwell_hours").drop("account_age_days") == 0).all()
    assert all(dt.kind in "fi" for dt in f.dtypes)


# --------------------------------------------------------------------------- #
# Random worlds
# --------------------------------------------------------------------------- #
def random_world(n_acc: int, n_tx: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    ids = [f"AC{i:06d}" for i in range(n_acc)]
    acc = pd.DataFrame({
        "account_id": ids,
        "bank": rng.choice(["BANK_A", "BANK_B", "BANK_C", "BANK_D", "BANK_E"], n_acc),
        "opened_at": T0 - pd.to_timedelta(rng.integers(1, 2000, n_acc), unit="D"),
    })
    pool = np.array(ids + ["CASH", "EXT_EMPLOYER_1", "EXT_BILLER_1",
                           "EXT_EXCHANGE_1", "EXT_OTHER_1"])
    src = rng.choice(pool, n_tx)
    dst = rng.choice(pool, n_tx)
    tx = pd.DataFrame({
        "txn_id": [f"T{k:07d}" for k in range(n_tx)],
        "timestamp": T0 + pd.to_timedelta(np.sort(rng.uniform(0, 24 * 60, n_tx)), unit="h"),
        "src": src, "dst": dst,
        "amount": np.round(rng.lognormal(8, 1.2, n_tx), 2) + 0.01,
        "channel": rng.choice(["UPI", "IMPS", "NEFT", "ATM", "CRYPTO"], n_tx),
        "reported": rng.random(n_tx) < 0.03,
    })
    return acc, tx


@pytest.mark.parametrize("seed", range(8))
def test_random_properties(seed):
    acc, tx = random_world(12, 80, seed)
    f = compute_features(acc, tx)
    for col in ["fwd_share_6h", "fwd_share_24h", "fwd_share_72h", "taint",
                "cash_out_share", "offramp_share", "exit_share", "in_burst_share"]:
        assert f[col].between(0, 1 + 1e-9).all(), col
    assert (f["fwd_share_6h"] <= f["fwd_share_24h"] + 1e-12).all()
    assert (f["fwd_share_24h"] <= f["fwd_share_72h"] + 1e-12).all()
    assert f["pass_through"].between(0, 1.5).all()
    assert (f["tainted_in_amount"] <= f["total_in"] + 1e-6).all()
    _check_conservation(acc, tx)


def test_runtime_2000_accounts_100k_transactions():
    acc, tx = random_world(2_000, 100_000, seed=1)
    start = time.perf_counter()
    f = compute_features(acc, tx)
    elapsed = time.perf_counter() - start
    print(f"compute_features on 2,000 accounts / 100,000 txns: {elapsed:.2f} s")
    assert len(f) == 2_000
    assert elapsed < 10


# --------------------------------------------------------------------------- #
# Newest-first matching ("quick out" shares)
# --------------------------------------------------------------------------- #
def test_newest_first_matches_the_payment_that_just_arrived():
    # Old balance of 100 at hour 0, new payment of 50 at hour 100, 50 leaves at hour 101.
    args = (np.array([0.0, 100.0]), np.array([100.0, 50.0]), np.array([101.0]), np.array([50.0]))
    amt, dwell = fifo_matches(*args)
    assert amt.tolist() == [50.0] and dwell.tolist() == [101.0]      # FIFO: the old money left
    amt, dwell = fifo_matches(*args, newest_first=True)
    assert amt.tolist() == [50.0] and dwell.tolist() == [1.0]        # newest first: the new money left


def test_quick_out_share_sees_pass_through_behind_an_old_balance():
    # A rented account: salary sits in the account, then stranger money passes straight through.
    acc = make_accounts(["R", "X"])
    tx = make_txns([
        (0, "EXT_EMPLOYER_1", "R", 100_000),
        (200, "EXT_OTHER_1", "R", 50_000),
        (201, "R", "X", 50_000),
    ])
    f = compute_features(acc, tx).loc["R"]
    assert f["fwd_share_24h"] == pytest.approx(0.0)                 # FIFO pairs it with the salary
    assert f["quick_out_share_24h"] == pytest.approx(50_000 / 150_000)
    assert f["quick_out_share_72h"] == pytest.approx(50_000 / 150_000)


def test_quick_out_share_equals_fifo_share_without_a_standing_balance():
    acc = make_accounts(["M", "X"])
    tx = make_txns([(0, "EXT_OTHER_1", "M", 10_000), (2, "M", "X", 9_000)])
    f = compute_features(acc, tx).loc["M"]
    assert f["quick_out_share_24h"] == pytest.approx(f["fwd_share_24h"]) == pytest.approx(0.9)


# --------------------------------------------------------------------------- #
# Salary share, payroll recognition and the chain signal (drive M3 and R8)
# --------------------------------------------------------------------------- #
def _payroll_world(n_payees: int):
    """FUND pays P once; P pays `n_payees` people Rs 6,000 each an hour later."""
    payees = [f"E{i:02d}" for i in range(n_payees)]
    acc = make_accounts(["FUND", "P", *payees])
    tx = make_txns([(0, "FUND", "P", 6_000 * n_payees),
                    *[(1, "P", e, 6_000) for e in payees]])
    return compute_features(acc, tx, as_of=T0 + pd.Timedelta(days=10)), payees


def test_salary_share_counts_external_employer_inflow():
    acc = make_accounts(["A", "B"])
    tx = make_txns([(0, "EXT_EMPLOYER_1", "A", 30_000), (1, "B", "A", 10_000)])
    f = compute_features(acc, tx, as_of=T0 + pd.Timedelta(days=10))
    assert f.loc["A", "salary_in_share"] == pytest.approx(0.75)
    assert f.loc["B", "salary_in_share"] == 0


def test_payroll_account_is_recognised_by_behaviour_at_ten_payees():
    f, payees = _payroll_world(10)
    assert (f.loc[payees, "salary_in_share"] == 1.0).all()
    # The payroll account forwards everything within the hour, but its payees are
    # not "fed by a pass-through account": payroll is excluded from the chain signal.
    assert (f.loc[payees, "in_from_fast_share"] == 0).all()


def test_nine_payees_is_not_payroll():
    f, payees = _payroll_world(9)
    assert (f.loc[payees, "salary_in_share"] == 0).all()
    assert (f.loc[payees, "in_from_fast_share"] == 1.0).all()


def test_chain_signal_needs_a_sender_that_passes_money_on_quickly():
    acc = make_accounts(["FAST", "SLOW", "X", "Y"])
    tx = make_txns([
        (0, "EXT_OTHER_1", "FAST", 10_000), (2, "FAST", "X", 10_000),
        (0, "EXT_OTHER_2", "SLOW", 10_000), (100, "SLOW", "Y", 10_000),
    ])
    f = compute_features(acc, tx, as_of=T0 + pd.Timedelta(days=10))
    assert f.loc["X", "in_from_fast_share"] == pytest.approx(1.0)
    assert f.loc["Y", "in_from_fast_share"] == 0


def _fan_out_ring(n_mules: int, reported: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Victims -> collector -> hub -> n mules -> cash: a ring shaped like a payroll run."""
    t0 = pd.Timestamp("2025-06-01 09:00")
    mules = [f"M{i:02d}" for i in range(n_mules)]
    accounts = pd.DataFrame({"account_id": ["COL", "HUB", *mules], "bank": "B",
                             "opened_at": pd.Timestamp("2025-05-01")})
    rows = [(t0 + pd.Timedelta(minutes=i), f"VICTIM{i}", "COL", 6000.0 * n_mules / 12, "UPI", reported)
            for i in range(12)]
    rows.append((t0 + pd.Timedelta(hours=1), "COL", "HUB", 6000.0 * n_mules, "IMPS", False))
    for i, m in enumerate(mules):
        rows.append((t0 + pd.Timedelta(hours=2, minutes=i), "HUB", m, 6000.0, "IMPS", False))
        rows.append((t0 + pd.Timedelta(hours=3, minutes=i), m, "CASH", 6000.0, "ATM", False))
    tx = pd.DataFrame(rows, columns=["timestamp", "src", "dst", "amount", "channel", "reported"])
    tx.insert(0, "txn_id", [f"T{i:04d}" for i in range(len(tx))])
    return accounts, tx


def test_a_hub_fed_by_reported_fraud_is_not_treated_as_payroll():
    """Ten or more payees used to make the hub 'payroll' and its mules 'salary-funded'."""
    from muleguard.scoring import DEFAULT_THRESHOLD, score_accounts
    for n in (9, 10, 15):
        accounts, tx = _fan_out_ring(n, reported=True)
        f = compute_features(accounts, tx)
        assert (f.loc[f.index.str.startswith("M"), "salary_in_share"] == 0).all(), n
        scores = score_accounts(f)["score"]
        assert (scores >= DEFAULT_THRESHOLD).all(), (n, scores.min())


def test_text_reported_values_are_refused_not_read_as_true():
    accounts, tx = _fan_out_ring(3, reported=False)
    with pytest.raises(ValueError, match="true/false"):
        compute_features(accounts, tx.assign(reported="False"))
