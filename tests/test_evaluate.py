"""Tests for muleguard.evaluate and muleguard.pipeline, built on hand-made examples.

Written from the specification (README, sections "How it works" and "Evaluation design"). Tests that train the ML
baselines are marked `slow`.
"""

from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
import pytest

from muleguard import evaluate as ev
from muleguard.evaluate import (
    BRIDGE_MIN_FORWARD,
    BRIDGE_WINDOW_H,
    HUB_MAX_COUNTERPARTIES,
    REPORT_SEEDS,
    TRAIN_SEEDS,
    baseline_busiest,
    baseline_gbm,
    baseline_logreg,
    baseline_passthrough_rule,
    evaluate,
    find_rings,
    ring_catch,
    threshold_sweep,
    top_k_mask,
    value_recall,
)
from muleguard.generator import generate_world
from muleguard.pipeline import run
from muleguard.scoring import DEFAULT_THRESHOLD

T0 = pd.Timestamp("2026-01-01")
FLAG = DEFAULT_THRESHOLD + 10.0
NOFLAG = 0.0
LABEL_COLS = {"role", "is_mule", "ring_id", "ring_kind", "is_illicit"}


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def make_txns(rows) -> pd.DataFrame:
    """rows: (hour, src, dst, amount[, channel])."""
    out = []
    for k, r in enumerate(rows):
        hour, src, dst, amount = r[:4]
        out.append({"txn_id": f"T{k:07d}", "timestamp": T0 + pd.Timedelta(hours=hour),
                    "src": src, "dst": dst, "amount": float(amount),
                    "channel": r[4] if len(r) > 4 else "UPI", "reported": False})
    return pd.DataFrame(out)


def make_scored(flagged: list[str], unflagged: list[str]) -> pd.DataFrame:
    ids = list(flagged) + list(unflagged)
    return pd.DataFrame({"score": [FLAG] * len(flagged) + [NOFLAG] * len(unflagged)},
                        index=pd.Index(ids, name="account_id"))


def ring_sets(members: pd.DataFrame) -> list[set[str]]:
    return [set(g["account_id"]) for _, g in members.groupby("cluster_id")]


# --------------------------------------------------------------------------- #
# find_rings
# --------------------------------------------------------------------------- #
def test_find_rings_signature_has_no_label_parameter():
    params = inspect.signature(find_rings).parameters
    assert not [p for p in params if "label" in p.lower() or "mule" in p.lower()]


def test_direct_link_forms_one_ring():
    scored = make_scored(["A", "B"], ["Z"])
    tx = make_txns([(0, "A", "B", 10_000), (1, "Z", "EXT_OTHER_1", 50)])
    members, summary = find_rings(scored, tx, FLAG - 1)
    assert ring_sets(members) == [{"A", "B"}]
    assert not members["is_bridge"].any()
    assert len(summary) == 1
    assert summary["n_accounts"].iloc[0] == 2 and summary["n_bridges"].iloc[0] == 0
    assert summary["money_moved"].iloc[0] == pytest.approx(10_000)


def test_direct_link_either_direction_and_chain_merges():
    scored = make_scored(["A", "B", "C"], [])
    tx = make_txns([(0, "B", "A", 100), (1, "B", "C", 100)])
    members, _ = find_rings(scored, tx, FLAG - 1)
    assert ring_sets(members) == [{"A", "B", "C"}]


def test_two_disjoint_pairs_make_two_rings():
    scored = make_scored(["A", "B", "C", "D"], [])
    tx = make_txns([(0, "A", "B", 100), (0, "C", "D", 100)])
    members, summary = find_rings(scored, tx, FLAG - 1)
    assert sorted(map(sorted, ring_sets(members))) == [["A", "B"], ["C", "D"]]
    assert len(summary) == 2


def test_lone_flagged_account_is_not_a_ring():
    scored = make_scored(["A"], ["B"])
    tx = make_txns([(0, "A", "B", 10_000), (1, "B", "EXT_OTHER_1", 9_000)])
    members, summary = find_rings(scored, tx, FLAG - 1)
    assert members.empty and summary.empty
    assert {"account_id", "cluster_id", "is_bridge"} <= set(members.columns)


def test_flagged_accounts_without_link_not_joined():
    scored = make_scored(["A", "C"], ["B"])
    tx = make_txns([(0, "A", "B", 10_000), (1, "C", "B", 10_000)])  # B only receives
    members, _ = find_rings(scored, tx, FLAG - 1)
    assert members.empty


def _bridge(a_to_b=10_000, b_to_c=9_500, gap_h=5.0, extra=()):
    scored = make_scored(["A", "C"], ["B"])
    tx = make_txns([(0, "A", "B", a_to_b), (gap_h, "B", "C", b_to_c), *extra])
    return find_rings(scored, tx, FLAG - 1)


def test_bridge_joins_flagged_accounts_and_is_marked():
    members, summary = _bridge()
    assert ring_sets(members) == [{"A", "B", "C"}]
    flags = members.set_index("account_id")["is_bridge"]
    assert bool(flags["B"]) is True
    assert not flags["A"] and not flags["C"]
    assert summary["n_accounts"].iloc[0] == 2 and summary["n_bridges"].iloc[0] == 1


def test_bridge_at_window_edge_still_joins():
    members, _ = _bridge(gap_h=BRIDGE_WINDOW_H)
    assert ring_sets(members) == [{"A", "B", "C"}]


def test_bridge_outside_window_does_not_join():
    members, _ = _bridge(gap_h=BRIDGE_WINDOW_H + 1)
    assert members.empty


def test_bridge_paying_before_receiving_does_not_join():
    members, _ = _bridge(gap_h=-5.0)   # B pays C five hours BEFORE A pays B
    assert members.empty


def test_bridge_forwarding_too_little_does_not_join():
    members, _ = _bridge(b_to_c=10_000 * (BRIDGE_MIN_FORWARD - 0.1))
    assert members.empty


def test_bridge_forwarding_enough_joins():
    members, _ = _bridge(b_to_c=10_000 * (BRIDGE_MIN_FORWARD + 0.05))
    assert ring_sets(members) == [{"A", "B", "C"}]


def test_hub_cannot_be_bridge():
    # B has far more counterparties than HUB_MAX_COUNTERPARTIES (a shop)
    extra = [(1.0, f"EXT_OTHER_{i}", "B", 20) for i in range(HUB_MAX_COUNTERPARTIES + 10)]
    members, _ = _bridge(extra=extra)
    assert members.empty


def test_account_just_under_hub_limit_can_bridge():
    # counterparties of B: A, C and (limit - 2) others = exactly the limit
    extra = [(1.0, f"EXT_OTHER_{i}", "B", 20) for i in range(HUB_MAX_COUNTERPARTIES - 2)]
    members, _ = _bridge(extra=extra)
    assert ring_sets(members) == [{"A", "B", "C"}]


def test_bridge_never_joins_a_flagged_account_to_itself():
    scored = make_scored(["A"], ["B"])
    tx = make_txns([(0, "A", "B", 10_000), (1, "B", "A", 9_500)])
    members, _ = find_rings(scored, tx, FLAG - 1)
    assert members.empty


def test_find_rings_uses_flagged_override_and_threshold():
    scored = pd.DataFrame({"score": [30.0, 30.0]}, index=["A", "B"])
    tx = make_txns([(0, "A", "B", 100)])
    assert find_rings(scored, tx, 50)[0].empty
    assert len(find_rings(scored, tx, 30)[0]) == 2
    assert len(find_rings(scored, tx, 99, flagged=pd.Series(True, index=["A", "B"]))[0]) == 2


def test_find_rings_summary_with_accounts_and_exits():
    scored = make_scored(["A", "B"], [])
    accounts = pd.DataFrame({"account_id": ["A", "B"], "bank": ["BANK_A", "BANK_B"],
                             "opened_at": [T0 - pd.Timedelta(days=90)] * 2})
    tx = make_txns([(0, "A", "B", 10_000), (2, "B", "CASH", 4_000, "ATM"),
                    (3, "B", "EXT_EXCHANGE_1", 5_000, "CRYPTO")])
    _, summary = find_rings(scored, tx, FLAG - 1, accounts=accounts)
    row = summary.iloc[0]
    assert row["banks"] == 2
    assert row["exit_amount"] == pytest.approx(9_000)
    assert row["money_moved"] == pytest.approx(10_000)
    assert row["first_seen"] == T0 and row["last_seen"] == T0 + pd.Timedelta(hours=3)


# --------------------------------------------------------------------------- #
# Metrics on a hand-made example
#   mules: a0 a1 (ring 0), a2 a3 (ring 1).  flagged: a0 a1 a2 (TP) a4 a5 (FP).
#   a3 is missed (FN); a6..a9 are true negatives.
# --------------------------------------------------------------------------- #
IDS = [f"a{i}" for i in range(10)]


@pytest.fixture(scope="module")
def toy():
    labels = pd.DataFrame({
        "account_id": IDS,
        "role": ["layer"] * 4 + ["merchant", "regular"] + ["regular"] * 4,
        "is_mule": [True] * 4 + [False] * 6,
        "ring_id": [0, 0, 1, 1] + [-1] * 6,
        "ring_kind": ["fast", "fast", "slow", "slow"] + [""] * 6,
    })
    scores = [90, 80, 70, 40, 75, 60, 10, 5, 0, 0]
    scored = pd.DataFrame({"score": scores}, index=pd.Index(IDS, name="account_id"))
    tx = make_txns([
        (0, "a0", "a1", 1_000),    # illicit, touches flagged
        (1, "a1", "EXT_OTHER_1", 500),      # illicit, touches flagged
        (2, "a3", "a6", 1_500),    # illicit, touches nobody flagged
        (3, "a4", "a5", 800),      # honest
        (4, "a6", "a2", 500),      # illicit, receiver a2 flagged
    ])
    txl = pd.DataFrame({"txn_id": tx["txn_id"], "is_illicit": [True, True, True, False, True],
                        "ring_id": [0, 0, 1, -1, 1]})
    return scored, labels, tx, txl


def test_evaluate_exact_confusion_precision_recall_f1(toy):
    scored, labels, tx, txl = toy
    m = evaluate(scored, labels, tx, txl, threshold=50, with_rings=False)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (3, 2, 1, 4)
    assert m["n_flagged"] == 5 and m["n_mules"] == 4 and m["n_accounts"] == 10
    assert m["precision"] == pytest.approx(3 / 5)
    assert m["recall"] == pytest.approx(3 / 4)
    assert m["f1"] == pytest.approx(2 * 0.6 * 0.75 / (0.6 + 0.75))
    assert m["f1"] == pytest.approx(6 / 9)


def test_evaluate_threshold_is_inclusive(toy):
    scored, labels, tx, txl = toy
    m = evaluate(scored, labels, tx, txl, threshold=75, with_rings=False)  # a4 has exactly 75
    assert m["n_flagged"] == 3                 # 90, 80, 75 (a2 has 70)
    assert (m["tp"], m["fp"]) == (2, 1)


def test_evaluate_pr_auc_and_precision_at_k(toy):
    scored, labels, tx, txl = toy
    m = evaluate(scored, labels, tx, txl, threshold=50, with_rings=False)
    # ranking by score: mule, mule, mule, FP(75)... order: 90 m,80 m,75 n,70 m,60 n,40 m
    # AP = mean of precision at each true mule rank = (1 + 1 + 3/4 + 4/6) / 4
    assert m["pr_auc"] == pytest.approx((1 + 1 + 3 / 4 + 4 / 6) / 4)
    # top n_mules (=4): 90 m, 80 m, 75 n, 70 m -> 3 true
    assert m["precision_at_n_mules"] == pytest.approx(3 / 4)
    assert m["recall_at_n_mules"] == pytest.approx(3 / 4)
    # top 50 covers all 10 accounts: 4 true of 50
    assert m["precision_at_50"] == pytest.approx(4 / 50)
    assert m["recall_at_50"] == pytest.approx(1.0)


def test_evaluate_fp_by_role_and_recall_by_kind(toy):
    scored, labels, tx, txl = toy
    m = evaluate(scored, labels, tx, txl, threshold=50, with_rings=False)
    assert m["fp_by_role"] == {"merchant": 1, "regular": 1}
    assert m["recall_by_ring_kind"]["fast"] == pytest.approx(1.0)
    assert m["recall_by_ring_kind"]["slow"] == pytest.approx(0.5)
    assert m["recall_by_role"]["layer"] == pytest.approx(0.75)


def test_evaluate_missed_and_false_positive_tables(toy):
    scored, labels, tx, txl = toy
    m = evaluate(scored, labels, tx, txl, threshold=50, with_rings=False)
    assert list(m["missed"].index) == ["a3"]
    assert set(m["false_positives"].index) == {"a4", "a5"}
    assert list(m["false_positives"].index)[0] == "a4"   # highest score first


def test_evaluate_rings_caught_with_exactly_half(toy):
    scored, labels, tx, txl = toy
    m = evaluate(scored, labels, tx, txl, threshold=50, with_rings=False)
    # ring 0: 2/2 flagged; ring 1: 1/2 flagged = exactly half -> caught
    assert (m["rings_caught"], m["rings_total"]) == (2, 2)


def test_evaluate_value_recall_in_toy(toy):
    scored, labels, tx, txl = toy
    m = evaluate(scored, labels, tx, txl, threshold=50, with_rings=False)
    assert m["value_recall"] == pytest.approx(2_000 / 3_500)


def test_evaluate_with_rings_adds_cluster_fields(toy):
    scored, labels, tx, txl = toy
    m = evaluate(scored, labels, tx, txl, threshold=50, with_rings=True)
    assert m["n_clusters"] >= 1
    assert 0.0 <= m["mean_cluster_purity"] <= 1.0
    # a0-a1 transact directly: a cluster of two true mules from one ring
    assert m["n_mixed_clusters"] == 0


def test_evaluate_flagged_override_uses_continuous_score_for_prauc(toy):
    scored, labels, tx, txl = toy
    flagged = top_k_mask(scored["score"], 4)
    m = evaluate(scored, labels, tx, txl, flagged=flagged, with_rings=False)
    assert m["n_flagged"] == 4
    assert m["pr_auc"] == pytest.approx((1 + 1 + 3 / 4 + 4 / 6) / 4)


def test_evaluate_zero_flags_gives_zero_not_error(toy):
    scored, labels, tx, txl = toy
    m = evaluate(scored, labels, tx, txl, threshold=1_000, with_rings=False)
    assert m["precision"] == 0.0 and m["recall"] == 0.0 and m["f1"] == 0.0
    assert m["n_flagged"] == 0


def test_value_recall_hand_made(toy):
    _, _, tx, txl = toy
    flag = pd.Series([True, True, True] + [False] * 7, index=IDS)
    assert value_recall(flag, tx, txl) == pytest.approx(2_000 / 3_500)
    assert value_recall(pd.Series(False, index=IDS), tx, txl) == 0.0
    assert value_recall(pd.Series(True, index=IDS), tx, txl) == pytest.approx(1.0)


def test_value_recall_counts_receiver_side_only_and_ignores_honest(toy):
    _, _, tx, txl = toy
    flag = pd.Series(False, index=IDS)
    flag["a2"] = True   # only appears as receiver of the 500 illicit
    assert value_recall(flag, tx, txl) == pytest.approx(500 / 3_500)
    flag = pd.Series(False, index=IDS)
    flag["a4"] = True   # only an honest payment
    assert value_recall(flag, tx, txl) == 0.0


def test_value_recall_no_illicit_money():
    tx = make_txns([(0, "x", "y", 100)])
    txl = pd.DataFrame({"txn_id": tx["txn_id"], "is_illicit": [False], "ring_id": [-1]})
    assert value_recall(pd.Series([True, True], index=["x", "y"]), tx, txl) == 0.0


def test_ring_catch_half_rule():
    labels = pd.DataFrame({
        "account_id": [f"m{i}" for i in range(9)] + ["n0"],
        "is_mule": [True] * 9 + [False],
        "ring_id": [0, 0, 1, 1, 1, 2, 2, 2, 2, -1],
    })
    flag = pd.Series(False, index=labels["account_id"])
    flag[["m0", "m2", "m5", "m6"]] = True    # ring0 1/2, ring1 1/3, ring2 2/4
    caught, total = ring_catch(flag, labels)
    assert total == 3
    assert caught == 2                        # ring0 (exactly half) and ring2 (exactly half)
    flag["m3"] = True                         # ring1 now 2/3
    assert ring_catch(flag, labels) == (3, 3)
    assert ring_catch(pd.Series(False, index=flag.index), labels) == (0, 3)


# --------------------------------------------------------------------------- #
# top_k_mask / threshold_sweep
# --------------------------------------------------------------------------- #
def test_top_k_mask_exact_k_and_deterministic_ties():
    s = pd.Series([5.0, 5.0, 5.0, 1.0], index=["c", "a", "b", "d"])
    m = top_k_mask(s, 2)
    assert int(m.sum()) == 2
    assert set(m[m].index) == {"a", "b"}                  # ties broken by account id
    shuffled = s.sample(frac=1, random_state=3)
    assert set(top_k_mask(shuffled, 2)[lambda x: x].index) == {"a", "b"}
    assert m.index.equals(s.index)


@pytest.mark.parametrize("k, expected", [(0, 0), (1, 1), (3, 3), (4, 4), (10, 4), (-1, 0)])
def test_top_k_mask_sizes(k, expected):
    s = pd.Series([4.0, 4.0, 4.0, 4.0], index=list("abcd"))
    assert int(top_k_mask(s, k).sum()) == expected


def test_top_k_mask_picks_highest():
    s = pd.Series([1, 9, 3, 7], index=list("abcd"), dtype=float)
    assert set(top_k_mask(s, 2)[lambda x: x].index) == {"b", "d"}


def test_threshold_sweep_monotone_and_consistent(toy):
    scored, labels, *_ = toy
    sw = threshold_sweep(scored, labels)
    assert sw["threshold"].is_monotonic_increasing
    assert (sw["n_flagged"].diff().dropna() <= 0).all()
    assert (sw["recall"].diff().dropna() <= 1e-12).all()   # raising the bar never adds recall
    assert sw["precision"].between(0, 1).all()
    row = sw[sw["threshold"] == 50].iloc[0]
    assert row["n_flagged"] == 5
    assert row["precision"] == pytest.approx(0.6) and row["recall"] == pytest.approx(0.75)


# --------------------------------------------------------------------------- #
# Baselines and the leak guard
# --------------------------------------------------------------------------- #
def test_seed_sets_disjoint_and_exclude_42():
    assert not set(TRAIN_SEEDS) & set(REPORT_SEEDS)
    assert 42 not in TRAIN_SEEDS and 42 not in REPORT_SEEDS
    assert len(set(TRAIN_SEEDS)) == len(TRAIN_SEEDS) and len(set(REPORT_SEEDS)) == len(REPORT_SEEDS)


@pytest.fixture(scope="module")
def result():
    """One pipeline run on standard seed 42 without ML (shared by several tests)."""
    return run("standard", 42, with_ml=False)


def test_simple_baselines_indexed_like_features(result):
    f = result["features"]
    for fn in (baseline_busiest, baseline_passthrough_rule):
        s = fn(f)
        assert isinstance(s, pd.Series)
        assert s.index.equals(f.index)
        assert s.notna().all()


def test_passthrough_rule_ignores_low_activity_accounts():
    f = pd.DataFrame({"fwd_share_24h": [1.0, 1.0], "pass_through": [1.0, 1.0],
                      "total_in": [100.0, 1e6]}, index=["lo", "hi"])
    s = baseline_passthrough_rule(f)
    assert s["lo"] == 0.0 and s["hi"] > 0


@pytest.mark.parametrize("fn", [baseline_gbm, baseline_logreg])
def test_ml_baselines_refuse_training_worlds(result, fn):
    for seed in TRAIN_SEEDS:
        with pytest.raises(ValueError):
            fn(result["features"], world_key=("standard", seed))


@pytest.mark.slow
@pytest.mark.parametrize("fn", [baseline_gbm, baseline_logreg])
def test_ml_baselines_return_series_like_features(result, fn):
    f = result["features"]
    s = fn(f, world_key=("standard", 42))
    assert isinstance(s, pd.Series) and s.index.equals(f.index)
    assert s.between(0, 100).all()
    # hard scenario with the same seed number as a training seed is allowed
    fn(f, world_key=("hard", 1))


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #
def test_pipeline_returns_documented_keys(result):
    assert {"world", "features", "scored", "ring_members", "ring_summary", "metrics",
            "baseline_metrics", "sweep", "threshold", "timings", "notes"} <= set(result)
    assert result["threshold"] == DEFAULT_THRESHOLD
    assert result["features"].index.equals(result["scored"].index)
    assert {"busiest", "passthrough_rule"} <= set(result["baseline_metrics"])
    assert not {"logreg", "gbm"} & set(result["baseline_metrics"])   # with_ml=False
    assert {"generate", "features", "score", "rings", "evaluate"} <= set(result["timings"])
    m = result["metrics"]
    assert m["tp"] + m["fp"] + m["fn"] + m["tn"] == m["n_accounts"] == len(result["scored"])


def test_pipeline_baselines_use_same_alert_count_as_scorecard(result):
    n = result["metrics"]["n_flagged"]
    for name in ("busiest", "passthrough_rule"):
        assert result["baseline_metrics"][name]["n_flagged"] == n, name


def test_pipeline_regression_guard_standard_42(result):
    m = result["metrics"]
    assert m["precision"] >= 0.9
    assert m["recall"] >= 0.8


def test_pipeline_threshold_changes_alert_count():
    low = run("standard", 42, threshold=30, with_ml=False)["metrics"]["n_flagged"]
    high = run("standard", 42, threshold=80, with_ml=False)["metrics"]["n_flagged"]
    assert low >= high


def test_pipeline_skips_ml_on_training_world_with_note():
    r = run("standard", 1, with_ml=True)
    assert r["notes"] and "training" in r["notes"][0]
    assert "gbm" not in r["baseline_metrics"] and "logreg" not in r["baseline_metrics"]


@pytest.mark.slow
def test_pipeline_with_ml_adds_ml_baselines(result):
    r = run("standard", 42, with_ml=True)
    assert {"busiest", "passthrough_rule", "logreg", "gbm"} <= set(r["baseline_metrics"])


# --------------------------------------------------------------------------- #
# Label hygiene and determinism
# --------------------------------------------------------------------------- #
def test_detector_visible_tables_have_no_label_columns(result):
    w = result["world"]
    assert not LABEL_COLS & set(w.accounts.columns)
    assert not LABEL_COLS & set(w.transactions.columns)
    assert not LABEL_COLS & set(result["features"].columns)
    assert not LABEL_COLS & set(result["scored"].columns)
    assert not LABEL_COLS & set(result["ring_members"].columns)
    assert not LABEL_COLS & set(result["ring_summary"].columns)


def test_detector_ids_reveal_no_role(result):
    w = result["world"]
    for bad in ("MULE", "LAYER", "COLLECTOR", "CASHOUT"):
        assert not w.accounts["account_id"].str.upper().str.contains(bad).any()


def test_same_scenario_and_seed_gives_identical_scores(result):
    again = run("standard", 42, with_ml=False)
    pd.testing.assert_frame_equal(again["scored"], result["scored"])
    pd.testing.assert_frame_equal(again["ring_members"], result["ring_members"])


def test_different_seed_gives_different_world():
    a = generate_world("standard", 42).transactions["amount"].to_numpy()
    b = generate_world("standard", 43).transactions["amount"].to_numpy()
    assert len(a) != len(b) or not np.array_equal(a, b)


def test_module_constants_sane():
    assert 0 < BRIDGE_MIN_FORWARD <= 1
    assert BRIDGE_WINDOW_H == 72.0
    assert HUB_MAX_COUNTERPARTIES > 2
    assert ev.RING_CAUGHT_SHARE == 0.5


def test_bridge_serving_two_rings_is_listed_in_both():
    scored = make_scored(["A", "C", "D", "E"], ["B"])
    tx = make_txns([(0, "A", "B", 10_000), (5, "B", "C", 9_500),
                    (200, "D", "B", 10_000), (205, "B", "E", 9_500)])
    members, summary = find_rings(scored, tx, FLAG - 1)
    assert sorted(map(sorted, ring_sets(members))) == [["A", "B", "C"], ["B", "D", "E"]]
    assert list(summary["n_bridges"]) == [1, 1]


def test_pipeline_exact_counts_standard_42(result):
    """Pins the committed behaviour: any change to generator, features or scoring
    that moves these counts must be deliberate and re-benchmarked."""
    m = result["metrics"]
    assert (m["n_flagged"], m["tp"], m["fp"], m["fn"]) == (108, 102, 6, 4)


def test_find_rings_works_when_account_ids_are_numbers():
    """Features cast ids to text; ring clustering must match them the same way."""
    import pandas as pd

    from muleguard.features import compute_features
    from muleguard.scoring import score_accounts
    t0 = pd.Timestamp("2025-06-01 09:00")
    accounts = pd.DataFrame({"account_id": [1, 2, 3], "bank": ["A", "B", "C"],
                             "opened_at": pd.Timestamp("2025-05-20")})
    rows = [(t0 + pd.Timedelta(minutes=i), 900 + i, 1, 20000.0, "UPI", True) for i in range(5)]
    rows += [(t0 + pd.Timedelta(hours=1), 1, 2, 99000.0, "IMPS", False),
             (t0 + pd.Timedelta(hours=2), 2, 3, 98000.0, "IMPS", False),
             (t0 + pd.Timedelta(hours=3), 3, "CASH", 97000.0, "ATM", False)]
    tx = pd.DataFrame(rows, columns=["timestamp", "src", "dst", "amount", "channel", "reported"])
    tx.insert(0, "txn_id", range(len(tx)))
    scored = score_accounts(compute_features(accounts, tx))
    members, summary = find_rings(scored, tx, 50, accounts=accounts.astype({"account_id": str}))
    assert set(members["account_id"]) == {"1", "2", "3"} and len(summary) == 1
