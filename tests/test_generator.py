"""Tests for the synthetic world generator and CSV storage.

They check the properties the rest of the project relies on: determinism, schema, no
information leaking through ids, causally valid mule flows, and honest 'reported' flags.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from muleguard.config import SCENARIOS, SimConfig, get_config
from muleguard.generator import World, generate_world
from muleguard.storage import load_world, save_world

EXTERNAL_PREFIXES = ("EXT_EMPLOYER_", "EXT_BILLER_", "EXT_EXCHANGE_", "EXT_OTHER_")
CHANNELS = {"UPI", "IMPS", "NEFT", "ATM", "CRYPTO"}


@pytest.fixture(scope="module", params=sorted(SCENARIOS))
def world(request) -> World:
    return generate_world(request.param, seed=42)


@pytest.fixture(scope="module")
def standard() -> World:
    return generate_world("standard", seed=42)


def _with_labels(w: World) -> pd.DataFrame:
    tx = w.transactions.merge(w.txn_labels, on="txn_id", validate="one_to_one")
    role = w.labels.set_index("account_id")["role"]
    tx["src_role"] = tx["src"].map(role)
    tx["dst_role"] = tx["dst"].map(role)
    return tx


def test_same_seed_same_world_and_different_seed_differs(standard):
    again = generate_world("standard", seed=42)
    for name in ("accounts", "transactions", "labels", "txn_labels"):
        pd.testing.assert_frame_equal(getattr(standard, name), getattr(again, name))
    other = generate_world("standard", seed=7)
    assert not standard.transactions["amount"].equals(other.transactions["amount"])
    assert not standard.accounts["account_id"].equals(other.accounts["account_id"])


def test_schema_and_dtypes(world):
    acc, tx, lab, tl = world.accounts, world.transactions, world.labels, world.txn_labels
    assert list(acc.columns) == ["account_id", "bank", "opened_at"]
    assert list(tx.columns) == ["txn_id", "timestamp", "src", "dst", "amount", "channel", "reported"]
    assert list(lab.columns) == ["account_id", "role", "is_mule", "ring_id", "ring_kind"]
    assert list(tl.columns) == ["txn_id", "is_illicit", "ring_id"]
    assert acc["opened_at"].dtype == "datetime64[ns]"
    assert tx["timestamp"].dtype == "datetime64[ns]"
    assert tx["reported"].dtype == bool and lab["is_mule"].dtype == bool and tl["is_illicit"].dtype == bool
    assert tx["amount"].dtype == np.float64 and lab["ring_id"].dtype == np.int64
    assert tx["timestamp"].is_monotonic_increasing
    assert tx["txn_id"].is_unique and acc["account_id"].is_unique
    assert (tx["amount"] > 0).all()
    assert np.allclose(tx["amount"], tx["amount"].round(2))
    assert set(tx["channel"]) <= CHANNELS
    assert set(acc["bank"]) == set(get_config(world.scenario).banks)
    assert ((tx["timestamp"] >= world.start) & (tx["timestamp"] < world.end)).all()
    assert (acc["opened_at"] < world.start).all()
    # UPI is only used up to the UPI limit.
    assert tx.loc[tx["channel"] == "UPI", "amount"].max() <= get_config(world.scenario).upi_limit
    # labels align with accounts; non-mules have ring -1 and no kind
    assert lab["account_id"].tolist() == acc["account_id"].tolist()
    non = lab[~lab["is_mule"]]
    assert (non["ring_id"] == -1).all() and (non["ring_kind"] == "").all()
    assert (tl["is_illicit"] == (tl["ring_id"] >= 0)).all()


def test_every_counterparty_is_account_or_valid_external(world):
    ids = set(world.accounts["account_id"])
    tx = world.transactions
    for col in ("src", "dst"):
        external = tx.loc[~tx[col].isin(ids), col]
        ok = (external == "CASH") | external.str.startswith(EXTERNAL_PREFIXES)
        assert ok.all(), external[~ok].unique()[:5]
    assert (tx.loc[tx["channel"] == "ATM", "dst"] == "CASH").all()
    assert tx.loc[tx["channel"] == "CRYPTO", "dst"].str.startswith("EXT_EXCHANGE_").all()
    assert (tx["src"] != tx["dst"]).all()


def test_ids_reveal_nothing(world):
    lab = world.labels.sort_values("account_id").reset_index(drop=True)
    rank = np.arange(len(lab))
    acc = world.accounts.set_index("account_id").loc[lab["account_id"]]
    corr_mule = np.corrcoef(rank, lab["is_mule"].astype(float))[0, 1]
    bank_code = acc["bank"].astype("category").cat.codes.to_numpy()
    corr_bank = np.corrcoef(rank, bank_code)[0, 1]
    corr_age = np.corrcoef(rank, acc["opened_at"].astype("int64"))[0, 1]
    assert abs(corr_mule) < 0.1 and abs(corr_bank) < 0.1 and abs(corr_age) < 0.1


def test_illicit_flows_are_causal(world):
    """No mule sends illicit money before it has received it; balances never go negative."""
    tx = _with_labels(world)
    ill = tx[tx["is_illicit"]]
    mules = world.labels.loc[world.labels["is_mule"], "account_id"]
    for m in mules:
        inn = ill[ill["dst"] == m][["timestamp", "amount"]].assign(sign=1.0)
        out = ill[ill["src"] == m][["timestamp", "amount"]].assign(sign=-1.0)
        if out.empty:
            continue
        assert not inn.empty and out["timestamp"].min() > inn["timestamp"].min()
        flow = pd.concat([inn, out]).sort_values(["timestamp", "sign"], ascending=[True, False])
        running = (flow["amount"] * flow["sign"]).cumsum()
        assert running.min() >= -0.05, (m, running.min())
    # illicit transactions only ever touch members of their own ring (or victims / exits)
    ring_of = world.labels.set_index("account_id")["ring_id"]
    mule_src = ill[ill["src"].isin(mules)]
    assert (mule_src["src"].map(ring_of) == mule_src["ring_id"]).all()


def test_reported_only_on_victim_payments_or_mistaken_disputes(world):
    tx = _with_labels(world)
    rep = tx[tx["reported"]]
    mule_roles = {"collector", "layer", "cashout"}
    genuine = rep[rep["is_illicit"]]
    assert len(genuine) > 0
    # a genuine report is a payment from a non-mule (victim) into a mule
    assert (~genuine["src_role"].isin(mule_roles) & genuine["src_role"].notna()).all()
    assert genuine["dst_role"].isin(mule_roles).all()
    # a mistaken report is an honest in-network customer's payment disputed against a shop,
    # a trader or a savings-circle organiser
    mistaken = rep[~rep["is_illicit"]]
    assert len(mistaken) > 0
    assert mistaken["dst_role"].isin({"merchant", "trader", "pooler"}).all()
    assert mistaken["src_role"].isin({"regular", "remitter", "landlord", "student", "pooler", "trader"}).all()
    # only a fraction of victim payments are reported
    victim_pay = tx[tx["is_illicit"] & ~tx["src_role"].isin(mule_roles) & tx["src_role"].notna()]
    share = victim_pay["reported"].mean()
    print(f"{world.scenario}: reported share of victim payments = {share:.2f}, mistaken reports = {len(mistaken)}")
    assert 0.05 < share < 0.7


def test_each_scenario_has_expected_ring_kinds(world):
    cfg = get_config(world.scenario)
    mules = world.labels[world.labels["is_mule"]]
    per_kind = mules.groupby("ring_kind")["ring_id"].nunique().to_dict()
    expected = {k: v for k, v in cfg.ring_kinds.items() if v > 0}
    assert per_kind == expected
    # each ring has a collector and an exit; offramp rings exit via crypto, others via cash
    tx = _with_labels(world)
    for ring_id, members in mules.groupby("ring_id"):
        assert {"collector", "cashout"} <= set(members["role"])
        exits = tx[tx["is_illicit"] & (tx["ring_id"] == ring_id) & (tx["src_role"] == "cashout")]
        kind = members["ring_kind"].iloc[0]
        assert set(exits["channel"]) == ({"CRYPTO"} if kind == "offramp" else {"ATM"})


def test_cash_and_crypto_are_not_perfect_giveaways(world):
    tx = _with_labels(world)
    assert (~tx.loc[tx["channel"] == "ATM", "is_illicit"]).sum() > 100
    assert (~tx.loc[tx["channel"] == "CRYPTO", "is_illicit"]).sum() > 5
    # some honest accounts are new, and some mules are old
    age = (world.start - world.accounts.set_index("account_id")["opened_at"]).dt.days
    lab = world.labels.set_index("account_id")
    assert (age[~lab["is_mule"]] < 90).sum() > 20
    assert (age[lab["is_mule"]] > 365).sum() > 0


def test_shifted_uses_longer_chains_and_structuring():
    w = generate_world("shifted", seed=42)
    cfg = get_config("shifted")
    tx = _with_labels(w)
    ill = tx[tx["is_illicit"] & tx["src_role"].isin({"collector", "layer"})]
    just_below = ill["amount"].between(0.95 * cfg.structuring_threshold, cfg.structuring_threshold)
    assert just_below.sum() > 10
    assert (ill["amount"] < cfg.structuring_threshold).all()


def test_save_load_round_trip(tmp_path, standard):
    save_world(standard, tmp_path)
    assert (tmp_path / "ground_truth" / "labels.csv").exists()
    assert not (tmp_path / "labels.csv").exists()
    back = load_world(tmp_path)
    for name in ("accounts", "transactions", "labels", "txn_labels"):
        pd.testing.assert_frame_equal(getattr(standard, name), getattr(back, name))
    assert (back.scenario, back.seed, back.start, back.end) == (
        standard.scenario, standard.seed, standard.start, standard.end)


def test_mule_prevalence_is_sane(world):
    prevalence = world.labels["is_mule"].mean()
    print(f"{world.scenario}: {len(world.transactions)} txns, mule prevalence {prevalence:.3f}")
    assert 0.02 <= prevalence <= 0.10
    assert 40_000 <= len(world.transactions) <= 90_000


# --------------------------------------------------------------------------- #
# Harder legitimate look-alikes and harder mules (added after the first benchmark)
# --------------------------------------------------------------------------- #
NEW_ROLES = ("pooler", "trader")
SALARY_PREFIX = "EXT_EMPLOYER_"


def test_new_lookalike_roles_present_with_plausible_counts(world):
    cfg = get_config(world.scenario)
    lab = world.labels
    counts = lab["role"].value_counts()
    n_legit = int((~lab["is_mule"]).sum())
    for role, share in (("pooler", cfg.pooler_share), ("trader", cfg.trader_share)):
        expected = round(share * n_legit)
        print(f"{world.scenario}: {role} = {counts.get(role, 0)} (expected {expected})")
        assert counts.get(role, 0) == expected
        assert 5 <= counts.get(role, 0) <= 80          # tens of accounts, not hundreds
    # look-alikes are never mules
    assert not lab.loc[lab["role"].isin(NEW_ROLES), "is_mule"].any()
    assert (lab.loc[lab["role"].isin(NEW_ROLES), "ring_id"] == -1).all()


def test_pooler_payout_follows_its_collections(standard):
    tx = _with_labels(standard)
    poolers = standard.labels.loc[standard.labels["role"] == "pooler", "account_id"]
    assert len(poolers) > 0
    for p in poolers:
        inst = tx[(tx["dst"] == p) & (tx["src_role"] == "regular")]   # members' instalments
        members = set(inst["src"])
        assert 8 <= len(members) <= 20
        payouts = tx[(tx["src"] == p) & tx["dst"].isin(members)
                     & (tx["amount"] > inst["amount"].max())]
        assert 1 <= len(payouts) <= 2, p
        for _, pay in payouts.iterrows():
            before = inst[inst["timestamp"] < pay["timestamp"]]
            assert len(before) >= 8                            # collected first...
            assert pay["amount"] <= before["amount"].sum() + 0.01   # ...never pays more than collected
            gap = pay["timestamp"] - before["timestamp"].max()
            assert pd.Timedelta(0) < gap <= pd.Timedelta(hours=24)  # paid out within a day
            if pay["amount"] > get_config("standard").upi_limit:
                assert pay["channel"] in {"IMPS", "NEFT"}


def test_traders_have_no_salary_and_forward_most_takings(standard):
    tx = _with_labels(standard)
    traders = standard.labels.loc[standard.labels["role"] == "trader", "account_id"]
    assert len(traders) > 0
    for a in traders:
        inn = tx[tx["dst"] == a]
        assert not inn["src"].str.startswith(SALARY_PREFIX).any()
        assert not (inn["src_role"] == "payroll").any()
        assert len(inn) >= 5
        out = tx[(tx["src"] == a) & (tx["amount"] >= 1_000)]
        # most money received is paid on (suppliers, cash) rather than kept
        assert out["amount"].sum() >= 0.6 * inn["amount"].sum()
    # some traders are new accounts
    age = (standard.start - standard.accounts.set_index("account_id")["opened_at"]).dt.days
    assert (age.loc[traders] < 180).sum() >= 1


def _one_off_passthroughs(w: World) -> list[str]:
    """Regular accounts with one non-salary credit >= Rs 50,000 of which >= 80% leaves
    (to another account or as cash) within 25 hours."""
    tx = _with_labels(w)
    big = tx[(tx["dst_role"] == "regular") & (tx["amount"] >= 50_000)
             & ~tx["src"].str.startswith(SALARY_PREFIX) & (tx["src_role"] != "payroll")
             & (tx["src_role"] != "pooler")]
    found = []
    for _, row in big.iterrows():
        out = tx[(tx["src"] == row["dst"]) & (tx["timestamp"] > row["timestamp"])
                 & (tx["timestamp"] <= row["timestamp"] + pd.Timedelta(hours=25))]
        if out["amount"].sum() >= 0.8 * row["amount"]:
            found.append(row["dst"])
    return found


def test_one_off_passthrough_exists(world):
    found = _one_off_passthroughs(world)
    lab = world.labels.set_index("account_id")
    print(f"{world.scenario}: one-off pass-throughs = {len(found)}")
    assert len(found) >= 5
    assert (lab.loc[found, "role"] == "regular").all() and not lab.loc[found, "is_mule"].any()


def test_disputes_put_reports_on_traders_or_poolers(standard):
    tx = _with_labels(standard)
    disputed = tx[tx["reported"] & ~tx["is_illicit"] & tx["dst_role"].isin(NEW_ROLES)]
    assert len(disputed) >= 1
    assert len(disputed) < 0.05 * tx["dst_role"].isin(NEW_ROLES).sum()   # still rare
    quiet = generate_world("standard", seed=42,
                           config=dataclasses.replace(get_config("standard"), dispute_report_rate=0.0))
    tq = _with_labels(quiet)
    assert not (tq["reported"] & tq["dst_role"].isin(NEW_ROLES)).any()


@pytest.mark.parametrize("scenario", ["hard", "shifted"])
def test_held_out_scenarios_are_deterministic(scenario):
    a, b = generate_world(scenario, seed=3), generate_world(scenario, seed=3)
    for name in ("accounts", "transactions", "labels", "txn_labels"):
        pd.testing.assert_frame_equal(getattr(a, name), getattr(b, name))


def _non_cover_mules(w: World) -> pd.Series:
    lab = w.labels
    return lab.loc[lab["is_mule"] & ~lab["ring_kind"].isin({"rented", "camouflaged"}), "account_id"]


def test_salaried_mule_share_controls_salary_on_ordinary_mules():
    base = get_config("standard")
    def salaried(share: float) -> float:
        w = generate_world("standard", seed=5, config=dataclasses.replace(base, mule_salaried_share=share))
        tx = w.transactions
        mules = _non_cover_mules(w)
        paid = tx.loc[tx["src"].str.startswith(SALARY_PREFIX) & tx["dst"].isin(mules), "dst"].nunique()
        return paid / len(mules)
    assert salaried(0.0) == 0.0
    assert salaried(1.0) > 0.95                # every ordinary mule then has a salary credit


def test_slow_hop_share_makes_mules_hold_money_longer():
    """Fast-ring collectors/layers normally forward within ~4 h of their latest receipt.
    With every sweep a slow hop, a good part of the money waits much longer."""
    base = get_config("standard")
    def late_share(share: float) -> float:
        w = generate_world("standard", seed=5, config=dataclasses.replace(base, mule_slow_hop_share=share))
        tx = _with_labels(w)
        ill = tx[tx["is_illicit"]]
        lab = w.labels
        fast = lab.loc[(lab["ring_kind"] == "fast") & lab["role"].isin({"collector", "layer"}), "account_id"]
        late = total = 0.0
        for m in fast:
            inn = ill.loc[ill["dst"] == m, "timestamp"].sort_values().to_numpy()
            out = ill[ill["src"] == m]
            last_in = inn[np.searchsorted(inn, out["timestamp"].to_numpy(), side="right") - 1]
            gap = (out["timestamp"].to_numpy() - last_in) / np.timedelta64(1, "h")
            late += out["amount"].to_numpy()[gap > 5.0].sum()
            total += out["amount"].sum()
        return late / total
    assert late_share(0.0) < 0.02
    assert late_share(1.0) > 0.2


# Every field added for the harder worlds, with a non-default value to try on its own
# (evaluate.hard_factors() overrides fields one at a time with dataclasses.replace).
NEW_FIELD_OVERRIDES = {
    "pooler_share": 0.03, "pooler_members": (12, 20), "pooler_contribution": (5_000.0, 10_000.0),
    "pooler_collect_days": (2, 3), "pooler_payout_delay_hours": (0.5, 4.0), "pooler_cycles": (2, 2),
    "pooler_commission": (0.02, 0.05),
    "trader_share": 0.04, "trader_customers": (20, 40), "trader_sale_amount": (5_000.0, 30_000.0),
    "trader_external_customer_share": 0.8, "trader_forward_fraction": (0.8, 0.95),
    "trader_forward_delay_hours": (1.0, 12.0), "trader_in_network_supplier_share": 0.9,
    "trader_atm_share": 1.0, "trader_cash_fraction": (0.9, 1.0), "trader_new_account_share": 0.9,
    "trader_spend_per_day": 0.1,
    "passthrough_share": 0.05, "passthrough_amount": (100_000.0, 500_000.0),
    "passthrough_in_network_source_share": 1.0, "passthrough_forward_fraction": (0.95, 1.0),
    "passthrough_delay_hours": (0.1, 2.0), "passthrough_cash_share": 1.0,
    "dispute_report_rate": 0.05,
    "mule_salaried_share": 0.6, "mule_slow_hop_share": 0.5,
    "mule_slow_hop_prompt_fraction": (0.0, 0.0), "mule_slow_hop_factor": (8.0, 12.0),
}


def test_override_table_covers_every_new_field():
    old_fields = {
        "n_accounts", "banks", "bank_weights", "n_days", "start_date", "merchant_share", "payroll_share",
        "remitter_share", "landlord_share", "student_share", "n_ext_employers", "n_ext_billers",
        "n_ext_exchanges", "n_ext_other", "payroll_paid_share", "payroll_biweekly_share", "salary_median",
        "salary_sigma", "spend_per_day", "student_spend_per_day", "merchant_spend_share",
        "peer_spend_share", "peer_to_student_share", "renter_share", "landlord_emi_fraction",
        "remit_fraction", "remit_delay_hours", "other_income_share", "legit_atm_share",
        "legit_crypto_share", "nightly_settler_share", "settle_fraction", "payroll_payout_delay_hours",
        "legit_new_account_share", "student_new_account_share", "upi_limit", "upi_share_small",
        "ring_kinds", "hop_delay_hours", "collectors_per_ring", "layer_levels", "max_split",
        "exits_per_ring", "mule_cut", "victims_per_ring", "small_victims_per_ring",
        "victim_amount_median", "victim_amount_sigma", "small_victim_amount", "repeat_victim_share",
        "ring_start_day", "rented_start_day", "victim_span_days", "atm_withdrawal_cap", "atm_daily_cap",
        "crypto_chunk_cap", "mule_new_account_share", "camouflage_spend_per_day",
        "structuring_threshold", "reuse_layer_as_collector_prob", "report_rate", "mistaken_report_rate",
    }
    all_fields = {f.name for f in dataclasses.fields(SimConfig)}
    assert all_fields - old_fields == set(NEW_FIELD_OVERRIDES)


@pytest.mark.parametrize("name", sorted(NEW_FIELD_OVERRIDES))
def test_each_new_field_alone_gives_a_valid_world(name):
    cfg = dataclasses.replace(get_config("standard"), **{name: NEW_FIELD_OVERRIDES[name]})
    w = generate_world("standard", seed=11, config=cfg)
    test_schema_and_dtypes(w)
    test_every_counterparty_is_account_or_valid_external(w)
    test_illicit_flows_are_causal(w)
    lab = w.labels
    assert not lab.loc[lab["role"].isin(NEW_ROLES), "is_mule"].any()
    assert 40_000 <= len(w.transactions) <= 110_000


def test_hard_and_shifted_change_the_lookalike_mix():
    std, hard, shf = get_config("standard"), get_config("hard"), get_config("shifted")
    assert hard.pooler_share > std.pooler_share and hard.trader_share > std.trader_share
    assert hard.passthrough_share > std.passthrough_share
    assert hard.mule_salaried_share > std.mule_salaried_share
    assert shf.trader_share > std.trader_share and shf.passthrough_share > std.passthrough_share
    assert shf.pooler_share < std.pooler_share
    # get_config still returns an independent copy
    c = get_config("standard")
    c.ring_kinds["fast"] = 99
    assert get_config("standard").ring_kinds["fast"] != 99
