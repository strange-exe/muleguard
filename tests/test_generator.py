"""Tests for the synthetic world generator and CSV storage.

They check the properties the rest of the project relies on: determinism, schema, no
information leaking through ids, causally valid mule flows, and honest 'reported' flags.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from muleguard.config import SCENARIOS, get_config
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
    # a mistaken report is an honest customer's payment to a merchant (a dispute)
    mistaken = rep[~rep["is_illicit"]]
    assert len(mistaken) > 0
    assert (mistaken["dst_role"] == "merchant").all()
    assert mistaken["src_role"].isin({"regular", "remitter", "landlord", "student"}).all()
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
