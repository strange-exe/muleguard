"""Day-by-day replay: no look-ahead, and ring lead times that add up."""

import pandas as pd
import pytest

from dashboard import graph
from dashboard.casefile import case_file
from muleguard.evaluate import find_rings
from muleguard.features import compute_features
from muleguard.generator import generate_world
from muleguard.replay import checkpoints, replay, ring_lead
from muleguard.scoring import DEFAULT_THRESHOLD, score_accounts


@pytest.fixture(scope="module")
def bundle():
    world = generate_world("standard", 42)
    scored = score_accounts(compute_features(world.accounts, world.transactions))
    members, _ = find_rings(scored, world.transactions, DEFAULT_THRESHOLD, accounts=world.accounts)
    timeline, first_alert = replay(world.accounts, world.transactions, DEFAULT_THRESHOLD, step_days=3)
    return world, scored, members, timeline, first_alert


def test_checkpoints_cover_the_period_and_end_on_the_last_transaction(bundle):
    world = bundle[0]
    cuts = checkpoints(world.transactions, step_days=3)
    assert cuts == sorted(cuts) and cuts[-1] == world.transactions["timestamp"].max()
    assert cuts[0] > world.transactions["timestamp"].min()
    assert checkpoints(world.transactions.head(0)) == []


def test_last_checkpoint_equals_the_full_period_run(bundle):
    _, scored, _, timeline, first_alert = bundle
    final = set(scored.index[scored["score"] >= DEFAULT_THRESHOLD])
    assert timeline["flagged"].iloc[-1] == len(final)
    assert final <= set(first_alert.index)
    assert timeline["new_flagged"].sum() == len(first_alert)
    assert timeline["transactions"].is_monotonic_increasing


def test_a_checkpoint_does_not_see_the_future(bundle):
    """Changing transactions after a cut-off must not change who was flagged at it."""
    world, _, _, timeline, first_alert = bundle
    cut = timeline["as_of"].iloc[2]
    tx = world.transactions
    past = tx[tx["timestamp"] <= cut]
    _, alerts_past_only = replay(world.accounts, past, DEFAULT_THRESHOLD, step_days=3)
    assert set(alerts_past_only.index) == set(first_alert[first_alert <= cut].index)


def test_ring_lead_uses_the_second_alert_and_sums_exits(bundle):
    world, _, members, _, first_alert = bundle
    lead = ring_lead(members, world.transactions, first_alert)
    assert len(lead) == members["cluster_id"].nunique()
    tx = world.transactions
    for row in lead.itertuples():
        grp = members[members["cluster_id"] == row.cluster_id]
        alerts = first_alert.reindex(grp.loc[~grp["is_bridge"], "account_id"]).sort_values()
        assert row.first_alert == alerts.iloc[1]
        exits = tx[tx["src"].isin(set(grp["account_id"])) & tx["channel"].isin(["ATM", "CRYPTO"])]
        assert row.exit_total == pytest.approx(exits["amount"].sum(), abs=0.01)
        assert 0 <= row.exit_after_alert <= row.exit_total + 0.01
        if row.exit_total > 0:
            assert row.share_still_ahead == pytest.approx(row.exit_after_alert / row.exit_total)
        else:
            assert pd.isna(row.share_still_ahead)


def test_empty_inputs_give_empty_outputs(bundle):
    world, _, members, _, first_alert = bundle
    timeline, alerts = replay(world.accounts, world.transactions.head(0))
    assert timeline.empty and alerts.empty
    assert ring_lead(members, world.transactions, first_alert.head(0)).empty


def test_timeline_figure_has_one_bar_per_checkpoint(bundle):
    timeline = bundle[3]
    fig = graph.timeline_figure(timeline)
    assert len(fig.data) == 1 and len(fig.data[0].x) == len(timeline)


def test_case_file_lists_every_member_and_no_labels(bundle):
    world, scored, members, _, _ = bundle
    for cid in sorted(members["cluster_id"].unique()):
        text = case_file(int(cid), members, scored, world.accounts, world.transactions,
                         DEFAULT_THRESHOLD, "simulated world (synthetic)")
        grp = members[members["cluster_id"] == cid]
        assert all(a in text for a in grp["account_id"])
        assert "not proof" in text and "simulated world (synthetic)" in text
        assert ("Go-between accounts to review" in text) == bool(grp["is_bridge"].any())
        for hidden in ("is_mule", "ring_kind", "collector", "casher"):
            assert hidden not in text
