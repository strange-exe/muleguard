"""Network picture and ring summary: built from transactions and scores only."""

import tomllib
from pathlib import Path

import pandas as pd
import pytest

from dashboard import graph
from dashboard.story import ring_story
from muleguard.evaluate import find_rings
from muleguard.features import compute_features
from muleguard.generator import generate_world
from muleguard.scoring import DEFAULT_THRESHOLD, score_accounts


@pytest.fixture(scope="module")
def bundle():
    world = generate_world("standard", 42)
    scored = score_accounts(compute_features(world.accounts, world.transactions))
    members, summary = find_rings(scored, world.transactions, DEFAULT_THRESHOLD,
                                  accounts=world.accounts)
    return world, scored, members, summary


def _ring(members, cluster_id):
    grp = members[members["cluster_id"] == cluster_id]
    return (list(grp.loc[~grp["is_bridge"], "account_id"]),
            list(grp.loc[grp["is_bridge"], "account_id"]))


def test_chart_surface_matches_the_streamlit_theme():
    """Charts paint their own background, so it must equal the page background."""
    config = tomllib.loads(Path(".streamlit/config.toml").read_text())
    assert config["theme"]["base"] == "dark"
    assert config["theme"]["backgroundColor"] == graph.SURFACE


def test_overview_draws_every_flagged_account(bundle):
    world, scored, members, _ = bundle
    res = graph.build_network(scored, world.transactions, world.accounts, members, DEFAULT_THRESHOLD)
    flagged = set(scored.index[scored["score"] >= DEFAULT_THRESHOLD])
    drawn = set(res.nodes.loc[res.nodes["kind"].str.startswith("flagged"), "node"])
    assert drawn == flagged


def test_focus_view_runs_left_to_right(bundle):
    """Exits sit in the last column and every ring account is right of column 0."""
    world, scored, members, summary = bundle
    cid = int(summary["cluster_id"].iloc[0])
    flagged, bridges = _ring(members, cid)
    core = set(flagged) | set(bridges)
    res = graph.build_network(scored, world.transactions, world.accounts, members,
                              DEFAULT_THRESHOLD, cid)
    edges = res.edges.rename(columns={"payments": "n"})
    pos, heads, tallest = graph._flow_layout(set(res.nodes["node"]), edges, core)
    last = max(x for x, _ in pos.values())
    exits = [n for n in pos if graph._is_exit(n)]
    assert exits and all(pos[n][0] == last for n in exits)
    assert all(0.5 < pos[n][0] < last for n in core)
    assert any("SUSPECTED RING" in text for _, text in heads)
    assert tallest >= 1


def test_edge_kinds_follow_the_transactions(bundle):
    world, scored, members, summary = bundle
    cid = int(summary["cluster_id"].iloc[0])
    res = graph.build_network(scored, world.transactions, world.accounts, members,
                              DEFAULT_THRESHOLD, cid)
    e = res.edges
    assert set(e["kind"]) <= set(graph.EDGE_STYLE)
    assert (e.loc[e["kind"] == "reported", "reported"] > 0).all()
    assert e.loc[e["kind"] == "exit", "dst"].map(graph._is_exit).all()
    assert (e.loc[e["kind"] == "transfer", "reported"] == 0).all()


def test_network_needs_no_label_columns(bundle):
    """The picture is built from scores and transactions; no truth column is passed in."""
    world, scored, members, summary = bundle
    truth = {"is_mule", "role", "ring_id", "ring_kind", "is_illicit"}
    assert not truth & set(scored.columns)
    assert not truth & set(world.transactions.columns)
    cid = int(summary["cluster_id"].iloc[0])
    res = graph.build_network(scored, world.transactions, world.accounts[["account_id", "bank"]],
                              members, DEFAULT_THRESHOLD, cid)
    assert not truth & set(res.nodes.columns)


def test_ring_story_sums_match_the_transactions(bundle):
    world, scored, members, summary = bundle
    cid = int(summary["cluster_id"].iloc[0])
    flagged, bridges = _ring(members, cid)
    group = set(flagged) | set(bridges)
    tx = world.transactions
    inside = tx[tx["src"].isin(group) & tx["dst"].isin(group)]["amount"].sum()
    cash = tx[tx["src"].isin(group) & (tx["dst"] == "CASH")]["amount"].sum()
    text = " ".join(ring_story(tx, world.accounts, scored, flagged, bridges))
    assert f"{len(flagged):,} flagged account" in text
    assert f"Rs {inside:,.0f} moved between" in text
    if cash > 0:
        assert f"Rs {cash:,.0f} was withdrawn as cash" in text
    assert "Why flagged" in text


def test_ring_story_small_cases():
    tx = pd.DataFrame({
        "timestamp": pd.to_datetime(["2025-06-01 10:00", "2025-06-01 12:00"]),
        "src": ["V1", "A"], "dst": ["A", "B"], "amount": [1000.0, 900.0],
        "reported": [True, False]})
    accounts = pd.DataFrame({"account_id": ["A", "B", "V1"], "bank": ["BANK_A", "BANK_B", "BANK_A"]})
    scored = pd.DataFrame({"reason_codes": ["R1;R3", "R1"]}, index=["A", "B"])
    lines = ring_story(tx, accounts, scored, ["A", "B"], [])
    text = " ".join(lines)
    assert "2 flagged accounts at 2 banks (A, B)" in text
    assert "1 of those payments (Rs 1,000) was reported" in text
    assert "No cash or crypto exit seen" in text
    assert "rapid pass-through (2 of 2)" in text
    assert ring_story(tx, accounts, scored, [], []) == []


def test_nothing_flagged_gives_a_message_not_a_crash(bundle):
    world, scored, members, _ = bundle
    none = members.iloc[0:0]
    res = graph.build_network(scored, world.transactions, world.accounts, none, threshold=101)
    assert res.nodes.empty and res.edges.empty
    assert "No accounts are flagged" in res.fig.layout.annotations[0].text


def test_node_budget_is_respected_and_explained(bundle):
    world, scored, members, summary = bundle
    res = graph.build_network(scored, world.transactions, world.accounts, members,
                              DEFAULT_THRESHOLD, max_nodes=40)
    assert len(res.nodes) <= 40
    assert "highest scores" in res.note
    cid = int(summary.sort_values("n_accounts")["cluster_id"].iloc[-1])
    tight = graph.build_network(scored, world.transactions, world.accounts, members,
                                DEFAULT_THRESHOLD, cid, max_nodes=25)
    assert len(tight.nodes) <= max(25, int(summary["n_accounts"].max()) + 5)


@pytest.mark.parametrize("scenario,seed", [("hard", 7), ("shifted", 7), ("standard", 3)])
def test_every_ring_can_be_drawn_and_described(scenario, seed):
    """No ring in other worlds breaks the picture or the summary (deep chains, crypto exits)."""
    world = generate_world(scenario, seed)
    scored = score_accounts(compute_features(world.accounts, world.transactions))
    members, summary = find_rings(scored, world.transactions, DEFAULT_THRESHOLD,
                                  accounts=world.accounts)
    assert len(summary) > 0
    for cid in summary["cluster_id"]:
        res = graph.build_network(scored, world.transactions, world.accounts, members,
                                  DEFAULT_THRESHOLD, int(cid))
        flagged, bridges = _ring(members, cid)
        assert set(flagged) | set(bridges) <= set(res.nodes["node"])
        lines = ring_story(world.transactions, world.accounts, scored, flagged, bridges)
        assert len(lines) >= 5 and all(line.endswith(".") for line in lines)


def test_hover_text_uses_only_entities_plotly_can_decode(bundle):
    """A named entity such as &middot; would be shown to the user as raw text."""
    import re
    world, scored, members, summary = bundle
    allowed = {"amp", "lt", "gt", "quot", "nbsp"}
    for cid in (None, int(summary["cluster_id"].iloc[0])):
        res = graph.build_network(scored, world.transactions, world.accounts, members,
                                  DEFAULT_THRESHOLD, cid)
        texts = [t for trace in res.fig.data for t in (trace.hovertext or trace.text or []) if t]
        assert texts
        named = {m for t in texts for m in re.findall(r"&([a-zA-Z]+);", str(t))}
        assert named <= allowed, named
