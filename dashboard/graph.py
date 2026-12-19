"""Plotly figures for the MuleGuard dashboard (network graph and evaluation charts).

Design rules (the same ones the slides must follow):
* Status colours (red / amber / green) mean RISK BAND and nothing else, and every
  such colour is paired with a node shape or a text label, so colour is never the
  only cue.
* Categorical series (the detection methods) use one fixed, colour-blind-checked
  palette that lives in ONE place: `METHOD_COLORS` below.
* Every chart has a single axis, thin marks and recessive gridlines. Text stays in
  the normal text colour; it is never coloured like a series.
* The network graph never draws all transactions: only flagged accounts, their
  bridge candidates and a capped number of direct neighbours.
"""

from __future__ import annotations

import html
import math
from dataclasses import dataclass

import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from muleguard.scoring import DEFAULT_THRESHOLD, HIGH_THRESHOLD

# --------------------------------------------------------------------------- #
# Palette (single source of truth)
# --------------------------------------------------------------------------- #
# The dashboard is dark (see .streamlit/config.toml), so every colour here is the
# dark-surface step of its hue, chosen for that surface and not a flipped light value.
# Categorical palette: first five slots of the dataviz skill's default, dark steps.
# Validator run against SURFACE (mode dark): lightness band, chroma, colour-blind
# separation (worst adjacent pair 11.1), normal-vision separation and 3:1 contrast
# all pass. Direct value labels and a "View as table" expander remain under every chart.
SURFACE = "#14161a"          # must match backgroundColor in .streamlit/config.toml
METHOD_COLORS: dict[str, str] = {
    "Scorecard (ours)": "#338ced",     # blue
    "Busiest accounts": "#e76624",     # orange
    "Pass-through rule": "#00a888",    # aqua
    "Logistic regression": "#d28e05",  # yellow
    "Gradient boosting": "#e24d8b",    # magenta
}
SERIES_BLUE = METHOD_COLORS["Scorecard (ours)"]
SERIES_ORANGE = METHOD_COLORS["Busiest accounts"]

# Status palette, reserved for risk bands (never used for categories).
BAND_COLORS: dict[str, str] = {"high": "#dc3c3d", "medium": "#fbb315", "low": "#0aac23"}
EXTERNAL_COLOR = "#9aa0aa"   # neutral grey: not an account of any bank
TEXT_COLOR = "#efefef"
MUTED_COLOR = "#9c9c9c"
GRID_COLOR = "#2c2f36"
HOVER_BG = "#22262d"
# Lines in the network graph. Kind is carried by dash as well as colour.
EDGE_COLOR = "rgba(190,196,206,0.40)"   # ordinary transfer
EDGE_EXIT_COLOR = "#00a888"             # money leaving as cash or to a crypto exchange
EDGE_REPORTED_COLOR = "#338ced"         # includes a payment a victim reported

METHOD_LABELS: dict[str, str] = {
    "scorecard": "Scorecard (ours)",
    "busiest": "Busiest accounts",
    "passthrough_rule": "Pass-through rule",
    "logreg": "Logistic regression",
    "gbm": "Gradient boosting",
}


def _base_layout(fig: go.Figure, height: int, title: str | None = None) -> go.Figure:
    """Shared look: dark surface, normal text colour, small margins."""
    fig.update_layout(
        height=height, title=dict(text=title, font=dict(size=15, color=TEXT_COLOR)) if title else None,
        paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        font=dict(color=TEXT_COLOR, size=13),
        margin=dict(l=10, r=10, t=50 if title else 20, b=10),
        legend=dict(font=dict(color=TEXT_COLOR)),
        hoverlabel=dict(font=dict(color=TEXT_COLOR), bgcolor=HOVER_BG, bordercolor=GRID_COLOR),
    )
    return fig


# --------------------------------------------------------------------------- #
# Network graph
# --------------------------------------------------------------------------- #
# Node kinds -> (legend name, marker shape). Shape is the colour-independent cue.
KIND_STYLE: dict[str, tuple[str, str]] = {
    "flagged_high": ("Flagged, high risk: score 70+ (red diamond)", "diamond"),
    "flagged_medium": ("Flagged, medium risk (amber square)", "square"),
    "bridge": ("Bridge candidate, not flagged: review (white triangle)", "triangle-up"),
    "neighbour": ("Unflagged counterparty (grey circle)", "circle"),
    "external": ("Exit: cash or crypto exchange (cross)", "x"),
}
# Line kinds -> (legend name, colour, dash).
EDGE_STYLE: dict[str, tuple[str, str, str]] = {
    "transfer": ("Transfer between accounts", EDGE_COLOR, "solid"),
    "exit": ("Money leaving as cash or crypto", EDGE_EXIT_COLOR, "solid"),
    "reported": ("Includes a victim-reported payment (dashed)", EDGE_REPORTED_COLOR, "dash"),
}
# Unflagged nodes are drawn in neutral greys, not the green "low" status colour:
# green would read as "cleared", which the detector never claims.
BRIDGE_COLOR = "#e4e7ec"
NEIGHBOUR_COLOR = "#6b717c"


@dataclass
class NetworkResult:
    """Figure plus the node and edge tables behind it (for the table view)."""

    fig: go.Figure
    nodes: pd.DataFrame
    edges: pd.DataFrame
    note: str = ""


def _fmt_rs(x: float) -> str:
    return f"Rs {x:,.0f}"


def _fmt_short(x: float) -> str:
    """Compact rupees for labels on the graph (lakh = 100,000)."""
    if x >= 1e5:
        return f"Rs {x / 1e5:.1f} L"
    if x >= 1e3:
        return f"Rs {x / 1e3:.0f}k"
    return f"Rs {x:.0f}"


def _is_exit(node: str) -> bool:
    return node.startswith(("CASH|", "EXT_EXCHANGE"))


def _band_of(score: float) -> str:
    return "high" if score >= HIGH_THRESHOLD else "medium" if score >= DEFAULT_THRESHOLD else "low"


# Plotly decodes numeric character references in hover text but only a handful of
# named ones, so bullets, arrows and dots are written as numbers (&#8226; &#8594; &#183;).
def _short_reasons(text: str, n: int = 3) -> str:
    """First few reasons as hover lines (HTML-escaped: the text is data)."""
    if not text:
        return ""
    parts = [html.escape(p.strip()) for p in text.split("; ") if p.strip()][:n]
    return "<br>".join("&#8226; " + p for p in parts)


def _empty_figure(message: str) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text=html.escape(message), x=0.5, y=0.5, xref="paper", yref="paper",
                       showarrow=False, font=dict(size=15, color=MUTED_COLOR))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return _base_layout(fig, 300)


def _packed_layout(g: nx.Graph) -> dict:
    """Lay out each connected component on its own, then tile them on a grid.

    Why: one spring layout over a disconnected graph flings components far apart
    and shrinks each to a dot. Kamada-Kawai is tidy for small components, spring
    (fixed seed, so the picture is reproducible) for larger ones.
    """
    comps = sorted(nx.connected_components(g), key=lambda c: (-len(c), min(c)))
    cols = max(1, math.ceil(math.sqrt(len(comps))))
    pos: dict = {}
    for i, comp in enumerate(comps):
        sub = g.subgraph(comp)
        if len(sub) == 1:
            local = {next(iter(comp)): np.array([0.0, 0.0])}
        elif len(sub) <= 40:
            local = nx.kamada_kawai_layout(sub)
        else:
            local = nx.spring_layout(sub, seed=7, k=3.0 / math.sqrt(len(sub)), iterations=200)
        xs = np.array([v[0] for v in local.values()])
        ys = np.array([v[1] for v in local.values()])
        span = max(np.ptp(xs), np.ptp(ys), 1e-9)
        scale = 0.9 if len(sub) > 1 else 0.0
        ox, oy = (i % cols) * 2.2, -(i // cols) * 2.2
        for n, v in local.items():
            pos[n] = ((v[0] - xs.mean()) / span * 2 * scale + ox,
                      (v[1] - ys.mean()) / span * 2 * scale + oy)
    return pos


# Ring accounts further than this many hops from the first receivers share the last
# ring column, so a very long chain cannot squeeze the columns into slivers.
MAX_HOPS = 5


def _flow_layout(nodes: set[str], edges: pd.DataFrame,
                 core: set[str]) -> tuple[dict, list[tuple[float, str]], int]:
    """Left-to-right "follow the money" layout for one ring.

    Columns: accounts that paid the ring | ring accounts, ordered by how many hops
    they are from the first receivers | where the money went. Within a column,
    nodes are ordered to sit near what they are connected to (one barycentre pass),
    which removes most line crossings. Returns positions, column headings and the
    size of the tallest column (used to set the figure height).
    Why not a force layout here: it shows that accounts are linked but not the
    order money moved in, which is the thing an analyst has to explain.
    """
    to_core = edges[edges["dst"].isin(core)].groupby("src")["amount"].sum()
    from_core = edges[edges["src"].isin(core)].groupby("dst")["amount"].sum()
    senders = {n for n in nodes - core if not _is_exit(n)
               and to_core.get(n, 0.0) > 0 and to_core.get(n, 0.0) >= from_core.get(n, 0.0)}
    receivers = nodes - core - senders

    dg = nx.DiGraph()
    dg.add_nodes_from(core)
    dg.add_edges_from((s, d) for s, d in zip(edges["src"], edges["dst"], strict=True) if s in core and d in core)
    entry = {d for s, d in zip(edges["src"], edges["dst"], strict=True) if s in senders and d in core}
    if not entry:
        entry = {n for n in core if dg.in_degree(n) == 0} or set(core)
    hops: dict[str, int] = {}
    for start in sorted(entry):
        for n, h in nx.single_source_shortest_path_length(dg, start).items():
            hops[n] = min(h, hops.get(n, h))
    max_hop = min(max(hops.values(), default=0), MAX_HOPS)
    col = dict.fromkeys(senders, 0)
    col.update({n: 1 + min(hops.get(n, 0), MAX_HOPS) for n in core})
    last = 2 + max_hop
    col.update(dict.fromkeys(receivers, last))

    money = (edges.groupby("src")["amount"].sum()
             .add(edges.groupby("dst")["amount"].sum(), fill_value=0.0))
    und = nx.Graph()
    und.add_nodes_from(nodes)
    und.add_edges_from(zip(edges["src"], edges["dst"], strict=True))
    by_col: dict[int, list[str]] = {}
    for n in sorted(nodes):
        by_col.setdefault(col[n], []).append(n)
    tallest = max(len(v) for v in by_col.values())
    pos: dict = {}

    def place(c: int, order: list[str]) -> None:
        # each column uses the full height, but a short column is not stretched edge to edge
        step = min(2.0 / max(len(order) - 1, 1), 0.5)
        stagger = c not in (0, last) and len(order) > 1
        for i, n in enumerate(order):
            dx = (0.16 if i % 2 else -0.16) if stagger else 0.0
            pos[n] = (c + dx, ((len(order) - 1) / 2 - i) * step)

    def bary(n: str, side) -> float:
        ys = [pos[m][1] for m in und.neighbors(n) if m in pos and side(col[m], col[n])]
        return float(np.mean(ys)) if ys else 0.0

    for c in sorted(by_col):          # left to right: sit near what feeds you
        if c == min(by_col):
            order = sorted(by_col[c], key=lambda n: (-money.get(n, 0.0), n))
        else:
            order = sorted(by_col[c], key=lambda n: (-bary(n, lambda a, b: a < b), -money.get(n, 0.0), n))
        place(c, order)
    first = min(by_col)               # then the first column sits near what it feeds
    place(first, sorted(by_col[first], key=lambda n: (-bary(n, lambda a, b: a > b), n)))

    heads = []
    if senders:
        heads.append((0.0, "<b>MONEY IN</b><br>who paid the ring"))
    heads.append((1 + max_hop / 2, "<b>SUSPECTED RING</b><br>money moves left to right"))
    if receivers:
        heads.append((float(last), "<b>MONEY OUT</b><br>where it went"))
    return pos, heads, tallest


def build_network(
    scored: pd.DataFrame,
    transactions: pd.DataFrame,
    accounts: pd.DataFrame,
    members: pd.DataFrame,
    threshold: float,
    cluster_id: int | None = None,
    max_nodes: int = 300,
    neighbours_per_node: int = 6,
    hub_degree: int = 40,
) -> NetworkResult:
    """Graph of flagged accounts, bridge candidates and a few direct neighbours.

    Why capped: an all-transactions graph of 60,000 edges is an unreadable
    hairball. We draw only edges that touch a flagged account or bridge, keep each
    one's `neighbours_per_node` biggest counterparties (by money), and shrink that
    number until the whole picture fits in `max_nodes`. Neighbours with more than
    `hub_degree` distinct counterparties are marked as hubs (shops etc.) in the
    hover text; their other edges are never drawn.
    `cluster_id=None` is the overview: every flagged account, bridge candidates
    and exits only, because victims who paid several rings would otherwise glue
    the rings into one blob. A single ring also shows its unflagged counterparties,
    is laid out left to right in the order money moved (`_flow_layout`), and carries
    account labels and amounts on its biggest lines.
    Node size grows with the money an account handled in the whole period. Line
    colour and dash say what kind of movement it is (`EDGE_STYLE`). Everything
    drawn comes from transactions and scores; labels are never read here.
    """
    bank_of = accounts.set_index("account_id")["bank"]
    is_account = set(scored.index.astype(str))

    if cluster_id is None:
        seeds = list(scored.index[scored["score"] >= threshold].astype(str))
        bridges = list(members.loc[members["is_bridge"], "account_id"])
    else:
        grp = members[members["cluster_id"] == cluster_id]
        seeds = list(grp.loc[~grp["is_bridge"], "account_id"])
        bridges = list(grp.loc[grp["is_bridge"], "account_id"])
    bridges = [b for b in bridges if b not in set(seeds)]
    note = ""
    if len(seeds) > max_nodes:
        top = scored.loc[seeds, "score"].sort_values(ascending=False).index[:max_nodes]
        note = f"{len(seeds)} accounts are flagged; showing the {max_nodes} highest scores."
        seeds = list(top)
        bridges = []
    if not seeds:
        return NetworkResult(_empty_figure("No accounts are flagged at this threshold."),
                             pd.DataFrame(), pd.DataFrame(), note)
    core = set(seeds) | set(bridges)

    # Edges touching the core, one row per (src, dst). The shared CASH id would
    # glue every ring together, so each account gets its own cash node.
    tx = transactions[transactions["src"].isin(core) | transactions["dst"].isin(core)].copy()
    tx["dst"] = np.where(tx["dst"] == "CASH", "CASH|" + tx["src"], tx["dst"])
    agg = (tx.groupby(["src", "dst"], sort=False)
             .agg(amount=("amount", "sum"), n=("amount", "size"),
                  reported=("reported", "sum"))
             .reset_index())

    # Neighbour budget: rank each core node's counterparties by money moved.
    a = agg.assign(core_node=np.where(agg["src"].isin(core), agg["src"], agg["dst"]),
                   other=np.where(agg["src"].isin(core), agg["dst"], agg["src"]))
    a = a[~a["other"].isin(core)]
    # Salary, bill and "other" externals say nothing about a ring; keep only exits
    # (cash, crypto exchange) among the external neighbours.
    is_exit = a["other"].map(_is_exit)
    a = a[is_exit] if cluster_id is None else a[a["other"].isin(is_account) | is_exit]
    pair_money = a.groupby(["core_node", "other"])["amount"].sum().reset_index()
    pair_money["rank"] = pair_money.groupby("core_node")["amount"].rank(
        method="first", ascending=False)
    cap = neighbours_per_node
    while True:
        keep = set(pair_money.loc[pair_money["rank"] <= cap, "other"])
        if len(core) + len(keep) <= max_nodes or cap == 0:
            break
        cap -= 1
    if len(core) + len(keep) > max_nodes:           # core alone is over budget: no neighbours
        keep = set()
    if cap < neighbours_per_node and not note:
        note = f"Neighbours limited to the {cap} biggest counterparties per account to keep ~{max_nodes} nodes."
    nodes_set = core | keep
    edges = agg[agg["src"].isin(nodes_set) & agg["dst"].isin(nodes_set)].reset_index(drop=True)

    degree = pd.concat([transactions[["src", "dst"]].rename(columns={"src": "a", "dst": "b"}),
                        transactions[["dst", "src"]].rename(columns={"dst": "a", "src": "b"})]
                       ).groupby("a")["b"].nunique()

    focus = cluster_id is not None
    heads: list[tuple[float, str]] = []
    tallest = 0
    if focus:
        pos, heads, tallest = _flow_layout(nodes_set, edges, core)
    else:
        g = nx.Graph()
        g.add_nodes_from(nodes_set)
        g.add_edges_from(zip(edges["src"], edges["dst"], strict=True))
        pos = _packed_layout(g)

    # Money each account handled over the whole period (drives node size and hover).
    money_out = transactions.groupby("src")["amount"].sum()
    money_in = transactions.groupby("dst")["amount"].sum()
    cash_in = edges[edges["dst"].str.startswith("CASH|")].set_index("dst")["amount"]

    rows = []
    seed_set, bridge_set = set(seeds), set(bridges)
    for n in sorted(nodes_set):
        if n.split("|")[0] == "CASH" or n not in is_account:
            kind, score, bank, why = "external", np.nan, "-", ""
            label = "CASH" if n.startswith("CASH|") else n
            m_in = float(cash_in.get(n, money_in.get(n, 0.0)))
            m_out = float(money_out.get(n, 0.0))
        else:
            m_in, m_out = float(money_in.get(n, 0.0)), float(money_out.get(n, 0.0))
            score = float(scored.at[n, "score"])
            bank = str(bank_of.get(n, "?"))
            why = str(scored.at[n, "reasons"])
            label = n
            if n in bridge_set:
                kind = "bridge"
            elif n in seed_set:
                kind = "flagged_high" if score >= HIGH_THRESHOLD else "flagged_medium"
            else:
                kind = "neighbour"
        if kind == "external":
            colour, band = EXTERNAL_COLOR, "n/a"
        else:
            band = _band_of(score)
            # a flagged account is never drawn green, even if the slider is below 50
            colour = (BRIDGE_COLOR if kind == "bridge" else NEIGHBOUR_COLOR if kind == "neighbour"
                      else BAND_COLORS["high" if kind == "flagged_high" else "medium"])
        rows.append({"node": n, "label": label, "kind": kind, "bank": bank, "score": score,
                     "band": band, "colour": colour, "reasons": why,
                     "counterparties": int(degree.get(n, 0)) if kind != "external" else np.nan,
                     "received": m_in, "sent": m_out,
                     "x": pos[n][0], "y": pos[n][1]})
    nodes = pd.DataFrame(rows)
    nidx = nodes.set_index("node")

    fig = go.Figure()

    # --- edges: one trace per (kind, width); Plotly lines have one style per trace
    edges = edges.assign(
        width=(0.6 + 0.7 * np.log10(1 + edges["amount"] / 1000)).round(1),
        kind=np.where(edges["reported"] > 0, "reported",
                      np.where(edges["dst"].map(_is_exit), "exit", "transfer")))
    for (kind, w), grp in edges.groupby(["kind", "width"]):
        _, colour, dash = EDGE_STYLE[kind]
        xs, ys = [], []
        for s, d in zip(grp["src"], grp["dst"], strict=True):
            xs += [nidx.at[s, "x"], nidx.at[d, "x"], None]
            ys += [nidx.at[s, "y"], nidx.at[d, "y"], None]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", opacity=1.0 if kind == "transfer" else 0.75,
                                 line=dict(width=float(w), color=colour, dash=dash),
                                 hoverinfo="skip", showlegend=False))
    # invisible midpoints carry the edge hover text (direction, total, count)
    mx = (edges["src"].map(nidx["x"]) + edges["dst"].map(nidx["x"])) / 2
    my = (edges["src"].map(nidx["y"]) + edges["dst"].map(nidx["y"])) / 2
    etext = [f"{html.escape(nidx.at[s, 'label'])} &#8594; {html.escape(nidx.at[d, 'label'])}"
             f"<br>{_fmt_rs(amt)} in {n} payment(s)"
             + (f"<br>{int(rep)} reported as fraud by the sender" if rep else "")
             + ("<br>Leaves the banking system here" if k == "exit" else "")
             for s, d, amt, n, rep, k in zip(edges["src"], edges["dst"], edges["amount"],
                                             edges["n"], edges["reported"], edges["kind"], strict=True)]
    fig.add_trace(go.Scatter(x=mx, y=my, mode="markers", marker=dict(size=8, opacity=0),
                             text=etext, hoverinfo="text", showlegend=False))
    if len(edges) <= 350:   # arrowheads show direction of money; skipped when too dense
        for s, d, k in zip(edges["src"], edges["dst"], edges["kind"], strict=True):
            x0, y0, x1, y1 = nidx.at[s, "x"], nidx.at[s, "y"], nidx.at[d, "x"], nidx.at[d, "y"]
            fig.add_annotation(x=x0 + 0.62 * (x1 - x0), y=y0 + 0.62 * (y1 - y0),
                               ax=x0 + 0.5 * (x1 - x0), ay=y0 + 0.5 * (y1 - y0),
                               xref="x", yref="y", axref="x", ayref="y", showarrow=True,
                               arrowhead=2, arrowsize=1.1, arrowwidth=1,
                               arrowcolor=EDGE_STYLE[k][1], text="")
    if focus:               # amounts on the biggest lines, so the picture reads without hovering
        for r in edges.nlargest(min(6, len(edges)), "amount").itertuples():
            x0, y0 = nidx.at[r.src, "x"], nidx.at[r.src, "y"]
            x1, y1 = nidx.at[r.dst, "x"], nidx.at[r.dst, "y"]
            fig.add_annotation(x=x0 + 0.34 * (x1 - x0), y=y0 + 0.34 * (y1 - y0), xref="x", yref="y",
                               text=_fmt_short(r.amount), showarrow=False,
                               font=dict(size=10, color=TEXT_COLOR), bgcolor=SURFACE, borderpad=1)
    for kind, (name, colour, dash) in EDGE_STYLE.items():   # legend keys for the line kinds
        if (edges["kind"] == kind).any():
            fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", name=name,
                                     line=dict(width=2.5, color=colour, dash=dash), hoverinfo="skip"))

    # --- nodes: one trace per kind (own shape and legend entry) ---------------
    handled = nodes["received"] + nodes["sent"]
    biggest = float(handled[nodes["kind"] != "external"].max() or 1.0) if len(nodes) else 1.0
    base_size = {"flagged_high": 13, "flagged_medium": 13, "bridge": 12, "neighbour": 8, "external": 10}
    if not focus:           # the overview holds every ring, so markers are smaller there
        base_size = {k: v - 3 for k, v in base_size.items()}
    grow = 13 if focus else 8
    for kind, (name, symbol) in KIND_STYLE.items():
        sub = nodes[nodes["kind"] == kind]
        if sub.empty:
            continue
        if kind == "external":
            hover = [f"<b>{html.escape(r.label)}</b><br>Not a bank account: money leaves the system here"
                     f"<br>{_fmt_rs(r.received)} arrived from the accounts shown"
                     for r in sub.itertuples()]
            size = [base_size[kind]] * len(sub)
        else:
            hover = [f"<b>{html.escape(r.node)}</b> &#183; {html.escape(r.bank)}"
                     f"<br>Score {r.score:.0f} of 100 ({r.band} band)"
                     f"<br>Received {_fmt_rs(r.received)}, sent {_fmt_rs(r.sent)} in the period"
                     f"<br>{r.counterparties} distinct counterparties"
                     + (" (hub)" if r.counterparties > hub_degree else "")
                     + (f"<br><i>Why:</i><br>{_short_reasons(r.reasons)}"
                        if r.reasons and (kind != "neighbour" or r.score >= 20) else "")
                     for r in sub.itertuples()]
            # area grows with money handled: sqrt keeps one huge account from dwarfing the rest
            size = list(base_size[kind] + grow * np.sqrt(handled[sub.index].clip(lower=0) / biggest))
        if focus and kind in ("flagged_high", "flagged_medium", "bridge"):
            text = [f"{r.node[-4:]} · {r.score:.0f}" for r in sub.itertuples()]
        elif focus and kind == "external":
            text = list(sub["label"])
        else:
            text = None
        fig.add_trace(go.Scatter(
            x=sub["x"], y=sub["y"], mode="markers+text" if text else "markers",
            text=text, textposition="top center",
            textfont=dict(size=10, color=TEXT_COLOR), name=name,
            # opacity is set because Plotly fades markers by default once a trace has many points
            marker=dict(symbol=symbol, size=size, color=list(sub["colour"]), opacity=1.0,
                        line=dict(width=1.5, color=SURFACE)),
            hovertext=hover, hoverinfo="text"))

    fig.update_xaxes(visible=False)
    if focus:
        last_x = max(x for x, _ in pos.values())
        fig.update_xaxes(range=[-0.55, last_x + 0.55])
        fig.update_yaxes(visible=False)
        for x, head in heads:
            fig.add_annotation(x=x, y=1.0, xref="x", yref="paper", yanchor="bottom", text=head,
                               showarrow=False, font=dict(size=12, color=MUTED_COLOR), align="center")
        _base_layout(fig, int(min(900, max(520, 380 + 16 * tallest))))
        fig.update_layout(hovermode="closest",
                          legend=dict(orientation="h", x=0, xanchor="left", y=-0.02, yanchor="top",
                                      font=dict(size=12, color=TEXT_COLOR)),
                          margin=dict(l=5, r=5, t=60, b=10))
    else:
        fig.update_yaxes(visible=False, scaleanchor="x", scaleratio=1)
        _base_layout(fig, 700)
        fig.update_layout(hovermode="closest",
                          legend=dict(orientation="h", x=0, xanchor="left", y=1.02, yanchor="bottom",
                                      font=dict(size=12, color=TEXT_COLOR)),
                          margin=dict(l=5, r=5, t=90, b=10))
    edges_out = edges[["src", "dst", "amount", "n", "reported", "kind"]].rename(columns={"n": "payments"})
    return NetworkResult(fig, nodes.drop(columns=["colour", "x", "y"]), edges_out, note)


# --------------------------------------------------------------------------- #
# Evaluation charts
# --------------------------------------------------------------------------- #
def methods_figure(table: pd.DataFrame) -> go.Figure:
    """Grouped bars: one group per metric, one bar per method, value on each bar.

    `table` index = method label (keys of METHOD_COLORS), columns = metrics 0..1.
    One shared 0-1 axis: all three metrics are proportions.
    """
    fig = go.Figure()
    for method in table.index:
        vals = table.loc[method]
        fig.add_trace(go.Bar(
            x=list(table.columns), y=list(vals.values), name=method,
            marker=dict(color=METHOD_COLORS.get(method, "#888888")),
            text=[f"{v:.2f}" for v in vals.values], textposition="outside",
            textfont=dict(size=11, color=TEXT_COLOR), cliponaxis=False,
            hovertemplate=f"<b>{html.escape(method)}</b><br>%{{x}}: %{{y:.3f}}<extra></extra>"))
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.05)
    fig.update_yaxes(range=[0, 1.12], title="Share (0 to 1)", gridcolor=GRID_COLOR, zeroline=False,
                     dtick=0.25)
    fig.update_xaxes(showgrid=False)
    _base_layout(fig, 420)
    fig.update_layout(legend=dict(orientation="h", y=1.12, x=0, font=dict(color=TEXT_COLOR)),
                      margin=dict(l=10, r=10, t=60, b=10))
    return fig


def sweep_figure(sweep: pd.DataFrame, threshold: float) -> go.Figure:
    """Precision and recall against the alert threshold (one 0-1 axis).

    Lines differ in dash as well as colour; each line carries a direct end label.
    """
    fig = go.Figure()
    specs = (("precision", "Precision", SERIES_BLUE, "solid"),
             ("recall", "Recall", SERIES_ORANGE, "dash"))
    last_t = float(sweep["threshold"].max())
    for col, label, colour, dash in specs:
        end = [""] * (len(sweep) - 1) + [f"{label} {sweep[col].iloc[-1]:.2f}"]
        fig.add_trace(go.Scatter(
            x=sweep["threshold"], y=sweep[col], mode="lines+markers+text", name=label,
            line=dict(color=colour, width=2, dash=dash), marker=dict(size=5),
            text=end, textposition="middle right", textfont=dict(size=12, color=TEXT_COLOR),
            hovertemplate=f"<b>{label}</b><br>threshold %{{x:.0f}}: %{{y:.3f}}<extra></extra>"))
    fig.add_vline(x=threshold, line=dict(color=MUTED_COLOR, width=1, dash="dot"),
                  annotation_text=f"current threshold {threshold:.0f}", annotation_position="bottom right",
                  annotation_font=dict(color=TEXT_COLOR, size=12))
    fig.update_yaxes(range=[0, 1.05], title="Share (0 to 1)", gridcolor=GRID_COLOR, zeroline=False)
    fig.update_xaxes(title="Alert threshold (score)", range=[float(sweep["threshold"].min()) - 2, last_t + 14],
                     showgrid=False)
    _base_layout(fig, 380)
    fig.update_layout(legend=dict(orientation="h", y=1.12, x=0, font=dict(color=TEXT_COLOR)),
                      margin=dict(l=10, r=10, t=50, b=10))
    return fig


def timeline_figure(timeline: pd.DataFrame) -> go.Figure:
    """Accounts flagged at the end of each day of the replay (one series, one axis)."""
    fig = go.Figure(go.Bar(
        x=timeline["day"], y=timeline["flagged"], marker=dict(color=SERIES_BLUE),
        customdata=timeline[["new_flagged", "transactions"]].to_numpy(), showlegend=False,
        hovertemplate=("<b>End of day %{x}</b><br>flagged accounts: %{y}<br>"
                       "flagged for the first time: %{customdata[0]}<br>"
                       "transactions seen so far: %{customdata[1]:,}<extra></extra>")))
    fig.update_yaxes(title="Accounts flagged", gridcolor=GRID_COLOR, zeroline=False, rangemode="tozero")
    fig.update_xaxes(title="Day of the period (detector re-run at the end of each day)",
                     showgrid=False, dtick=max(1, len(timeline) // 15))
    return _base_layout(fig, 340)


def hbar_figure(values: pd.Series, x_title: str, fmt: str = ".2f", x_max: float | None = None,
                color: str = SERIES_BLUE, height: int | None = None) -> go.Figure:
    """Single-series horizontal bar chart with a value label on every bar."""
    s = values.sort_values()
    fig = go.Figure(go.Bar(
        x=s.values, y=[str(i) for i in s.index], orientation="h", marker=dict(color=color),
        text=[format(v, fmt) for v in s.values], textposition="outside", cliponaxis=False,
        textfont=dict(size=12, color=TEXT_COLOR), showlegend=False,
        hovertemplate=f"<b>%{{y}}</b><br>{html.escape(x_title)}: %{{x:{fmt}}}<extra></extra>"))
    top = x_max if x_max is not None else (float(s.max()) * 1.2 if len(s) and s.max() > 0 else 1.0)
    fig.update_xaxes(range=[0, top], title=x_title, gridcolor=GRID_COLOR, zeroline=False)
    if fmt == ".0f":                      # counts: whole-number ticks only
        fig.update_xaxes(tickformat="d", dtick=1 if top <= 10 else None)
    fig.update_yaxes(showgrid=False)
    _base_layout(fig, height or max(180, 42 * len(s) + 70))
    fig.update_layout(margin=dict(l=10, r=40, t=10, b=10))
    return fig


def breakdown_figure(points: pd.Series, max_points: pd.Series) -> go.Figure:
    """Score breakdown for one account: points earned per signal, with the maximum.

    Direct labels read "earned / maximum" so an analyst sees how close to the cap
    each signal is. One axis (points); one colour (the bar's meaning is the label).
    """
    order = points.sort_values().index
    fig = go.Figure(go.Bar(
        x=[float(points[c]) for c in order], y=list(order), orientation="h",
        marker=dict(color=SERIES_BLUE), showlegend=False,
        text=[f"{points[c]:.1f} / {max_points[c]:g}" for c in order], textposition="outside",
        textfont=dict(size=12, color=TEXT_COLOR), cliponaxis=False,
        hovertemplate="<b>%{y}</b><br>%{x:.2f} points<extra></extra>"))
    fig.update_xaxes(range=[0, float(max_points.max()) * 1.25], title="Points earned",
                     gridcolor=GRID_COLOR, zeroline=False)
    fig.update_yaxes(showgrid=False)
    _base_layout(fig, 40 * len(points) + 70)
    fig.update_layout(margin=dict(l=10, r=40, t=10, b=10))
    return fig
