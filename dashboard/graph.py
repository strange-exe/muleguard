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
# Categorical palette: first five slots of the dataviz skill's pre-validated
# default (light mode). Validator: no hard-gate failures; the contrast WARN for
# orange / aqua / yellow / magenta is relieved by direct value labels and a
# "View as table" expander under every chart.
METHOD_COLORS: dict[str, str] = {
    "Scorecard (ours)": "#257de0",     # blue
    "Busiest accounts": "#f47230",     # orange
    "Pass-through rule": "#00b894",    # aqua
    "Logistic regression": "#f2a600",  # yellow
    "Gradient boosting": "#ee7fac",    # magenta
}
SERIES_BLUE = METHOD_COLORS["Scorecard (ours)"]
SERIES_ORANGE = METHOD_COLORS["Busiest accounts"]

# Status palette, reserved for risk bands (never used for categories).
BAND_COLORS: dict[str, str] = {"high": "#dc3c3d", "medium": "#fbb315", "low": "#0aac23"}
EXTERNAL_COLOR = "#8a8a8a"   # neutral grey: not an account of any bank
TEXT_COLOR = "#191919"
MUTED_COLOR = "#666666"
GRID_COLOR = "rgba(0,0,0,0.08)"
EDGE_COLOR = "rgba(90,90,90,0.45)"

METHOD_LABELS: dict[str, str] = {
    "scorecard": "Scorecard (ours)",
    "busiest": "Busiest accounts",
    "passthrough_rule": "Pass-through rule",
    "logreg": "Logistic regression",
    "gbm": "Gradient boosting",
}


def _base_layout(fig: go.Figure, height: int, title: str | None = None) -> go.Figure:
    """Shared look: white surface, normal text colour, small margins."""
    fig.update_layout(
        height=height, title=dict(text=title, font=dict(size=15, color=TEXT_COLOR)) if title else None,
        paper_bgcolor="white", plot_bgcolor="white",
        font=dict(color=TEXT_COLOR, size=13),
        margin=dict(l=10, r=10, t=50 if title else 20, b=10),
        legend=dict(font=dict(color=TEXT_COLOR)),
        hoverlabel=dict(font=dict(color=TEXT_COLOR), bgcolor="white"),
    )
    return fig


# --------------------------------------------------------------------------- #
# Network graph
# --------------------------------------------------------------------------- #
# Node kinds -> (legend name, marker shape). Shape is the colour-independent cue.
KIND_STYLE: dict[str, tuple[str, str]] = {
    "flagged_high": ("Flagged, high risk: score 70+ (red diamond)", "diamond"),
    "flagged_medium": ("Flagged, medium risk (amber square)", "square"),
    "bridge": ("Bridge candidate, not flagged: review (dark triangle)", "triangle-up"),
    "neighbour": ("Unflagged counterparty (grey circle)", "circle"),
    "external": ("Exit: cash or crypto exchange (cross)", "x"),
}
# Unflagged nodes are drawn in neutral greys, not the green "low" status colour:
# green would read as "cleared", which the detector never claims.
BRIDGE_COLOR = "#4a4a4a"
NEIGHBOUR_COLOR = "#c4c4c4"


@dataclass
class NetworkResult:
    """Figure plus the node and edge tables behind it (for the table view)."""

    fig: go.Figure
    nodes: pd.DataFrame
    edges: pd.DataFrame
    note: str = ""


def _fmt_rs(x: float) -> str:
    return f"Rs {x:,.0f}"


def _band_of(score: float) -> str:
    return "high" if score >= HIGH_THRESHOLD else "medium" if score >= DEFAULT_THRESHOLD else "low"


def _short_reasons(text: str, n: int = 3) -> str:
    """First few reasons as hover lines (HTML-escaped: the text is data)."""
    if not text:
        return ""
    parts = [html.escape(p.strip()) for p in text.split("; ") if p.strip()][:n]
    return "<br>".join("&bull; " + p for p in parts)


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
    the rings into one blob. A single ring also shows its unflagged counterparties.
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
    is_exit = a["other"].str.startswith(("CASH|", "EXT_EXCHANGE"))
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

    g = nx.Graph()
    g.add_nodes_from(nodes_set)
    g.add_edges_from(zip(edges["src"], edges["dst"]))
    pos = _packed_layout(g)

    rows = []
    seed_set, bridge_set = set(seeds), set(bridges)
    for n in sorted(nodes_set):
        if n.split("|")[0] == "CASH" or n not in is_account:
            kind, score, bank, why = "external", np.nan, "-", ""
            label = "CASH" if n.startswith("CASH|") else n
        else:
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
                     "x": pos[n][0], "y": pos[n][1]})
    nodes = pd.DataFrame(rows)
    nidx = nodes.set_index("node")

    fig = go.Figure()

    # --- edges: bucketed by width (Plotly lines have one width per trace) ----
    edges = edges.assign(width=(0.6 + 0.7 * np.log10(1 + edges["amount"] / 1000)).round(1))
    for w, grp in edges.groupby("width"):
        xs, ys = [], []
        for s, d in zip(grp["src"], grp["dst"]):
            xs += [nidx.at[s, "x"], nidx.at[d, "x"], None]
            ys += [nidx.at[s, "y"], nidx.at[d, "y"], None]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(width=float(w), color=EDGE_COLOR),
                                 hoverinfo="skip", showlegend=False))
    # invisible midpoints carry the edge hover text (direction, total, count)
    mx = (edges["src"].map(nidx["x"]) + edges["dst"].map(nidx["x"])) / 2
    my = (edges["src"].map(nidx["y"]) + edges["dst"].map(nidx["y"])) / 2
    etext = [f"{html.escape(nidx.at[s, 'label'])} &rarr; {html.escape(nidx.at[d, 'label'])}"
             f"<br>{_fmt_rs(amt)} in {n} payment(s)"
             + (f"<br>{int(rep)} reported as fraud" if rep else "")
             for s, d, amt, n, rep in zip(edges["src"], edges["dst"], edges["amount"],
                                          edges["n"], edges["reported"])]
    fig.add_trace(go.Scatter(x=mx, y=my, mode="markers", marker=dict(size=8, opacity=0),
                             text=etext, hoverinfo="text", showlegend=False))
    if len(edges) <= 350:   # arrowheads show direction of money; skipped when too dense
        for s, d in zip(edges["src"], edges["dst"]):
            x0, y0, x1, y1 = nidx.at[s, "x"], nidx.at[s, "y"], nidx.at[d, "x"], nidx.at[d, "y"]
            fig.add_annotation(x=x0 + 0.62 * (x1 - x0), y=y0 + 0.62 * (y1 - y0),
                               ax=x0 + 0.5 * (x1 - x0), ay=y0 + 0.5 * (y1 - y0),
                               xref="x", yref="y", axref="x", ayref="y", showarrow=True,
                               arrowhead=2, arrowsize=1.1, arrowwidth=1, arrowcolor=EDGE_COLOR, text="")

    # --- nodes: one trace per kind (own shape and legend entry) ---------------
    for kind, (name, symbol) in KIND_STYLE.items():
        sub = nodes[nodes["kind"] == kind]
        if sub.empty:
            continue
        if kind == "external":
            hover = [f"<b>{html.escape(r.label)}</b><br>External destination or source (not a bank account)"
                     for r in sub.itertuples()]
        else:
            hover = [f"<b>{html.escape(r.node)}</b> &middot; {html.escape(r.bank)}"
                     f"<br>Score {r.score:.0f} ({r.band} band)"
                     f"<br>{r.counterparties} distinct counterparties"
                     + (" (hub)" if r.counterparties > hub_degree else "")
                     + (f"<br>{_short_reasons(r.reasons)}" if kind != "neighbour" or r.score >= 20 else "")
                     for r in sub.itertuples()]
        size = 15 if kind.startswith("flagged") else 12 if kind == "bridge" else 9
        fig.add_trace(go.Scatter(
            x=sub["x"], y=sub["y"], mode="markers+text" if (kind == "external" and cluster_id is not None) else "markers",
            text=list(sub["label"]) if (kind == "external" and cluster_id is not None) else None, textposition="top center",
            textfont=dict(size=10, color=TEXT_COLOR), name=name,
            marker=dict(symbol=symbol, size=size, color=list(sub["colour"]),
                        line=dict(width=1.2, color=EXTERNAL_COLOR if kind in ("external", "neighbour") else "#ffffff")),
            hovertext=hover, hoverinfo="text"))

    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, scaleanchor="x", scaleratio=1)
    _base_layout(fig, 680)
    fig.update_layout(hovermode="closest", legend=dict(orientation="h", x=0, xanchor="left", y=1.02,
                                                       yanchor="bottom", font=dict(size=12, color=TEXT_COLOR)),
                      margin=dict(l=5, r=5, t=60, b=10))
    edges_out = edges[["src", "dst", "amount", "n", "reported"]].rename(columns={"n": "payments"})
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
