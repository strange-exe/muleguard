"""MuleGuard dashboard (Streamlit): cross-bank money-mule detection on SYNTHETIC data.

Run with:  streamlit run app.py

Layout: a sidebar of controls and six tabs (Network, Alerts, Rings, Timeline,
Evaluation, Data). The data is either a simulated world or two CSV files the
user uploads; the detector code path is the same. Honesty rules built into the page:
* a SIMULATION banner is always at the top;
* the detector's views (Network, Alerts, Rings, Data) never touch ground-truth
  labels; labels are only read when the "Reveal ground truth" toggle is on, and
  only the Evaluation tab (plus an optional marker column) uses them.
"""

from __future__ import annotations

import io
from types import SimpleNamespace

import pandas as pd
import streamlit as st

from dashboard import graph
from dashboard.casefile import case_file
from dashboard.story import ring_story
from muleguard.evaluate import (
    TRAIN_SCENARIO,
    TRAIN_SEEDS,
    compare_methods,
    evaluate,
    find_rings,
    threshold_sweep,
)
from muleguard.features import compute_features
from muleguard.generator import generate_world
from muleguard.ingest import InputError, prepare_inputs
from muleguard.replay import replay, ring_lead
from muleguard.scoring import (
    DEFAULT_THRESHOLD,
    REDUCTIONS,
    SIGNALS,
    score_accounts,
    signal_table,
)

st.set_page_config(page_title="MuleGuard (simulation)", layout="wide")

BANNER = ("SIMULATION: all data is synthetic; every parameter is a design assumption, "
          "not a real statistic.")
SCENARIO_HELP = {
    "standard": "Standard: the scenario the scorecard was tuned on.",
    "hard": "Hard: not used for tuning. More slow, rented and camouflaged rings; lower report rate.",
    "shifted": "Shifted: not used for tuning. More crypto exits, deeper chains, structured amounts.",
}


# Page chrome only: a compact header so the first screen shows data, a slim banner that
# stays visible, and tabs large enough to read as the main navigation. Colours match
# .streamlit/config.toml.
PAGE_STYLE = """
<style>
.block-container { padding-top: 2.2rem; }
.mg-head { display: flex; align-items: baseline; gap: 16px; flex-wrap: wrap; margin-bottom: 8px; }
.mg-name { font-size: 2rem; font-weight: 700; letter-spacing: -0.5px; color: #efefef; }
.mg-tag { font-size: 1rem; color: #a8b0bd; }
.mg-banner { border-left: 4px solid #e0a52e; background: #2a2618; color: #f1d58a;
             padding: 6px 12px; font-size: 0.85rem; border-radius: 2px; margin-bottom: 14px; }
.mg-path { color: #a8b0bd; font-size: 0.9rem; margin: 6px 0 2px; }
.mg-path b { color: #efefef; font-weight: 600; }
[data-testid="stTab"] p { font-size: 1.05rem; font-weight: 600; }
[data-testid="stTabs"] [role="tablist"] { gap: 1.5rem; }
</style>
"""


def rs(x: float) -> str:
    """Rupee formatting used everywhere on the page."""
    return f"Rs {x:,.0f}"


def rs_short(x: float) -> str:
    """Rupees in lakh or crore, for a headline tile too narrow for the full figure."""
    if x >= 1e7:
        return f"{x / 1e7:.2f} crore"
    if x >= 1e5:
        return f"{x / 1e5:.1f} lakh"
    return f"{x:,.0f}"


# --------------------------------------------------------------------------- #
# Cached computation
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner="Generating the synthetic world and scoring accounts...", max_entries=6)
def load_bundle(scenario: str, seed: int) -> dict:
    """Generate + features + scores once per (scenario, seed).

    The threshold is deliberately NOT an argument, so moving the slider never
    regenerates the world. Nothing here reads labels: the world object carries
    them, but only `evaluation_view` looks at them.
    """
    world = generate_world(scenario, seed)
    features = compute_features(world.accounts, world.transactions)
    return {"world": world, "features": features, "scored": score_accounts(features)}


@st.cache_data(show_spinner=False, max_entries=24)
def ring_view(scenario: str, seed: int, threshold: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Detector side only (no labels): suspected rings at this threshold."""
    b = load_bundle(scenario, seed)
    return find_rings(b["scored"], b["world"].transactions, threshold, accounts=b["world"].accounts)


@st.cache_data(show_spinner="Evaluating against ground truth...", max_entries=24)
def evaluation_view(scenario: str, seed: int, threshold: float, with_ml: bool) -> dict:
    """Examiner side: the only function that reads labels. Re-run per threshold."""
    b = load_bundle(scenario, seed)
    world, scored = b["world"], b["scored"]
    members, summary = ring_view(scenario, seed, threshold)
    features = b["features"]
    metrics = evaluate(scored, world.labels, world.transactions, world.txn_labels, threshold,
                       features=features, rings=(members, summary))
    notes: list[str] = []
    ml = with_ml
    if ml and scenario == TRAIN_SCENARIO and seed in TRAIN_SEEDS:
        ml = False
        notes.append(f"ML baselines skipped: {scenario} seed {seed} is one of their training worlds.")
    methods = compare_methods(world, features, scored, threshold, with_ml=ml)
    sweep = threshold_sweep(scored, world.labels)
    return {"metrics": metrics, "methods": methods, "sweep": sweep, "notes": notes,
            "labels": world.labels}


@st.cache_data(show_spinner="Checking the files and scoring accounts...", max_entries=3)
def load_upload(accounts_csv: bytes, transactions_csv: bytes) -> dict:
    """Score a user's own CSV files. There are no labels here at all."""
    acc, tx, notes = prepare_inputs(pd.read_csv(io.BytesIO(accounts_csv), dtype=str),
                                    pd.read_csv(io.BytesIO(transactions_csv), dtype=str))
    features = compute_features(acc, tx)
    return {"world": SimpleNamespace(accounts=acc, transactions=tx), "features": features,
            "scored": score_accounts(features), "notes": notes}


@st.cache_data(show_spinner="Replaying the period day by day...", max_entries=6)
def replay_view(_accounts: pd.DataFrame, _transactions: pd.DataFrame, key: str,
                threshold: float) -> tuple[pd.DataFrame, pd.Series]:
    """Detector side only. `key` names the data set so the cache can tell worlds apart."""
    return replay(_accounts, _transactions, threshold)


@st.cache_data(show_spinner=False)
def sample_files() -> tuple[bytes, bytes]:
    """A small labelled-free example in the upload format (a simulated world, labels removed)."""
    w = generate_world("standard", 7)
    return (w.accounts.to_csv(index=False).encode(), w.transactions.to_csv(index=False).encode())


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
st.markdown(PAGE_STYLE, unsafe_allow_html=True)
st.markdown(
    f"<div class='mg-head'><span class='mg-name'>MuleGuard</span>"
    f"<span class='mg-tag'>Cross-bank money-mule detection, with a reason for every alert</span></div>"
    f"<div class='mg-banner'>{BANNER}</div>",
    unsafe_allow_html=True)

with st.sidebar:
    st.header("Controls")
    source = st.radio("Data", ["Simulated world", "Your own CSV files"], key="source",
                      help="Simulated: a synthetic world we can grade. Your own: upload two CSV "
                           "files and the same detector scores them. No fraud labels are needed.")
    uploaded = source == "Your own CSV files"
    acc_bytes = tx_bytes = None
    acc_name = tx_name = ""
    if uploaded:
        up_acc = st.file_uploader("Accounts CSV", type="csv", key="up_acc",
                                  help="Columns: account_id, bank, opened_at")
        up_tx = st.file_uploader("Transactions CSV", type="csv", key="up_tx",
                                 help="Columns: timestamp, src, dst, amount. Optional: channel "
                                      "(ATM and CRYPTO mark exits), reported (true/false), txn_id.")
        s_acc, s_tx = sample_files()
        if up_acc is not None and up_tx is not None:
            acc_bytes, tx_bytes = up_acc.getvalue(), up_tx.getvalue()
            acc_name, tx_name = up_acc.name, up_tx.name
        elif st.checkbox("Use the example files instead", key="use_example",
                         help="Runs the upload path on the example pair below, so you can "
                              "see it work without files of your own."):
            acc_bytes, tx_bytes = s_acc, s_tx
            acc_name, tx_name = "example accounts.csv", "example transactions.csv"
        st.caption("Need the format? Download an example pair (synthetic, labels removed).")
        st.download_button("Example accounts.csv", s_acc, file_name="accounts.csv", mime="text/csv")
        st.download_button("Example transactions.csv", s_tx, file_name="transactions.csv",
                           mime="text/csv")
        st.caption("Uploaded files are processed in memory for this session and are not stored. "
                   "Do not upload real customer data to this public demo.")
    scenario = st.selectbox("Scenario", ["standard", "hard", "shifted"], index=0,
                            help="standard = tuning scenario; hard and shifted were not used for tuning.",
                            disabled=uploaded)
    if not uploaded:
        st.caption(SCENARIO_HELP[scenario])
    seed = int(st.number_input("Seed", min_value=0, max_value=1_000_000, value=42, step=1,
                               help="Same seed + scenario always gives the same world.",
                               disabled=uploaded))
    if not uploaded and scenario == TRAIN_SCENARIO and seed in TRAIN_SEEDS:
        st.caption("Seeds 1-5 of standard were used for tuning; results there are optimistic.")
    threshold = float(st.slider("Alert threshold (score)", 20, 90, int(DEFAULT_THRESHOLD), 1,
                                help="Accounts scoring at or above this are flagged."))
    reveal = st.toggle("Reveal ground truth", value=False, disabled=uploaded,
                       help="Shows labels known only to the simulator. Off = analyst's view. "
                            "Uploaded data has no ground truth.") and not uploaded
    with_ml = st.checkbox("Include ML baselines (slower)", value=False, disabled=uploaded,
                          help="Logistic regression and gradient boosting, trained on standard "
                               "seeds 1-5. Takes about 10 s the first time.")
    st.divider()
    st.caption("The detector (features, scoring, ring clustering) never reads labels. "
               "Labels are used only to grade it, and only when the toggle is on.")

if uploaded:
    if acc_bytes is None or tx_bytes is None:
        st.info("Upload an accounts CSV and a transactions CSV in the sidebar. The detector "
                "then scores every account, explains each alert and groups alerts into "
                "suspected rings, exactly as it does on the simulated data. It needs no "
                "fraud labels. An example pair of files is in the sidebar.")
        st.stop()
    try:
        bundle = load_upload(acc_bytes, tx_bytes)
    except InputError as err:
        st.error("These files cannot be used:\n\n" + "\n".join(f"- {p}" for p in err.problems))
        st.stop()
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as err:
        st.error(f"Could not read one of the files as CSV: {err}")
        st.stop()
    world, scored = bundle["world"], bundle["scored"]
    members, ring_summary = find_rings(scored, world.transactions, threshold,
                                       accounts=world.accounts)
    data_key = f"upload-{hash((acc_bytes, tx_bytes))}"
    data_label = f"uploaded files ({acc_name}, {tx_name})"
    file_tag = "upload"
    st.success("Scoring your uploaded files. Nothing on this page comes from fraud labels.")
    for note in bundle["notes"]:
        st.caption(f"Note: {note}")
else:
    bundle = load_bundle(scenario, seed)
    world, scored = bundle["world"], bundle["scored"]
    members, ring_summary = ring_view(scenario, seed, threshold)
    data_key = f"sim-{scenario}-{seed}"
    data_label = f"simulated world, scenario {scenario}, seed {seed} (synthetic)"
    file_tag = f"{scenario}_{seed}"
flagged = scored[scored["score"] >= threshold]
bank_of = world.accounts.set_index("account_id")["bank"]

flag_share = len(flagged) / len(scored) if len(scored) else 0.0
ring_exits = float(ring_summary["exit_amount"].sum()) if not ring_summary.empty else 0.0
c1, c2, c3, c4, c5 = st.columns([1, 1, 1, 1, 1.35])
c1.metric("Accounts", f"{len(scored):,}", border=True)
c2.metric("Transactions", f"{len(world.transactions):,}", border=True)
c3.metric("Flagged accounts", f"{len(flagged):,}", border=True,
          help=f"{flag_share:.1%} of all accounts score at or above the threshold of "
               f"{threshold:.0f}. This is the analyst's review queue.")
c4.metric("Suspected rings", f"{len(ring_summary):,}", border=True,
          help="Groups of flagged accounts that moved money to each other.")
c5.metric("Cash and crypto out (Rs)", rs_short(ring_exits), border=True,
          help=f"{rs(ring_exits)} in ATM withdrawals and crypto purchases by accounts in the "
               "suspected rings, over the whole period. Read from the transactions, not "
               "from labels.")
st.markdown(
    "<div class='mg-path'>Suggested path: <b>Alerts</b> (who, and why) &rarr; <b>Rings</b> "
    "(how they connect, case file) &rarr; <b>Timeline</b> (how early) &rarr; "
    "<b>Network</b> (the whole picture)</div>", unsafe_allow_html=True)

tab_net, tab_alerts, tab_rings, tab_time, tab_eval, tab_data = st.tabs(
    ["Network", "Alerts", "Rings", "Timeline", "Evaluation", "Data"])


def reading_guide() -> None:
    """How to read the network picture, in the words an analyst would use."""
    with st.expander("How to read this picture"):
        st.markdown(
            "- **Shape and colour = what the detector decided.** Red diamond: flagged, score 70 or "
            "more. Amber square: flagged, score below 70. White triangle: not flagged, but it links "
            "flagged accounts, so it is listed for review. Grey circle: an ordinary counterparty. "
            "Cross: cash or a crypto exchange, where money leaves the banking system.\n"
            "- **Size = money handled.** A bigger marker received and sent more money in the period.\n"
            "- **Lines = money moved.** The arrow points from sender to receiver and a thicker line "
            "means more money (log scale). Green lines leave as cash or crypto. Blue dashed lines "
            "include a payment the sender reported as fraud.\n"
            "- **One ring in focus** is drawn left to right in the order money moved: who paid in, "
            "the ring's accounts, then where it went. Labels show the last four characters of the "
            "account number and its score; amounts are printed on the biggest lines.\n"
            "- **Hover** over a marker for its score and reasons, or over the middle of a line for "
            "the amount and number of payments.\n"
            "- The picture is evidence for review, not proof. It never shows every transaction.")


def show_ring_story(cluster_id: int) -> None:
    """Plain-English facts about one ring (counts and sums from transactions; no labels)."""
    grp = members[members["cluster_id"] == cluster_id]
    lines = ring_story(world.transactions, world.accounts, scored,
                       list(grp.loc[~grp["is_bridge"], "account_id"]),
                       list(grp.loc[grp["is_bridge"], "account_id"]))
    with st.container(border=True):
        st.markdown(f"**What ring {cluster_id} did, in plain words**")
        st.markdown("\n".join(f"- {line}" for line in lines))
        st.caption("Counts and sums read from the transactions. Grounds for review, not proof.")


def table_view(df: pd.DataFrame, label: str = "View as table") -> None:
    """Every chart gets a table twin (accessibility, and lets judges read exact values)."""
    with st.expander(label):
        st.dataframe(df, width="stretch", hide_index=True)


# --------------------------------------------------------------------------- #
# Network
# --------------------------------------------------------------------------- #
with tab_net:
    st.subheader("Network of flagged accounts")
    if ring_summary.empty:
        options: list[str | int] = ["All flagged"]
    else:
        options = ["All flagged", *(int(c) for c in ring_summary["cluster_id"])]
    sizes = ring_summary.set_index("cluster_id")["n_accounts"].to_dict() if len(ring_summary) else {}
    choice = st.selectbox("Focus", options, key="net_focus",
                          format_func=lambda c: c if c == "All flagged"
                          else f"Suspected ring {c} ({sizes.get(c, '?')} flagged accounts)")
    res = graph.build_network(scored, world.transactions, world.accounts, members, threshold,
                              None if choice == "All flagged" else int(choice))
    if choice != "All flagged":
        show_ring_story(int(choice))
    st.plotly_chart(res.fig, width="stretch")
    if choice == "All flagged":
        st.caption("Overview: every flagged account, the go-between accounts that link them, and "
                   "their cash or crypto exits. Each cluster is one suspected ring. Pick a ring "
                   "under Focus to follow its money step by step.")
    else:
        st.caption("Read left to right: who paid in, the ring's accounts in the order money "
                   "reached them, and where it went. Unflagged counterparties are limited to the "
                   "largest by money.")
    reading_guide()
    if res.note:
        st.info(res.note)
    if not res.nodes.empty:
        show = res.nodes.assign(score=res.nodes["score"].round(1)).drop(columns=["reasons"])
        table_view(show, "View nodes as table")
        table_view(res.edges.assign(amount=res.edges["amount"].round(0)), "View edges as table")

# --------------------------------------------------------------------------- #
# Alerts
# --------------------------------------------------------------------------- #
with tab_alerts:
    st.subheader(f"Alerts: {len(flagged)} accounts at or above score {threshold:.0f}")
    if flagged.empty:
        st.info("No accounts are flagged at this threshold. Lower the threshold in the sidebar.")
    else:
        alerts = (flagged.sort_values("score", ascending=False)
                  .join(bank_of)[["bank", "score", "band", "reason_codes", "reasons"]]
                  .rename_axis("account").reset_index())
        shown = alerts.assign(
            main_reason=alerts["reasons"].str.split("; ").str[0],
            band=alerts["band"].str.capitalize(),
            n_signals=alerts["reason_codes"].str.split(";").str.len())
        st.caption("Highest score first. Pick an account below to see where its points came from.")
        st.dataframe(
            shown[["account", "bank", "score", "band", "n_signals", "main_reason",
                   "reason_codes"]],
            width="stretch", hide_index=True, height=320,
            column_config={
                "account": "Account", "bank": "Bank",
                "band": st.column_config.TextColumn(
                    "Risk", help="High at 70 or more, medium from the threshold to 70."),
                "n_signals": st.column_config.NumberColumn(
                    "Signals", help=f"How many of the {len(SIGNALS)} signals added points.",
                    format="%d", width="small"),
                "score": st.column_config.ProgressColumn(
                    "Score", format="%.0f", min_value=0, max_value=100,
                    help="0 to 100. Flagged at or above the threshold in the sidebar."),
                "main_reason": st.column_config.TextColumn("Main reason", width="large"),
                "reason_codes": st.column_config.TextColumn(
                    "Codes", help="Codes of every signal that added points, strongest first. "
                                    "The Data tab lists what each code means."),
            })
        acct = st.selectbox("Inspect an account", list(alerts["account"]), key="alert_pick")
        row = scored.loc[acct]
        left, right = st.columns([3, 2])
        with left:
            st.markdown(f"**{acct}** ({bank_of.get(acct, '?')}): score **{row['score']:.1f}**, "
                        f"band **{row['band']}**")
            pts = pd.Series({s.code: float(row[f"pts_{s.code}"]) for s in SIGNALS})
            names = {s.code: f"{s.code} {s.name}" for s in SIGNALS}
            maxes = pd.Series({names[s.code]: s.points for s in SIGNALS})
            pts.index = [names[c] for c in pts.index]
            st.plotly_chart(graph.breakdown_figure(pts, maxes), width="stretch")
            table_view(pd.DataFrame({"signal": pts.index, "points": pts.values,
                                     "max_points": maxes.values}))
            st.caption(f"Signals sum to {pts.sum():.1f} (capped at 100), then reductions "
                       "multiply the total.")
        with right:
            st.markdown("**Reductions applied**")
            applied = [(r, float(row[f"red_{r.code}"])) for r in REDUCTIONS
                       if float(row[f"red_{r.code}"]) < 0.999]
            if applied:
                for r, m in applied:
                    st.write(f"- {r.code} {r.name}: score x {m:.2f} (cut {1 - m:.0%})")
            else:
                st.write("None.")
            st.markdown("**Why it was flagged (plain English)**")
            for part in str(row["reasons"]).split("; "):
                st.write(f"- {part}")
        tx = world.transactions
        mine = tx[(tx["src"] == acct) | (tx["dst"] == acct)].tail(25).copy()
        mine["direction"] = mine["src"].map(lambda s: "out" if s == acct else "in")
        mine["counterparty"] = mine.apply(lambda r: r["dst"] if r["src"] == acct else r["src"], axis=1)
        st.markdown("**Most recent transactions (up to 25)**")
        mine = mine.sort_values("timestamp", ascending=False)
        mine["amount"] = mine["amount"].map(rs)
        st.dataframe(mine[["timestamp", "direction", "counterparty", "amount", "channel", "reported"]],
                     width="stretch", hide_index=True,
                     column_config={
                         "timestamp": st.column_config.DatetimeColumn("When", format="D MMM, HH:mm"),
                         "direction": "Direction", "counterparty": "Counterparty",
                         "amount": "Amount", "channel": "Channel",
                         "reported": st.column_config.CheckboxColumn(
                             "Reported", help="A victim reported this payment as fraud."),
                     })

# --------------------------------------------------------------------------- #
# Rings
# --------------------------------------------------------------------------- #
with tab_rings:
    st.subheader("Suspected rings")
    st.caption("A ring = flagged accounts linked directly, or through one unflagged "
               "bridge account. Bridges are listed for review: they may be missed mules.")
    if ring_summary.empty:
        st.info("No rings at this threshold.")
    else:
        rsum = ring_summary.copy()
        rsum["money_moved"] = rsum["money_moved"].map(rs)
        rsum["exit_amount"] = rsum["exit_amount"].map(rs)
        rsum["bank_list"] = rsum["bank_list"].str.replace("BANK_", "")
        st.dataframe(
            rsum.drop(columns=["banks"]), width="stretch", hide_index=True,
            column_config={
                "cluster_id": "Ring", "n_accounts": "Flagged accounts",
                "n_bridges": st.column_config.NumberColumn(
                    "Bridge candidates", help="Unflagged go-between accounts, listed for review."),
                "bank_list": "Banks involved",
                "money_moved": st.column_config.TextColumn(
                    "Moved inside the ring", help="Rupees transferred between ring members."),
                "exit_amount": st.column_config.TextColumn(
                    "Left as cash or crypto", help="ATM withdrawals and crypto purchases by members."),
                "first_seen": st.column_config.DatetimeColumn(
                    "First activity", format="D MMM",
                    help="First transaction of any kind by a member, ordinary payments included."),
                "last_seen": st.column_config.DatetimeColumn(
                    "Last activity", format="D MMM",
                    help="Last transaction of any kind by a member, ordinary payments included."),
            })
        rid = st.selectbox("Ring", [int(c) for c in ring_summary["cluster_id"]], key="ring_pick",
                           format_func=lambda c: f"Ring {c} ({sizes.get(c, '?')} flagged accounts)")
        mem = members[members["cluster_id"] == rid].copy()
        mem = mem.join(scored[["score", "band", "reason_codes"]], on="account_id")
        mem["bank"] = mem["account_id"].map(bank_of)
        mem["status"] = mem["is_bridge"].map({True: "bridge candidate: review", False: "flagged"})
        if reveal:
            lab = evaluation_view(scenario, seed, threshold, False)["labels"].set_index("account_id")
            mem["True mule (ground truth)"] = mem["account_id"].map(lab["is_mule"])
        ring_net = graph.build_network(scored, world.transactions, world.accounts, members,
                                       threshold, int(rid))
        show_ring_story(int(rid))
        st.download_button(
            f"Download case file for ring {rid}",
            case_file(int(rid), members, scored, world.accounts, world.transactions,
                      threshold, data_label).encode(),
            file_name=f"muleguard_case_ring_{rid}_{file_tag}.md", mime="text/markdown",
            help="Everything on this screen for this ring as one document: accounts, reasons, "
                 "money in, transfers, exits and the banks that need to see it.")
        st.plotly_chart(ring_net.fig, width="stretch", key="ring_fig")
        st.caption("Read left to right: who paid in, the ring's accounts, where the money went. "
                   "How to read the shapes and lines is explained under the Network tab.")
        st.dataframe(mem.drop(columns=["is_bridge", "cluster_id"]).sort_values(
            ["status", "score"], ascending=[False, False]),
            width="stretch", hide_index=True,
            column_config={
                "account_id": "Account", "band": "Risk band", "bank": "Bank", "status": "Status",
                "score": st.column_config.ProgressColumn("Score", format="%.0f",
                                                         min_value=0, max_value=100),
                "reason_codes": "Signals",
            })

# --------------------------------------------------------------------------- #
# Timeline (detector side: NO labels)
# --------------------------------------------------------------------------- #
with tab_time:
    st.subheader("Timeline: when would each alert have been raised?")
    st.caption("The other tabs score the whole period at once. Here the same detector is run "
               "again at the end of every day, seeing only the transactions up to that day, "
               "the way a fraud team would run it. No labels are used.")
    if st.toggle("Run the day-by-day replay (about 15 seconds)", key="run_replay"):
        timeline, first_alert = replay_view(world.accounts, world.transactions, data_key, threshold)
        st.plotly_chart(graph.timeline_figure(timeline), width="stretch")
        table_view(timeline.assign(as_of=timeline["as_of"].dt.strftime("%d %b %H:%M")))
        lead = ring_lead(members, world.transactions, first_alert)
        st.markdown("#### How much cash-out was still ahead when each ring was raised")
        if lead.empty:
            st.info("No rings at this threshold.")
        else:
            total, ahead = lead["exit_total"].sum(), lead["exit_after_alert"].sum()
            t1, t2, t3 = st.columns(3)
            t1.metric("Rings raised", f"{len(lead)}")
            t2.metric("Cash and crypto exits by these rings", rs(total))
            t3.metric("Of that, after the ring was raised",
                      f"{ahead / total:.0%}" if total > 0 else "no exits",
                      help="Exits that happened after the day the ring's second account was "
                           "flagged: money a hold request could still have reached.")
            shown = lead.assign(
                first_alert=(lead["first_alert"] - pd.Timedelta(seconds=1)).dt.strftime("end of %d %b"),
                exit_total=lead["exit_total"].map(rs),
                exit_after_alert=lead["exit_after_alert"].map(rs),
                share_still_ahead=lead["share_still_ahead"].map(
                    lambda v: "no exits" if pd.isna(v) else f"{v:.0%}"))
            st.dataframe(shown, width="stretch", hide_index=True, column_config={
                "cluster_id": "Ring", "first_alert": "Raised on",
                "exit_total": "Total exits", "exit_after_alert": "Exits after it was raised",
                "share_still_ahead": "Share still ahead"})
            st.caption("A ring counts as raised at the end of the day its second account is "
                       "flagged. This is an upper bound on what could be stopped: it assumes "
                       "the alert is acted on at once, and on simulated data it depends on how "
                       "fast we made the simulated rings cash out, which is our assumption. "
                       "Early days have little history, so some accounts flagged then drop "
                       "back below the threshold later.")
    else:
        st.info("Switch the toggle on to replay the period. It re-runs the detector once per day.")

# --------------------------------------------------------------------------- #
# Evaluation (ground truth only)
# --------------------------------------------------------------------------- #
with tab_eval:
    st.subheader("Evaluation against ground truth")
    if uploaded:
        st.info("Uploaded data has no ground truth, so there is nothing to grade here. "
                "How the detector performs is measured on the simulated worlds: switch Data "
                "to 'Simulated world' and turn on 'Reveal ground truth'.")
    elif not reveal:
        st.info("Ground truth is hidden. Switch on 'Reveal ground truth' in the sidebar to "
                "see how the detector performs. Until then, nothing on this page is derived "
                "from labels.")
    else:
        ev = evaluation_view(scenario, seed, threshold, with_ml)
        m = ev["metrics"]
        st.markdown(f"**Scenario `{scenario}`, seed {seed}.** `standard` is the tuning scenario; "
                    "`hard` and `shifted` were never used to choose scoring values, but two changes "
                    "(harder data, one feature) were made after seeing them: see the README. "
                    "ML baselines are trained on standard seeds 1-5. One seed is a single "
                    "sample, not a reportable result: see the README for 5-seed mean and spread.")
        for n in ev["notes"]:
            st.info(n)
        k = st.columns(6)
        k[0].metric("Precision", f"{m['precision']:.3f}")
        k[1].metric("Recall", f"{m['recall']:.3f}")
        k[2].metric("F1", f"{m['f1']:.3f}")
        k[3].metric("PR-AUC", f"{m['pr_auc']:.3f}")
        k[4].metric("Money recall", f"{m['value_recall']:.3f}",
                    help="Money-weighted recall: share of illicit rupees that touch at least one flagged account.")
        k[5].metric("Rings caught", f"{m['rings_caught']} / {m['rings_total']}")
        st.caption(f"Alerts {m['n_flagged']} (true positives {m['tp']}, false alarms {m['fp']}, "
                   f"missed {m['fn']}). A ring counts as caught when at least half of its "
                   "members are flagged.")

        st.markdown("#### Scorecard vs baselines at the same alert count")
        st.caption(f"Every method gets the same budget of {m['n_flagged']} alerts (its top-scored "
                   "accounts). The trained models are more accurate on this data but need labelled "
                   "fraud cases; the scorecard needs none and explains every point.")
        rows = {"scorecard": m, **ev["methods"]}
        rows = {graph.METHOD_LABELS[key]: v for key, v in rows.items() if key in graph.METHOD_LABELS}
        cmp = pd.DataFrame({name: {"Precision": v["precision"], "Recall": v["recall"],
                                   "PR-AUC": v["pr_auc"]} for name, v in rows.items()}).T
        st.plotly_chart(graph.methods_figure(cmp), width="stretch")
        table_view(cmp.round(3).rename_axis("method").reset_index())

        st.markdown("#### Precision and recall against the threshold")
        sweep = ev["sweep"]
        st.plotly_chart(graph.sweep_figure(sweep, threshold), width="stretch")
        table_view(sweep.round(3))

        a, b = st.columns(2)
        with a:
            st.markdown("#### Recall by ring kind")
            rk = pd.Series(m["recall_by_ring_kind"], dtype=float)
            if rk.empty:
                st.write("No mules in this world.")
            else:
                st.plotly_chart(graph.hbar_figure(rk, "Recall (share of mules flagged)", x_max=1.15),
                                width="stretch")
                table_view(rk.rename("recall").rename_axis("ring_kind").reset_index())
        with b:
            st.markdown("#### False alarms by role")
            fp = pd.Series(m["fp_by_role"], dtype=float)
            if fp.empty or fp.sum() == 0:
                st.write("No false alarms at this threshold.")
            else:
                st.plotly_chart(graph.hbar_figure(fp, "Honest accounts flagged", fmt=".0f"),
                                width="stretch")
                table_view(fp.rename("false_alarms").rename_axis("role").reset_index())

        st.markdown("#### Missed mules")
        missed = m["missed"]
        if missed.empty:
            st.write("No mules were missed at this threshold.")
        else:
            cols = [c for c in ["score", "role", "ring_kind", "ring_id", "reason_codes",
                                "quick_out_share_24h", "quick_out_share_72h", "pass_through", "taint",
                                "account_age_days", "exit_share"] if c in missed.columns]
            st.caption("True mules that scored below the threshold, with the values the "
                       "scorecard saw.")
            st.dataframe(missed[cols].rename_axis("account").reset_index().round(2),
                         width="stretch", hide_index=True,
                         column_config={
                             "account": "Account", "score": "Score", "role": "True role",
                             "ring_kind": "Ring kind (truth)", "ring_id": "True ring",
                             "reason_codes": "Signals",
                             "quick_out_share_24h": "Out within 24 h",
                             "quick_out_share_72h": "Out within 72 h",
                             "pass_through": "Sent on / received",
                             "taint": "Linked to reports", "account_age_days": "Account age (days)",
                             "exit_share": "Cash or crypto share",
                         })

# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
with tab_data:
    st.subheader("Data (your upload)" if uploaded else "Data (all synthetic)")
    d1, d2, d3 = st.columns(3)
    d1.metric("Accounts", f"{len(world.accounts):,}")
    d2.metric("Transactions", f"{len(world.transactions):,}")
    d3.metric("Reported payments", f"{int(world.transactions['reported'].sum()):,}")
    shares = world.transactions.groupby("channel")["amount"].agg(["size", "sum"])
    shares = pd.DataFrame({"channel": shares.index, "transactions": shares["size"].values,
                           "share of transactions": (shares["size"] / shares["size"].sum()).round(3).values,
                           "share of rupees": (shares["sum"] / shares["sum"].sum()).round(3).values})
    st.markdown("**Channel shares**")
    st.dataframe(shares, width="stretch", hide_index=True)

    st.markdown("**Accounts**")
    banks = st.multiselect("Bank", sorted(world.accounts["bank"].unique()), key="acc_bank")
    acc = world.accounts if not banks else world.accounts[world.accounts["bank"].isin(banks)]
    st.dataframe(acc.head(200), width="stretch", hide_index=True)

    st.markdown("**Transactions**")
    chans = st.multiselect("Channel", sorted(world.transactions["channel"].unique()), key="tx_chan")
    tx = world.transactions if not chans else world.transactions[world.transactions["channel"].isin(chans)]
    st.dataframe(tx.head(200), width="stretch", hide_index=True)
    st.caption("Previews show the first 200 rows.")

    out = scored.join(bank_of).rename_axis("account_id").reset_index()
    st.download_button("Download scored accounts (CSV)", out.to_csv(index=False).encode(),
                       file_name=f"muleguard_scored_{file_tag}.csv", mime="text/csv")
    st.download_button("Download transactions (CSV)", world.transactions.to_csv(index=False).encode(),
                       file_name=f"muleguard_transactions_{file_tag}.csv", mime="text/csv")

    st.markdown("**The scorecard**")
    st.caption("Points are summed (capped at 100); reductions then multiply the total. "
               "Every ramp value is a design assumption tuned on standard seeds 1-5.")
    card = signal_table()
    card["ramp_from"] = card["ramp_from"].astype(str)   # mixed numbers/text break Arrow
    card["ramp_to"] = card["ramp_to"].astype(str)
    st.dataframe(card, width="stretch", hide_index=True)
