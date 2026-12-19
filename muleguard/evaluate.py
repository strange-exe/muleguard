"""Ring clustering, evaluation metrics, baselines and experiments.

Two halves, kept apart on purpose:

* `find_rings` is part of the DETECTOR. It reads scores and transactions only,
  never labels, so it could run inside a bank.
* Everything else here is the EXAMINER. It compares detector output with the
  ground-truth tables (`labels`, `txn_labels`) that only the simulator knows.

Fair-comparison rule for baselines: every baseline produces a continuous score,
and is judged at the SAME number of alerts as the scorecard (its top-n accounts,
n = number of accounts the scorecard flags). An analyst team has a fixed review
budget, so "which n accounts would you show me?" is the fair question.

Data-split rule: ramp values were tuned on `standard` seeds 1-5, the ML
baselines are trained on the same seeds, and everything reported uses other
seeds (42 and 101-105) or the held-out scenarios `hard` and `shifted`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from functools import lru_cache
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from .config import get_config
from .features import FEATURE_COLUMNS, compute_features
from .generator import World, generate_world
from .scoring import DEFAULT_THRESHOLD, REDUCTION_CODES, SIGNAL_CODES, score_accounts

TRAIN_SCENARIO = "standard"
TRAIN_SEEDS = (1, 2, 3, 4, 5)            # tuning + ML training seeds
REPORT_SEEDS = (101, 102, 103, 104, 105)  # seeds for every reported mean/std

# Ring clustering parameters (detector side; label-free).
BRIDGE_WINDOW_H = 72.0          # bridge must pass money on within this many hours
BRIDGE_MIN_FORWARD = 0.5        # ... and forward at least this share of what it got
HUB_MAX_COUNTERPARTIES = 50     # accounts with more counterparties never act as bridges

# Activity floor for the single-rule baseline (rupees received in the window).
RULE_MIN_INFLOW = 5_000.0

# Ring "caught" rule (stated in README): at least this share of members flagged.
RING_CAUGHT_SHARE = 0.5


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _flag_mask(scored: pd.DataFrame, threshold: float,
               flagged: pd.Series | None) -> pd.Series:
    """Boolean alert mask indexed like `scored`."""
    if flagged is not None:
        return flagged.reindex(scored.index, fill_value=False).astype(bool)
    return scored["score"] >= threshold


def top_k_mask(score: pd.Series, k: int) -> pd.Series:
    """Flag the k highest scores. Ties are broken by account id so results are
    deterministic (rank 'first' after a stable sort)."""
    order = score.sort_index().sort_values(ascending=False, kind="stable")
    mask = pd.Series(False, index=score.index)
    mask.loc[order.index[:max(int(k), 0)]] = True
    return mask


def _internal(transactions: pd.DataFrame, ids: pd.Index) -> pd.DataFrame:
    """Account-to-account transfers (both ends are known accounts)."""
    tx = transactions
    return tx[tx["src"].isin(ids) & tx["dst"].isin(ids) & (tx["src"] != tx["dst"])]


# --------------------------------------------------------------------------- #
# Ring clustering (detector side: NO labels)
# --------------------------------------------------------------------------- #
def _bridge_links(tx_int: pd.DataFrame, flagged: set[str],
                  counterparties: pd.Series) -> list[tuple[str, str, str]]:
    """(A, B, C) triples where unflagged B received from flagged A and, within
    BRIDGE_WINDOW_H after that, paid flagged C (C != A); B must have passed on at
    least BRIDGE_MIN_FORWARD of what it got from flagged accounts in such
    windows, and must not be a hub (shop, payroll) with many counterparties."""
    ins = tx_int[tx_int["src"].isin(flagged) & ~tx_int["dst"].isin(flagged)]
    outs = tx_int[~tx_int["src"].isin(flagged) & tx_int["dst"].isin(flagged)]
    candidates = set(ins["dst"]) & set(outs["src"])
    window = pd.Timedelta(hours=BRIDGE_WINDOW_H)
    triples: list[tuple[str, str, str]] = []
    for b in sorted(candidates):
        if counterparties.get(b, 0) > HUB_MAX_COUNTERPARTIES:
            continue
        b_in = ins[ins["dst"] == b]
        b_out = outs[outs["src"] == b]
        pairs: set[tuple[str, str]] = set()
        forwarded_ids: set[str] = set()
        for _, i in b_in.iterrows():
            ok = b_out[(b_out["timestamp"] >= i["timestamp"])
                       & (b_out["timestamp"] <= i["timestamp"] + window)
                       & (b_out["dst"] != i["src"])]
            for _, o in ok.iterrows():
                pairs.add((i["src"], o["dst"]))
                forwarded_ids.add(o["txn_id"])
        received = b_in["amount"].sum()
        forwarded = b_out[b_out["txn_id"].isin(forwarded_ids)]["amount"].sum()
        if received > 0 and forwarded / received >= BRIDGE_MIN_FORWARD:
            triples += [(a, b, c) for a, c in sorted(pairs)]
    return triples


def find_rings(
    scored: pd.DataFrame,
    transactions: pd.DataFrame,
    threshold: float = DEFAULT_THRESHOLD,
    accounts: pd.DataFrame | None = None,
    flagged: pd.Series | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Group flagged accounts into suspected rings. Reads no labels.

    Graph: nodes are flagged accounts; an edge joins two flagged accounts that
    transacted directly, or that are linked through ONE unflagged bridge account
    (see `_bridge_links`). A suspected ring is a connected component with at least
    two flagged accounts; a flagged account with no flagged neighbour is a lone
    alert, not a ring.

    Returns
    -------
    members: account_id, cluster_id, is_bridge (bridges are listed as members of
        the ring they join, so an analyst can review them as possible missed mules).
    summary: cluster_id, n_accounts (flagged members, bridges excluded), n_bridges,
        banks (number of distinct banks; needs `accounts`), bank_list,
        money_moved (rupees transferred between ring members, bridges included),
        exit_amount (ATM + crypto out of ring members), first_seen, last_seen
        (first and last transaction touching a member).
    """
    ids = pd.Index(scored.index.astype(str))
    # Same id type as compute_features uses, or numeric ids would match nothing.
    transactions = transactions.assign(src=transactions["src"].astype(str),
                                       dst=transactions["dst"].astype(str))
    flag = _flag_mask(scored, threshold, flagged)
    flagged_set = set(flag[flag].index.astype(str))
    tx_int = _internal(transactions, ids)

    # Counterparties of every account (internal and external, both directions).
    both = pd.concat([
        pd.DataFrame({"acct": transactions["src"], "cp": transactions["dst"]}),
        pd.DataFrame({"acct": transactions["dst"], "cp": transactions["src"]}),
    ])
    counterparties = both.groupby("acct")["cp"].nunique()

    g = nx.Graph()
    g.add_nodes_from(sorted(flagged_set))
    direct = tx_int[tx_int["src"].isin(flagged_set) & tx_int["dst"].isin(flagged_set)]
    g.add_edges_from(zip(direct["src"], direct["dst"], strict=True))
    bridges_of: dict[frozenset, set[str]] = {}
    for a, b, c in _bridge_links(tx_int, flagged_set, counterparties):
        g.add_edge(a, c)
        bridges_of.setdefault(frozenset((a, c)), set()).add(b)

    comps = [sorted(c) for c in nx.connected_components(g) if len(c) >= 2]
    comps.sort(key=lambda c: (-len(c), c[0]))
    rows: list[tuple[str, int, bool]] = []
    for cid, comp in enumerate(comps):
        comp_set = set(comp)
        bridges: set[str] = set()
        for pair, bs in bridges_of.items():
            if pair <= comp_set:
                bridges |= bs
        rows += [(a, cid, False) for a in comp]
        rows += [(b, cid, True) for b in sorted(bridges - comp_set)]
    members = pd.DataFrame(rows, columns=["account_id", "cluster_id", "is_bridge"])
    # A bridge can serve more than one ring, so it may appear once per ring.
    members = members.drop_duplicates(["account_id", "cluster_id"]).reset_index(drop=True)
    members["account_id"] = members["account_id"].astype("str")
    members["cluster_id"] = members["cluster_id"].astype("int64")
    members["is_bridge"] = members["is_bridge"].astype(bool)
    return members, _ring_summary(members, transactions, accounts)


def _ring_summary(members: pd.DataFrame, transactions: pd.DataFrame,
                  accounts: pd.DataFrame | None) -> pd.DataFrame:
    cols = ["cluster_id", "n_accounts", "n_bridges", "banks", "bank_list",
            "money_moved", "exit_amount", "first_seen", "last_seen"]
    if members.empty:
        return pd.DataFrame(columns=cols)
    bank_of = (accounts.set_index("account_id")["bank"] if accounts is not None
               else pd.Series(dtype="str"))
    tx = transactions
    rows = []
    for cid, grp in members.groupby("cluster_id"):
        accts = set(grp["account_id"])
        inside = tx[tx["src"].isin(accts) & tx["dst"].isin(accts)]
        exits = tx[tx["src"].isin(accts) & tx["channel"].isin(["ATM", "CRYPTO"])]
        touching = tx[tx["src"].isin(accts) | tx["dst"].isin(accts)]
        banks = sorted(bank_of.reindex(sorted(accts)).dropna().unique()) if len(bank_of) else []
        rows.append({
            "cluster_id": int(cid),
            "n_accounts": int((~grp["is_bridge"]).sum()),
            "n_bridges": int(grp["is_bridge"].sum()),
            "banks": len(banks),
            "bank_list": ", ".join(banks),
            "money_moved": round(float(inside["amount"].sum()), 2),
            "exit_amount": round(float(exits["amount"].sum()), 2),
            "first_seen": touching["timestamp"].min(),
            "last_seen": touching["timestamp"].max(),
        })
    return pd.DataFrame(rows, columns=cols)


# --------------------------------------------------------------------------- #
# Metrics (examiner side: reads labels)
# --------------------------------------------------------------------------- #
def _prf(flag: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    tp = int((flag & y).sum())
    p = tp / flag.sum() if flag.sum() else 0.0
    r = tp / y.sum() if y.sum() else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return float(p), float(r), float(f)


def value_recall(flag: pd.Series, transactions: pd.DataFrame,
                 txn_labels: pd.DataFrame) -> float:
    """Share of illicit rupees (per txn_labels) moved by transactions that touch at
    least one flagged account, as sender or receiver."""
    flagged = set(flag[flag].index)
    tx = transactions.merge(txn_labels[["txn_id", "is_illicit"]], on="txn_id", how="left")
    ill = tx[tx["is_illicit"].fillna(False).astype(bool)]
    total = ill["amount"].sum()
    if total <= 0:
        return 0.0
    touched = ill["src"].isin(flagged) | ill["dst"].isin(flagged)
    return float(ill.loc[touched, "amount"].sum() / total)


def ring_catch(flag: pd.Series, labels: pd.DataFrame) -> tuple[int, int]:
    """(rings_caught, rings_total). A true ring is CAUGHT when at least half of its
    member accounts (RING_CAUGHT_SHARE) are flagged."""
    lab = labels.set_index("account_id")
    mules = lab[lab["is_mule"]]
    share = flag.reindex(mules.index, fill_value=False).groupby(mules["ring_id"]).mean()
    return int((share >= RING_CAUGHT_SHARE).sum()), int(len(share))


def cluster_purity(members: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Per predicted cluster: how many flagged members are true mules, how many
    distinct true rings they come from (mixing), and whether bridges are mules."""
    cols = ["cluster_id", "n_accounts", "purity", "n_true_rings", "mixes_rings",
            "n_bridges", "bridges_are_mules"]
    if members.empty:
        return pd.DataFrame(columns=cols)
    m = members.merge(labels[["account_id", "is_mule", "ring_id"]], on="account_id", how="left")
    rows: list[dict[str, Any]] = []
    for cid, g in m.groupby("cluster_id"):
        core, br = g[~g["is_bridge"]], g[g["is_bridge"]]
        rings = core.loc[core["is_mule"], "ring_id"].nunique()
        rows.append({"cluster_id": int(cid), "n_accounts": len(core),
                     "purity": float(core["is_mule"].mean()), "n_true_rings": int(rings),
                     "mixes_rings": bool(rings > 1), "n_bridges": len(br),
                     "bridges_are_mules": int(br["is_mule"].sum())})
    return pd.DataFrame(rows, columns=cols)


def evaluate(
    scored: pd.DataFrame,
    labels: pd.DataFrame,
    transactions: pd.DataFrame,
    txn_labels: pd.DataFrame,
    threshold: float = DEFAULT_THRESHOLD,
    features: pd.DataFrame | None = None,
    flagged: pd.Series | None = None,
    rings: tuple[pd.DataFrame, pd.DataFrame] | None = None,
    with_rings: bool = True,
) -> dict:
    """Compare detector output with ground truth.

    `scored` needs a `score` column (any scale; higher = riskier). Alerts are
    `score >= threshold`, or the boolean `flagged` Series when given (used to
    judge baselines at the scorecard's alert count). PR-AUC (average precision)
    always uses the continuous score.

    Ring metrics: a true ring is CAUGHT when at least half of its members are
    flagged. Purity: for each predicted cluster (from `find_rings`, or `rings`
    if passed) the share of flagged members that are true mules, and whether it
    mixes accounts from several true rings.
    """
    lab = labels.set_index("account_id").reindex(scored.index)
    y = lab["is_mule"].fillna(False).to_numpy(dtype=bool)
    score = scored["score"].to_numpy(dtype=float)
    flag = _flag_mask(scored, threshold, flagged)
    f = flag.to_numpy()
    p, r, f1 = _prf(f, y)
    n_mules = int(y.sum())

    out: dict = {"n_accounts": len(scored), "n_mules": n_mules, "n_flagged": int(f.sum()),
                 "tp": int((f & y).sum()), "fp": int((f & ~y).sum()),
                 "fn": int((~f & y).sum()), "tn": int((~f & ~y).sum()),
                 "precision": p, "recall": r, "f1": f1,
                 "pr_auc": float(average_precision_score(y, score)) if n_mules else float("nan")}
    s = pd.Series(score, index=scored.index)
    for name, k in (("n_mules", n_mules), ("50", 50)):
        top = top_k_mask(s, k).to_numpy()
        out[f"precision_at_{name}"] = float((top & y).sum() / k) if k else 0.0
        out[f"recall_at_{name}"] = float((top & y).sum() / n_mules) if n_mules else 0.0
    out["value_recall"] = value_recall(flag, transactions, txn_labels)

    roles = lab["role"].astype(str)
    out["fp_by_role"] = roles[f & ~y].value_counts().sort_index().to_dict()
    mules = lab[y]
    out["recall_by_role"] = flag[y].groupby(mules["role"].astype(str)).mean().round(4).to_dict()
    out["recall_by_ring_kind"] = flag[y].groupby(mules["ring_kind"].astype(str)).mean() \
        .round(4).to_dict()
    out["rings_caught"], out["rings_total"] = ring_catch(flag, labels)

    if with_rings:
        members, _summary = rings if rings is not None else find_rings(
            scored, transactions, threshold, flagged=flagged)
        pur = cluster_purity(members, labels)
        out["n_clusters"] = len(pur)
        out["mean_cluster_purity"] = float(pur["purity"].mean()) if len(pur) else float("nan")
        out["n_mixed_clusters"] = int(pur["mixes_rings"].sum()) if len(pur) else 0
        out["n_bridges"] = int(pur["n_bridges"].sum()) if len(pur) else 0
        out["bridges_that_are_mules"] = int(pur["bridges_are_mules"].sum()) if len(pur) else 0
        out["cluster_purity"] = pur

    extra = features if features is not None else pd.DataFrame(index=scored.index)
    keep = [c for c in ["score", "band", "reason_codes"] if c in scored.columns]
    table = scored[keep].join(lab[["role", "ring_id", "ring_kind"]]).join(extra)
    out["missed"] = table[~f & y].sort_values("score", ascending=False)
    out["false_positives"] = table[f & ~y].sort_values("score", ascending=False)
    return out


def threshold_sweep(scored: pd.DataFrame, labels: pd.DataFrame,
                    thresholds=tuple(range(20, 95, 5))) -> pd.DataFrame:
    """Precision / recall / F1 / alert count at each threshold."""
    y = labels.set_index("account_id")["is_mule"].reindex(scored.index).fillna(False) \
        .to_numpy(dtype=bool)
    rows: list[dict[str, Any]] = []
    for t in thresholds:
        f = (scored["score"] >= t).to_numpy()
        p, r, f1 = _prf(f, y)
        rows.append({"threshold": float(t), "precision": p, "recall": r, "f1": f1,
                     "n_flagged": int(f.sum())})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Baselines: each returns a continuous score (higher = riskier) per account
# --------------------------------------------------------------------------- #
def baseline_busiest(features: pd.DataFrame) -> pd.Series:
    """Strawman: the accounts with the most transactions."""
    return (features["n_in"] + features["n_out"]).astype(float).rename("score")


def baseline_passthrough_rule(features: pd.DataFrame) -> pd.Series:
    """Single rule an analyst might write: share forwarded within 24 h times
    pass-through, zero for accounts that received under Rs 5,000."""
    s = features["fwd_share_24h"] * features["pass_through"].clip(upper=1.0)
    return (s * (features["total_in"] >= RULE_MIN_INFLOW)).astype(float).rename("score")


# Heavy-tailed columns are log-transformed for the logistic regression.
_LOG_COLS = ["total_in", "total_out", "n_in", "n_out", "n_in_sources", "n_out_dests",
             "avg_in_amount", "median_in_amount", "median_dwell_hours", "tainted_in_amount",
             "account_age_days", "active_days", "n_large_out_dests"]


def _ml_matrix(features: pd.DataFrame, for_linear: bool) -> np.ndarray:
    x = features[FEATURE_COLUMNS].astype(float).copy()
    if for_linear:
        x["median_dwell_hours"] = x["median_dwell_hours"].fillna(24 * 30)  # "never forwarded"
        x[_LOG_COLS] = np.log1p(x[_LOG_COLS].clip(lower=0))
    return x.to_numpy()


@lru_cache(maxsize=1)
def _training_data(scenario: str = TRAIN_SCENARIO,
                   seeds: tuple[int, ...] = TRAIN_SEEDS) -> tuple[pd.DataFrame, np.ndarray]:
    feats, ys = [], []
    for seed in seeds:
        w = generate_world(scenario, seed)
        f = compute_features(w.accounts, w.transactions)
        feats.append(f)
        ys.append(w.labels.set_index("account_id")["is_mule"].reindex(f.index).to_numpy(bool))
    return pd.concat(feats), np.concatenate(ys)


@lru_cache(maxsize=2)
def train_model(kind: str = "gbm"):
    """Train once per process on standard seeds 1-5 (TRAIN_SEEDS) and cache."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    x_df, y = _training_data()
    if kind == "gbm":
        model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1,
                                               random_state=0)
        model.fit(_ml_matrix(x_df, for_linear=False), y)
    elif kind == "logreg":
        model = make_pipeline(StandardScaler(),
                              LogisticRegression(max_iter=5000, class_weight="balanced"))
        model.fit(_ml_matrix(x_df, for_linear=True), y)
    else:
        raise ValueError(kind)
    return model


def _check_no_leak(world_key: tuple[str, int] | None) -> None:
    if world_key is not None and world_key[0] == TRAIN_SCENARIO and world_key[1] in TRAIN_SEEDS:
        raise ValueError(f"world {world_key} was used to train the ML baselines; "
                         "evaluate on other seeds")


def baseline_gbm(features: pd.DataFrame, world_key: tuple[str, int] | None = None) -> pd.Series:
    """Gradient boosting on all feature columns, trained on standard seeds 1-5."""
    _check_no_leak(world_key)
    p = train_model("gbm").predict_proba(_ml_matrix(features, for_linear=False))[:, 1]
    return pd.Series(100 * p, index=features.index, name="score")


def baseline_logreg(features: pd.DataFrame, world_key: tuple[str, int] | None = None) -> pd.Series:
    """Logistic regression (log-scaled, standardised features), same training data."""
    _check_no_leak(world_key)
    p = train_model("logreg").predict_proba(_ml_matrix(features, for_linear=True))[:, 1]
    return pd.Series(100 * p, index=features.index, name="score")


BASELINES: dict[str, Callable[..., pd.Series]] = {
    "busiest": baseline_busiest,
    "passthrough_rule": baseline_passthrough_rule,
    "logreg": baseline_logreg,
    "gbm": baseline_gbm,
}


def compare_methods(world: World, features: pd.DataFrame, scored: pd.DataFrame,
                    threshold: float = DEFAULT_THRESHOLD, with_ml: bool = True,
                    with_rings: bool = False) -> dict[str, dict]:
    """Metrics for the scorecard and every baseline on one world, each baseline
    judged at the scorecard's alert count (its top-n accounts)."""
    key = (world.scenario, world.seed)
    args = (world.labels, world.transactions, world.txn_labels)
    res = {"scorecard": evaluate(scored, *args, threshold=threshold, with_rings=with_rings)}
    n = res["scorecard"]["n_flagged"]
    # Same scorecard without the salary reduction M3, at its own threshold: shows what
    # the stated "bank can recognise salary credits" assumption is worth.
    no_m3 = score_accounts(features, disabled={"M3"})
    res["scorecard_no_M3"] = evaluate(no_m3, *args, threshold=threshold, with_rings=with_rings)
    for name, fn in BASELINES.items():
        if name in ("logreg", "gbm"):
            if not with_ml:
                continue
            s = fn(features, world_key=key)
        else:
            s = fn(features)
        frame = s.to_frame("score")
        res[name] = evaluate(frame, *args, flagged=top_k_mask(s, n), with_rings=with_rings)
    return res


# --------------------------------------------------------------------------- #
# Experiments
# --------------------------------------------------------------------------- #
_SUMMARY_METRICS = ("precision", "recall", "f1", "pr_auc", "value_recall", "rings_caught_share")


def _score_world(world: World) -> tuple[pd.DataFrame, pd.DataFrame]:
    f = compute_features(world.accounts, world.transactions)
    return f, score_accounts(f)


def _row(m: dict) -> dict:
    return {"n_flagged": m["n_flagged"], "precision": m["precision"], "recall": m["recall"],
            "f1": m["f1"], "pr_auc": m["pr_auc"], "value_recall": m["value_recall"],
            "rings_caught_share": m["rings_caught"] / m["rings_total"] if m["rings_total"] else 0.0}


def _mean_std(runs: pd.DataFrame, by: list[str], metrics=_SUMMARY_METRICS) -> pd.DataFrame:
    agg = runs.groupby(by, sort=False)[list(metrics)].agg(["mean", "std"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    agg.insert(0, "n_seeds", runs.groupby(by, sort=False).size())
    return agg.reset_index()


def benchmark(scenarios=("standard", "hard", "shifted"), seeds=REPORT_SEEDS,
              threshold: float = DEFAULT_THRESHOLD, with_ml: bool = True,
              return_runs: bool = False):
    """Every method x scenario: mean and std over `seeds` of precision, recall,
    F1, PR-AUC, value recall and share of rings caught. Baselines use the
    scorecard's alert count on each world."""
    runs = []
    for scen in scenarios:
        for seed in seeds:
            w = generate_world(scen, seed)
            f, sc = _score_world(w)
            for method, m in compare_methods(w, f, sc, threshold, with_ml).items():
                runs.append({"method": method, "scenario": scen, "seed": seed, **_row(m)})
    runs = pd.DataFrame(runs)
    table = _mean_std(runs, ["method", "scenario"], ("n_flagged",) + _SUMMARY_METRICS)
    return (table, runs) if return_runs else table


def ablation(features: pd.DataFrame, labels: pd.DataFrame,
             threshold: float = DEFAULT_THRESHOLD) -> pd.DataFrame:
    """Metric change when each signal or reduction is switched off (one at a time).
    Negative delta = the component was helping."""
    y = labels.set_index("account_id")["is_mule"].reindex(features.index).fillna(False) \
        .to_numpy(dtype=bool)

    def metrics(disabled: set[str]) -> dict:
        s = score_accounts(features, disabled=disabled)["score"].to_numpy()
        p, r, f1 = _prf(s >= threshold, y)
        return {"n_flagged": int((s >= threshold).sum()), "precision": p, "recall": r,
                "f1": f1, "pr_auc": float(average_precision_score(y, s))}

    full = metrics(set())
    rows = [{"disabled": "(none)", **full}]
    rows.extend({"disabled": code, **metrics({code})} for code in SIGNAL_CODES + REDUCTION_CODES)
    df = pd.DataFrame(rows)
    for k in ("precision", "recall", "f1", "pr_auc"):
        df[f"d_{k}"] = df[k] - full[k]
    df["d_n_flagged"] = df["n_flagged"] - full["n_flagged"]
    return df


def ablation_over_seeds(scenario: str = "standard", seeds=REPORT_SEEDS,
                        threshold: float = DEFAULT_THRESHOLD) -> pd.DataFrame:
    """`ablation` averaged over several worlds."""
    parts = []
    for seed in seeds:
        w = generate_world(scenario, seed)
        f = compute_features(w.accounts, w.transactions)
        parts.append(ablation(f, w.labels, threshold).assign(seed=seed))
    df = pd.concat(parts)
    return df.drop(columns="seed").groupby("disabled", sort=False).mean().reset_index()


def _metrics_for_config(cfg, seeds, threshold) -> list[dict]:
    out = []
    for seed in seeds:
        w = generate_world("standard", seed, config=cfg)
        _f, sc = _score_world(w)
        m = evaluate(sc, w.labels, w.transactions, w.txn_labels, threshold, with_rings=False)
        row = {"seed": seed, **_row(m)}
        row.update({f"recall_{k}": v for k, v in m["recall_by_ring_kind"].items()})
        out.append(row)
    return out


def report_rate_sweep(rates=(0.1, 0.2, 0.35, 0.5, 0.6), seeds=REPORT_SEEDS,
                      threshold: float = DEFAULT_THRESHOLD) -> pd.DataFrame:
    """Vary the (assumed) share of victims who report, on the standard scenario."""
    rows: list[dict[str, Any]] = []
    for rate in rates:
        cfg = replace(get_config("standard"), report_rate=rate)
        rows.extend({"report_rate": rate, **r} for r in _metrics_for_config(cfg, seeds, threshold))
    runs = pd.DataFrame(rows)
    return _mean_std(runs, ["report_rate"], ("precision", "recall", "pr_auc", "value_recall"))


def hard_factors() -> dict[str, dict]:
    """Every field that differs between the standard and hard configs."""
    std, hard = get_config("standard"), get_config("hard")
    return {k: getattr(hard, k) for k in std.__dataclass_fields__
            if getattr(std, k) != getattr(hard, k)}


def hard_decomposition(seeds=REPORT_SEEDS, threshold: float = DEFAULT_THRESHOLD) -> pd.DataFrame:
    """Start from `standard` and switch ONE hard-scenario factor at a time, then
    all of them, to see which factor costs the most recall."""
    factors = hard_factors()
    variants: dict[str, dict[str, Any]] = {"standard": {}}
    variants.update({f"only {k}": {k: v} for k, v in factors.items()})
    variants["all hard factors"] = dict(factors)
    rows: list[dict[str, Any]] = []
    for name, change in variants.items():
        base = get_config("standard")
        overrides: dict[str, Any] = {k: (dict(v) if isinstance(v, dict) else v) for k, v in change.items()}
        cfg = replace(base, **overrides)
        rows.extend({"variant": name, **r} for r in _metrics_for_config(cfg, seeds, threshold))
    runs = pd.DataFrame(rows)
    kind_cols = [c for c in runs.columns if c.startswith("recall_") and c != "recall"]
    table = _mean_std(runs, ["variant"], ("precision", "recall", "pr_auc", "value_recall"))
    kinds = runs.groupby("variant", sort=False)[kind_cols].mean().reset_index()
    table = table.merge(kinds, on="variant")
    table.insert(2, "d_recall", table["recall_mean"] - table.loc[0, "recall_mean"])
    return table
