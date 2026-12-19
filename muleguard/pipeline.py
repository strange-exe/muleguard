"""One call that runs the whole detector and its evaluation on one synthetic world.

Order matters and mirrors a real deployment: generate (stands in for the banks'
data) -> features -> score -> rings, all without labels; only then evaluate
against ground truth. The dashboard calls `run` and caches the result.
"""

from __future__ import annotations

import time

from .evaluate import (
    TRAIN_SCENARIO,
    TRAIN_SEEDS,
    compare_methods,
    evaluate,
    find_rings,
    threshold_sweep,
)
from .features import compute_features
from .generator import generate_world
from .scoring import DEFAULT_THRESHOLD, score_accounts


def run(scenario: str = "standard", seed: int = 42,
        threshold: float = DEFAULT_THRESHOLD, with_ml: bool = True) -> dict:
    """Generate, detect and evaluate one world.

    Returns a dict with: world, features, scored, ring_members, ring_summary,
    metrics (scorecard), baseline_metrics ({method: metrics} at the scorecard's
    alert count), sweep (threshold sweep), timings (seconds per stage), notes.

    `with_ml=False` skips the logistic-regression and gradient-boosting
    baselines. With `with_ml=True` they are trained once per process on
    standard seeds 1-5 (a few seconds the first time) and skipped, with a note,
    if this world is one of their training worlds.
    """
    timings: dict[str, float] = {}
    notes: list[str] = []

    t = time.perf_counter()
    world = generate_world(scenario, seed)
    timings["generate"] = time.perf_counter() - t

    t = time.perf_counter()
    features = compute_features(world.accounts, world.transactions)
    timings["features"] = time.perf_counter() - t

    t = time.perf_counter()
    scored = score_accounts(features)
    timings["score"] = time.perf_counter() - t

    t = time.perf_counter()
    members, summary = find_rings(scored, world.transactions, threshold,
                                  accounts=world.accounts)
    timings["rings"] = time.perf_counter() - t

    # ---- everything below reads labels (examiner side) ----
    t = time.perf_counter()
    metrics = evaluate(scored, world.labels, world.transactions, world.txn_labels,
                       threshold, features=features, rings=(members, summary))
    if with_ml and scenario == TRAIN_SCENARIO and seed in TRAIN_SEEDS:
        with_ml = False
        notes.append(f"ML baselines skipped: {scenario} seed {seed} is one of their "
                     "training worlds")
    baselines = compare_methods(world, features, scored, threshold, with_ml=with_ml)
    baselines.pop("scorecard")
    sweep = threshold_sweep(scored, world.labels)
    timings["evaluate"] = time.perf_counter() - t

    return {
        "world": world, "features": features, "scored": scored,
        "ring_members": members, "ring_summary": summary,
        "metrics": metrics, "baseline_metrics": baselines, "sweep": sweep,
        "threshold": threshold, "timings": timings, "notes": notes,
    }
