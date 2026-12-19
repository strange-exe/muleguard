"""Command line: python -m muleguard {run, benchmark, analyze} [options].

    python -m muleguard run --scenario standard --seed 42 [--threshold 50] [--out DIR]
    python -m muleguard benchmark [--seeds 5] [--no-ml] [--out DIR]
    python -m muleguard analyze [--seeds 5] [--out DIR]

Reported seeds are 101, 102, ... (never the tuning/training seeds 1-5).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from . import evaluate as ev
from .pipeline import run
from .scoring import DEFAULT_THRESHOLD
from .storage import save_world


def _pct(x: float) -> str:
    return f"{x:6.1%}"


def _print_table(df: pd.DataFrame, title: str) -> None:
    print(f"\n== {title} ==")
    with pd.option_context("display.width", 200, "display.max_columns", 50,
                           "display.float_format", "{:.3f}".format):
        print(df.to_string(index=False))


def _save(df: pd.DataFrame, out: Path | None, name: str) -> None:
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        df.to_csv(out / name, index=False)


def cmd_run(args: argparse.Namespace) -> None:
    t = time.perf_counter()
    res = run(args.scenario, args.seed, args.threshold, with_ml=not args.no_ml)
    m = res["metrics"]
    print(f"MuleGuard on SIMULATED data: scenario={args.scenario} seed={args.seed} "
          f"threshold={args.threshold:g}")
    print(f"accounts {m['n_accounts']}, transactions {len(res['world'].transactions)}, "
          f"true mules {m['n_mules']}")
    print(f"flagged {m['n_flagged']}: TP {m['tp']}  FP {m['fp']}  FN {m['fn']}  TN {m['tn']}")
    print(f"precision {_pct(m['precision'])}  recall {_pct(m['recall'])}  F1 {_pct(m['f1'])}  "
          f"PR-AUC {m['pr_auc']:.3f}  value recall {_pct(m['value_recall'])}")
    print(f"rings caught {m['rings_caught']}/{m['rings_total']} (>= half of members flagged); "
          f"suspected rings found {m['n_clusters']}, mean purity {m['mean_cluster_purity']:.2f}, "
          f"mixed {m['n_mixed_clusters']}, bridges {m['n_bridges']} "
          f"({m['bridges_that_are_mules']} are mules)")
    print(f"false positives by role: {m['fp_by_role'] or 'none'}")
    print(f"recall by ring kind: {m['recall_by_ring_kind']}")
    rows = [{"method": "scorecard", **{k: m[k] for k in
             ("n_flagged", "precision", "recall", "f1", "pr_auc", "value_recall")}}]
    for name, b in res["baseline_metrics"].items():
        rows.append({"method": name, **{k: b[k] for k in
                     ("n_flagged", "precision", "recall", "f1", "pr_auc", "value_recall")}})
    _print_table(pd.DataFrame(rows), "methods at the scorecard's alert count (scorecard_no_M3 at its own)")
    for note in res["notes"]:
        print("note:", note)
    top = res["scored"].sort_values("score", ascending=False).head(5)
    print("\n== top 5 alerts ==")
    for acct, row in top.iterrows():
        print(f"{acct}  {row['score']:5.1f}  {row['reasons']}")
    if args.out:
        out = Path(args.out)
        save_world(res["world"], out)
        res["scored"].join(res["features"]).reset_index().to_csv(out / "scored.csv", index=False)
        rings = res["ring_members"].merge(res["ring_summary"], on="cluster_id", how="left")
        rings.to_csv(out / "rings.csv", index=False)
        _save(res["sweep"], out, "threshold_sweep.csv")
        print(f"\nsaved CSVs to {out}/")
    print(f"\n(done in {time.perf_counter() - t:.1f} s)")


def cmd_benchmark(args: argparse.Namespace) -> None:
    seeds = tuple(range(101, 101 + args.seeds))
    table, runs = ev.benchmark(seeds=seeds, threshold=args.threshold,
                               with_ml=not args.no_ml, return_runs=True)
    _print_table(table, f"benchmark, mean and std over seeds {seeds}")
    out = Path(args.out) if args.out else None
    _save(table, out, "benchmark.csv")
    _save(runs, out, "benchmark_runs.csv")


def cmd_analyze(args: argparse.Namespace) -> None:
    seeds = tuple(range(101, 101 + args.seeds))
    out = Path(args.out) if args.out else None
    abl = ev.ablation_over_seeds("standard", seeds, args.threshold)
    _print_table(abl, f"ablation on standard (mean over seeds {seeds})")
    _save(abl, out, "ablation.csv")
    rr = ev.report_rate_sweep(seeds=seeds, threshold=args.threshold)
    _print_table(rr, "report-rate sweep on standard")
    _save(rr, out, "report_rate_sweep.csv")
    hd = ev.hard_decomposition(seeds=seeds, threshold=args.threshold)
    _print_table(hd, "hard scenario, one factor at a time")
    _save(hd, out, "hard_decomposition.csv")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m muleguard", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser("run", help="detect and evaluate one world")
    r.add_argument("--scenario", default="standard", choices=["standard", "hard", "shifted"])
    r.add_argument("--seed", type=int, default=42)
    r.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    r.add_argument("--out", default=None, help="folder for CSV output")
    r.add_argument("--no-ml", action="store_true", help="skip logreg/GBM baselines")
    r.set_defaults(func=cmd_run)

    b = sub.add_parser("benchmark", help="all methods x scenarios over several seeds")
    b.add_argument("--seeds", type=int, default=5, help="number of seeds, starting at 101")
    b.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    b.add_argument("--out", default=None)
    b.add_argument("--no-ml", action="store_true")
    b.set_defaults(func=cmd_benchmark)

    a = sub.add_parser("analyze", help="ablation, report-rate sweep, hard decomposition")
    a.add_argument("--seeds", type=int, default=5)
    a.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    a.add_argument("--out", default=None)
    a.set_defaults(func=cmd_analyze)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
