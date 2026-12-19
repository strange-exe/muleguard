"""Tests for the experiment functions behind the README tables and for the CLI.

The main check ties the code to the committed results: one world (standard, seed 101)
is recomputed and compared with its rows in docs/results/v3_revised_scorecard/. If
the generator, a feature or a scoring value changes, this fails until the benchmark
is rerun and the documents are updated.
"""

from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from muleguard.__main__ import main
from muleguard.config import get_config
from muleguard.evaluate import (
    ablation,
    ablation_over_seeds,
    benchmark,
    hard_decomposition,
    hard_factors,
    report_rate_sweep,
)
from muleguard.features import compute_features
from muleguard.generator import generate_world
from muleguard.scoring import REDUCTION_CODES, SIGNAL_CODES

RESULTS = Path(__file__).resolve().parents[1] / "docs" / "results" / "v3_revised_scorecard"
METRICS = ["precision", "recall", "f1", "pr_auc", "value_recall", "rings_caught_share"]
LABEL_FREE = ["scorecard", "scorecard_no_M3", "busiest", "passthrough_rule"]
TRAINED = ["logreg", "gbm"]


@pytest.fixture(scope="module")
def runs_101() -> pd.DataFrame:
    _table, runs = benchmark(scenarios=("standard",), seeds=(101,), return_runs=True)
    return runs.set_index("method")


@pytest.fixture(scope="module")
def committed_101() -> pd.DataFrame:
    df = pd.read_csv(RESULTS / "benchmark_runs.csv")
    return df[(df["scenario"] == "standard") & (df["seed"] == 101)].set_index("method")


@pytest.mark.slow
def test_benchmark_reproduces_committed_results_for_one_world(runs_101, committed_101):
    assert set(runs_101.index) == set(committed_101.index) == set(LABEL_FREE + TRAINED)
    for method in LABEL_FREE:
        assert runs_101.loc[method, "n_flagged"] == committed_101.loc[method, "n_flagged"], method
        for k in METRICS:
            assert runs_101.loc[method, k] == pytest.approx(committed_101.loc[method, k],
                                                            abs=1e-9), (method, k)
    # Trained models may differ in the last digits between library builds.
    for method in TRAINED:
        for k in ("precision", "recall", "pr_auc"):
            assert runs_101.loc[method, k] == pytest.approx(committed_101.loc[method, k],
                                                            abs=0.02), (method, k)


@pytest.mark.slow
def test_every_baseline_gets_the_scorecard_alert_count(runs_101):
    n = runs_101.loc["scorecard", "n_flagged"]
    for method in ["busiest", "passthrough_rule", *TRAINED]:
        assert runs_101.loc[method, "n_flagged"] == n, method
    # The no-M3 row is the scorecard at its own count, and drops a reduction,
    # so it can only flag the same accounts or more.
    assert runs_101.loc["scorecard_no_M3", "n_flagged"] >= n


def test_ablation_has_one_row_per_component_and_consistent_deltas():
    w = generate_world("standard", 101)
    df = ablation(compute_features(w.accounts, w.transactions), w.labels).set_index("disabled")
    assert list(df.index) == ["(none)", *SIGNAL_CODES, *REDUCTION_CODES]
    assert (df.loc["(none)", ["d_precision", "d_recall", "d_f1", "d_pr_auc"]] == 0).all()
    for k in ("precision", "recall"):
        assert (df[f"d_{k}"] == df[k] - df.loc["(none)", k]).all()
    # Switching a signal off can only remove alerts; a reduction, only add them.
    assert (df.loc[SIGNAL_CODES, "d_n_flagged"] <= 0).all()
    assert (df.loc[REDUCTION_CODES, "d_n_flagged"] >= 0).all()
    assert df.loc["R1", "d_recall"] < 0


def test_report_rate_sweep_at_the_standard_rate_matches_the_benchmark(committed_101):
    rate = get_config("standard").report_rate
    row = report_rate_sweep(rates=(rate,), seeds=(101,)).iloc[0]
    assert row["report_rate"] == rate and row["n_seeds"] == 1
    for k in ("precision", "recall", "pr_auc", "value_recall"):
        assert row[f"{k}_mean"] == pytest.approx(committed_101.loc["scorecard", k], abs=1e-9)


def test_hard_factors_turn_the_standard_config_into_the_hard_one():
    std, hard = get_config("standard"), get_config("hard")
    factors = hard_factors()
    assert {"ring_kinds", "report_rate"} <= set(factors)
    rebuilt = replace(std, **factors)
    assert all(getattr(rebuilt, k) == getattr(hard, k) for k in std.__dataclass_fields__)
    committed = pd.read_csv(RESULTS / "hard_decomposition.csv")["variant"]
    assert list(committed) == ["standard", *[f"only {k}" for k in factors], "all hard factors"]


def test_cli_run_prints_metrics_and_saves_csvs(tmp_path, capsys):
    main(["run", "--scenario", "standard", "--seed", "42", "--no-ml", "--out", str(tmp_path)])
    out = capsys.readouterr().out
    assert "SIMULATED" in out and "flagged 108: TP 102  FP 6  FN 4" in out
    for name in ("scored.csv", "rings.csv", "threshold_sweep.csv"):
        assert (tmp_path / name).stat().st_size > 0
    assert not {"is_mule", "role", "ring_id"} & set(pd.read_csv(tmp_path / "scored.csv").columns)


def test_ablation_over_seeds_averages_single_world_tables():
    one = ablation_over_seeds("standard", (101,))
    assert list(one["disabled"]) == ["(none)", *SIGNAL_CODES, *REDUCTION_CODES]
    assert one.loc[0, "d_recall"] == 0 and one.loc[0, "d_precision"] == 0


def test_hard_decomposition_brackets_standard_and_hard():
    """Row 0 is plain standard, the last row is the full hard config; both must
    match the committed benchmark for seed 101."""
    table = hard_decomposition(seeds=(101,))
    assert table.loc[0, "variant"] == "standard" and table.loc[0, "d_recall"] == 0
    assert table["variant"].iloc[-1] == "all hard factors"
    assert len(table) == len(hard_factors()) + 2
    committed = pd.read_csv(RESULTS / "benchmark_runs.csv")
    committed = committed[(committed["seed"] == 101) & (committed["method"] == "scorecard")]
    for row, scenario in ((table.iloc[0], "standard"), (table.iloc[-1], "hard")):
        ref = committed[committed["scenario"] == scenario].iloc[0]
        assert row["recall_mean"] == pytest.approx(ref["recall"], abs=1e-9)
        assert row["precision_mean"] == pytest.approx(ref["precision"], abs=1e-9)


def test_cli_benchmark_and_analyze_save_their_tables(tmp_path, monkeypatch, capsys):
    """Wiring only: the experiment functions are replaced by stubs so this is fast."""
    import muleguard.__main__ as cli
    table = pd.DataFrame({"x": [1.0]})
    monkeypatch.setattr(cli.ev, "benchmark", lambda **kw: (table, table))
    monkeypatch.setattr(cli.ev, "ablation_over_seeds", lambda *a, **kw: table)
    monkeypatch.setattr(cli.ev, "report_rate_sweep", lambda **kw: table)
    monkeypatch.setattr(cli.ev, "hard_decomposition", lambda **kw: table)
    main(["benchmark", "--seeds", "1", "--no-ml", "--out", str(tmp_path)])
    main(["analyze", "--seeds", "1", "--out", str(tmp_path)])
    saved = {p.name for p in tmp_path.iterdir()}
    assert {"benchmark.csv", "benchmark_runs.csv", "ablation.csv",
            "report_rate_sweep.csv", "hard_decomposition.csv"} <= saved
    assert "hard scenario, one factor at a time" in capsys.readouterr().out
