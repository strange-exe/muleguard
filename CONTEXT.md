# CONTEXT: hand-over for a new chat

Paste or attach this file at the start of a new chat. It contains everything needed to
continue the project without the earlier conversation.

Snapshot taken: 19 December 2026, during the build. Submission closes **10:00 AM IST,
20 December**.

---

## 0. Read this first: where the files are

This file travels inside `muleguard-handover.zip`. Unzip it and work in the
`mule-detection/` folder. The zip holds the full project including its git history
(`.git`), the research notes and the review. It does **not** hold the virtual
environment; recreate it (section 3).

GitHub: https://github.com/strange-exe/muleguard (public, branch `main`). Everything in the zip is
committed and pushed. The third commit holds the scoring and evaluation **draft**, which
is unreviewed and has no tests of its own (section 10).

## 1. What the project is

- **Event:** HACKDAY 2.0, problem ID **FIN06**: cross-bank money-mule network detection.
- **Working name:** MuleGuard (Python package `muleguard`). Display name undecided.
- **Goal:** score every account for mule risk, explain each score with reason codes,
  group flagged accounts into rings, and measure how well it works against baselines.
- **User of the system:** a fraud analyst reviewing alerts at a bank or payments operator.
- **Data:** fully synthetic (required by the rules). Every simulation parameter is a
  design assumption and must be labelled as one, never presented as a real statistic.
- **Approach:** explainable rule-based scorecard, with a machine-learning model only as a
  comparison.
- **Context:** university hackathon, educational use (Graphic Era). The assistant should
  explain reasoning and trade-offs, not only hand over code.

## 2. What the user asked for

1. Analyse `PLAN.md` using domain knowledge and web research.
2. Rectify the mistakes found.
3. Implement the solution using sub-agents on different models (Opus for the hard core
   logic, Sonnet for research/dashboard, Haiku for boilerplate).
4. Charts and dashboard should follow the `dataviz` skill; research followed the
   `deep-research` skill.

## 3. Status when work was paused (19 December 2026, about 06:25 UTC)

| Item | State |
|---|---|
| Research (3 threads) and written review | Done: `docs/Mule detection plan review.md`, notes in `research_notes/` |
| Scaffolding: `requirements.txt`, `requirements-dev.txt`, `.gitignore`, `.streamlit/config.toml`, `.python-version` (3.12), `pytest.ini` | Done, committed, pushed |
| `muleguard/features.py` + `tests/test_features.py` | Done, committed, pushed (18 tests). Later extended, see section 10 |
| `muleguard/config.py`, `generator.py`, `storage.py`, `tests/test_generator.py` | Done, committed, pushed (27 tests) |
| `muleguard/scoring.py`, `evaluate.py`, `pipeline.py`, `__main__.py` | **Written but interrupted and unreviewed, no tests yet; committed and pushed as a draft** (section 10) |
| `tests/test_scoring.py`, `tests/test_evaluate.py` | Not written |
| Benchmark, ablation, report-rate sweep, hard decomposition | Code exists; **never run to completion** |
| `app.py`, `dashboard/graph.py` | Not started |
| `README.md`, updated `PLAN.md` | Not started |
| Deployment, slides, demo recording | Not started |

The 45 existing tests pass. Versions (pinned in `requirements.txt`): streamlit 1.68.0,
pandas 3.1.2, numpy 2.5.5, networkx 3.7, plotly 7.2.0, scikit-learn 1.10.0, pytest 9.2.0.
Development ran on Python 3.13; the deployment target is **Python 3.12, not yet tested**.

Set up after unzipping (Linux/macOS; on Windows use `py -3.12 -m venv .venv` and
`.\.venv\Scripts\python.exe`):

```bash
python3.12 -m venv .venv
```

```bash
.venv/bin/pip install -r requirements-dev.txt
```

```bash
.venv/bin/python -m pytest -q
```

```bash
.venv/bin/python -m muleguard run --scenario standard --seed 42
```

```bash
.venv/bin/python -m muleguard benchmark --seeds 5
```

```bash
.venv/bin/python -m muleguard analyze --seeds 5
```

`app.py` does not exist yet, so `streamlit run app.py` will not work.

Git: commits are authored as `Abhinesh <180740306+strange-exe@users.noreply.github.com>`
with **no AI attribution lines**, at the user's request. Keep that. The identity is set
in the repository's local git config inside the zip.

## 4. Corrections to PLAN.md (decided; implement these, do not re-debate)

| # | Plan as written | Correction | Why |
|---|---|---|---|
| 1 | Taint ignores transaction order | Process transactions in time order; an outgoing payment carries taint in proportion to the sender's tainted share **at that moment** | Otherwise money sent before a tainted payment arrived is wrongly marked tainted, and cycles inflate taint |
| 2 | One 24-hour pass-through window | Windows at 6, 24 and 72 hours | Slow rings (18-60 h holds) are invisible to a 24 h window |
| 3 | 1-3 layers, ATM-only exit | 2-5 mule hops overall; some rings exit through a crypto off-ramp | A UK FCA review (seen via search summary only) reports 2-5 mule accounts; Indian reports describe cash-to-USDT conversion |
| 4 | "Busiest accounts" is the only baseline | Add a single-rule pass-through baseline and a gradient-boosting model trained on other seeds | The busiest-accounts baseline is a strawman |
| 5 | Precision / recall / F1 only | Add PR-AUC, precision at a fixed alert budget, money-weighted recall, mean and spread over seeds | Standard practice for rare-event detection |
| 6 | Rings = connected components of flagged accounts | Allow one unflagged "bridge" account between two flagged accounts; report it as a bridge candidate | One missed mule otherwise splits a ring |
| 7 | `hard` is the only held-out scenario | Three scenarios: `standard` (tuning), `hard` (held-out), `shifted` (held-out, different mechanism mix). Tune on `standard` only | Section 10 of the plan proposed a signal aimed at `hard`, which would stop it being held-out |
| 8 | 35% of victim payments reported | Keep, labelled a pure assumption; add a small rate of mistaken reports on legitimate payments; run a sensitivity sweep (about 10-60%) | No official figure was found |
| 9 | "Slow rings explain the recall drop on hard" | Treat as a hypothesis; test by changing one factor at a time | `hard` changes three things at once |
| 10 | Results table in section 7 | Invalid after these changes; regenerate every number | Pipeline changed |

Inconsistencies inside the plan to fix in text and slides: recall 0.38 in the table vs
"about 35%" in the demo script; 14 rings generated vs "13 suspected rings"; "precision
near 1.00" vs 0.99; "rings caught" never defined (define it, e.g. a ring counts as caught
when at least half of its members are flagged, and state the rule).

## 5. Build contract (schemas and module interfaces)

**Golden rule:** the detector (`features.py`, `scoring.py`, ring clustering) never reads
labels. Labels are separate tables used only by `evaluate.py`.

Code must run on Python 3.12 and 3.13, pandas 3.x (string dtype default, copy-on-write),
numpy 2.x. Style: type hints, short docstrings that explain *why*, clear over clever,
because the students must explain it to judges.

### Data tables

`accounts` (detector-visible)

| Column | Type | Notes |
|---|---|---|
| `account_id` | str | e.g. `AC004812`; shuffled, reveals nothing about role |
| `bank` | str | `BANK_A` .. `BANK_E` |
| `opened_at` | datetime | |

`transactions` (detector-visible), sorted by timestamp

| Column | Type | Notes |
|---|---|---|
| `txn_id` | str | e.g. `T0000123` |
| `timestamp` | datetime | |
| `src`, `dst` | str | account id or external id |
| `amount` | float | rupees, > 0, 2 decimals |
| `channel` | str | `UPI`, `IMPS`, `NEFT`, `ATM`, `CRYPTO` |
| `reported` | bool | victim reported this payment as fraud |

External ids never appear in `accounts`: `CASH` (destination of every ATM withdrawal),
`EXT_EMPLOYER_n`, `EXT_BILLER_n`, `EXT_EXCHANGE_n` (crypto off-ramp), `EXT_OTHER_n`.
Any id not in `accounts.account_id` is external.

`labels` (ground truth): `account_id`, `role` (regular, merchant, payroll, remitter,
landlord, student, collector, layer, cashout), `is_mule`, `ring_id` (-1 for non-mules),
`ring_kind` ("" for non-mules; fast, slow, rented, small, camouflaged, offramp).

`txn_labels` (ground truth): `txn_id`, `is_illicit`, `ring_id`.

### Modules

- `muleguard/config.py`: `SimConfig` dataclass with every assumption commented;
  `SCENARIOS` with keys `standard`, `hard`, `shifted`; `get_config(scenario)`.
- `muleguard/generator.py`: `World` dataclass (`accounts`, `transactions`, `labels`,
  `txn_labels`, `scenario`, `seed`, `start`, `end`);
  `generate_world(scenario="standard", seed=42) -> World`, deterministic per seed.
- `muleguard/storage.py`: `save_world(world, out_dir)`, `load_world(out_dir)`; labels go
  in a separate `ground_truth/` subfolder.
- `muleguard/features.py` (**done**): `compute_features(accounts, transactions, as_of=None)`.
- `muleguard/scoring.py`: `score_accounts(features)` returning `score` (0-100), `band`
  (low/medium/high), `pts_<CODE>` per signal, `red_<CODE>` per reduction (multiplier in
  (0,1]), `reason_codes` (";"-joined), `reasons` (plain English). Constants `SIGNALS`,
  `REDUCTIONS`, `DEFAULT_THRESHOLD = 50`, `HIGH_THRESHOLD = 70`.
- `muleguard/evaluate.py`: `find_rings(scored, transactions, threshold)` returning ring
  members (`account_id`, `cluster_id`, `is_bridge`) and a ring summary;
  `evaluate(scored, labels, transactions, txn_labels, threshold)` returning precision,
  recall, F1, PR-AUC, precision@k, money-weighted recall, false alarms by role, rings
  caught, missed-mule table; baselines `baseline_busiest`, `baseline_passthrough_rule`,
  `baseline_gbm` (trained on other seeds); `threshold_sweep`; `benchmark(scenarios, seeds)`
  with mean and standard deviation.
- `muleguard/pipeline.py`: `run(scenario, seed, threshold)` returning all artefacts.
- `muleguard/__main__.py`: `run` and `benchmark` sub-commands.
- `app.py`, `dashboard/graph.py`: Streamlit dashboard (section 7).

### Generator requirements

- About 2,000 accounts, 5 banks, 30 days, about 60,000 transactions for `standard`;
  runs in a few seconds; uses `numpy.random.default_rng(seed)` only.
- Legitimate look-alikes: regular, merchant (nightly and weekly settlers), payroll,
  remitter (70-90% sent on within hours), landlord, student. Some legitimate accounts
  make ATM withdrawals and occasional crypto purchases, so exits are not a giveaway.
- Rings (14 in `standard`): victims pay a collector; 1-3 layering levels across banks,
  each may split to 1-3 accounts and re-merge, each mule keeps a 1-3% cut; exit by ATM in
  chunks under per-withdrawal and daily caps, or by `CRYPTO` to `EXT_EXCHANGE_n`.
- Ring kinds: fast, slow (18-60 h holds), rented (old accounts with ordinary history),
  small, camouflaged (ordinary spending mixed in), offramp.
- Illicit flows must be causally valid: no mule sends money before receiving it.
- `hard`: more slow/rented/camouflaged rings, lower report rate.
- `shifted`: more off-ramp exits, up to 4 layering levels, amounts structured just below
  round thresholds, some mules reused across roles.
- Account age must not be a perfect separator: some legitimate accounts are new.
- UPI up to Rs 1,00,000; larger transfers use IMPS/NEFT.

## 6. The feature engine as built (`muleguard/features.py`)

Output is indexed by `account_id`, one row per account, columns in this order
(exported as `FEATURE_COLUMNS`):

`total_in, total_out, n_in, n_out, n_in_sources, n_out_dests, avg_in_amount,
median_in_amount, pass_through, fwd_share_6h, fwd_share_24h, fwd_share_72h,
median_dwell_hours, taint, tainted_in_amount, large_cp_banks, cash_out_share,
offramp_share, exit_share, account_age_days, in_burst_share, active_days`

- Counts, `large_cp_banks` and `active_days` are integers; the rest are floats.
- Inactive accounts get zeros, with `median_dwell_hours` as NaN.
- `pass_through` = total out / total in, clipped to [0, 1.5].
- `fwd_share_Xh`: share of inflow that left within X hours, by FIFO matching (each
  outgoing rupee is matched to the oldest unspent incoming rupee). Worked example:
  receive Rs 10,000 at 0 h and Rs 10,000 at 1 h, send Rs 9,000 at 2 h, so the 9,000
  stayed 2 hours and `fwd_share_24h` = 0.45.
- `median_dwell_hours`: amount-weighted median of FIFO hold times.
- `taint`: share of inflow that is tainted. A reported payment arrives fully tainted;
  otherwise a payment carries `min(amount, balance) x tainted_balance / balance` from the
  sender. Transactions are processed by timestamp, then `txn_id`.
- If an account sends more than it has visibly received, the shortfall is treated as
  clean money from an opening balance we cannot see.
- `large_cp_banks`: distinct banks among account counterparties on transfers of
  Rs 5,000 or more, either direction; ignores externals and self-transfers.
- `cash_out_share` = ATM out / total out; `offramp_share` = CRYPTO out / total out;
  `exit_share` is their sum.
- `in_burst_share`: share of inflow arriving in the busiest 48-hour window.
- Helper functions: `fifo_matches`, `propagate_taint`, `weighted_median`.
- Constants: `LARGE_TRANSFER_RS = 5000`, `FWD_WINDOWS_H = (6, 24, 72)`,
  `BURST_WINDOW_H = 48`, `PASS_THROUGH_CAP = 1.5`.
- Known caveat: money that arrived shortly before the end of the data has not had the
  full window to leave, so recent inflow slightly understates `fwd_share`.
- Two conventions are used on purpose: FIFO for dwell ("how long did money stay") and
  pro-rata for taint ("what share is linked to reports"). Be ready to justify the split.

## 7. Remaining work, in order

1. **Verify the generator** exists and its tests pass; print role counts, transaction
   count, rings per kind and channel shares for each scenario at seed 42.
2. **Scoring** (`scoring.py`): start from the plan's table, adapted to the new features.

   | Code | Signal | Points | Ramp (0 to full) |
   |---|---|---|---|
   | R1 | Rapid pass-through | 30 | use the 24 h and 72 h shares (e.g. best of 24 h share and a discounted 72 h share), 30% to 80% |
   | R3 | Funds from reported fraud | 25 | taint 5% to 40% |
   | R2 | Low retention | 10 | pass-through 70% to 95% |
   | R4 | New account | 10 | 180 to 30 days |
   | R5 | Cross-bank spread | 10 | 1 to 4 banks |
   | R6 | Exit as cash or off-ramp | 10 | `exit_share` 30% to 80% |
   | R7 | Large incoming payments | 5 | average Rs 3,000 to 15,000 |
   | M1 | Retail hub reduction | up to -60% | many distinct payers (30 to 120) and small average payment |
   | M2 | Disbursement reduction | up to -60% | at most 2 funding sources paying 10 to 40+ recipients |

   Tune ramp values on `standard` only. Record the final values in the README.
3. **Evaluation** (`evaluate.py`, `pipeline.py`, `__main__.py`) per section 5. The
   gradient-boosting baseline must train on different seeds from the ones it is tested on.
   Also run: an ablation (drop each signal in turn), a reporting-rate sweep, and
   one-factor-at-a-time variants of `hard`.
4. **Tests** for scoring and evaluation; run the full suite.
5. **Dashboard** (`app.py`): sidebar (scenario, seed, threshold, reveal-ground-truth
   toggle); tabs Network, Alerts, Rings, Evaluation, Data; a SIMULATION banner always
   visible. Technical rules:
   - Plotly for the network graph (do not use `pyvis` or `streamlit-agraph`, both stale).
   - Show only flagged accounts and their neighbours; never draw all transactions.
   - `st.cache_data` for the pipeline; `width="stretch"` instead of `use_container_width`.
   - Charts: one axis per chart, legend plus direct labels, colour never the only cue,
     status colours reserved for risk bands, palette checked for colour-blind safety,
     hover tooltips, a table view for each chart.
6. **Docs:** README with real, regenerated numbers; update `PLAN.md` sections 4-7 and
   10-13 to match.
7. **Ship:** test on Python 3.12; `git init`, commit, push to GitHub; deploy on Streamlit
   Community Cloud (main file `app.py`, Python 3.12); open the public link before judging
   because inactive apps reportedly sleep after 12 hours; record the backup demo.
8. Slides and submission as in `PLAN.md` section 9 and 11.

## 8. Rules for slides and claims

Nearly every external figure found came from **search summaries**; the primary sites
(PIB, RBI Innovation Hub, FCA, arXiv, Streamlit docs) could not be opened from the
session. Check the original before quoting anything.

Usable only with attribution and the stated caveat:
- UK FCA review: proceeds usually pass through 2-5 mule accounts.
- BIS Project Aurora (2023): "up to 3x" more laundering detected and "up to 80%" fewer
  false positives, in a synthetic-data proof of concept.
- CFCFRMS (the system behind the 1930 helpline): Rs 11,158+ crore "saved" across 32.80+
  lakh complaints as of 30 June 2026, per a Lok Sabha reply. It is cumulative, "saved" is
  not "refunded", and it is not a reporting or recovery rate.
- MuleHunter.AI: built by RBI Innovation Hub, launched December 2024. Facts only.
- SWIFT Institute working paper (Redhead, May 2021): 70-95% false positives in
  rule-based monitoring.

Do not quote:
- MuleHunter.AI accuracy of 85%, 90% or 95% (no published method), or bank counts of
  29-31, or a "December 2026 mandate".
- "95-98% false positives" (unsourced vendor blog).
- "8.5 lakh mule accounts per CBI", "28 lakh complaints in 2025".
- Any statement that 35% of fraud is reported. It is our assumption.
- Any claim that this prototype is privacy-preserving. It assumes a shared view of all
  banks; say real deployment would need privacy-preserving sharing, which today exists
  as research pilots.

The honest weakness to state: we wrote both the data and the rules, so they reflect each
other. The baselines, multiple seeds, two held-out scenarios, ablations and error
analysis are how we address that.

## 9. Instructions for the assistant in the new chat

- Follow sections 4 and 5 as decided; do not reopen them unless the user asks.
- First check which files exist (section 3), then continue from section 7.
- Never invent statistics, citations or results. Report test and benchmark numbers
  exactly as produced, including poor ones.
- Tune on `standard` only. If any change is made after looking at `hard` or `shifted`,
  say so in the README.
- Do not put secrets in the repository. Ask before pushing to GitHub or deploying.
- Explain design choices and trade-offs as you go; the students must defend them.
- Sub-agent model choice used so far: Opus for generator, features and scoring; Sonnet
  for research and dashboard; Haiku for boilerplate files.

## 10. The interrupted scoring and evaluation work (review before trusting)

The build of scoring and evaluation was stopped mid-way at the user's request. Its last
message was that scoring values were frozen (tuned on `standard` seeds 1-5) and that it
was starting the benchmark, which would have been its first look at `hard` and `shifted`.
No benchmark output was seen by anyone, and no explanation of the tuning choices was
delivered. Treat all four files as a draft to review, then write the missing tests.

### What exists

- `scoring.py`: `score_accounts(features, disabled=None)`, `SIGNALS`, `REDUCTIONS`,
  `signal_table()`, `DEFAULT_THRESHOLD = 50`, `HIGH_THRESHOLD = 70`, `SLOW_CREDIT = 0.7`.
- `evaluate.py`: `find_rings`, `evaluate`, `threshold_sweep`, `baseline_busiest`,
  `baseline_passthrough_rule`, `baseline_logreg`, `baseline_gbm`, `compare_methods`,
  `benchmark`, `ablation`, `ablation_over_seeds`, `report_rate_sweep`, `hard_factors`,
  `hard_decomposition`. Training seeds 1-5 on `standard`; reporting seeds 101-105.
- `pipeline.py`: `run(scenario, seed, ...)`. `__main__.py`: `run`, `benchmark`, `analyze`
  sub-commands, each with `--out`; `run`/`benchmark` take `--no-ml`.
- `features.py` gained three columns: `n_large_out_dests`,
  `salary_in_share`, `in_from_fast_share`.

### Scoring table as currently frozen

| Code | Signal | Points | Feature | From 0 ... to full |
|---|---|---|---|---|
| R1 | Rapid pass-through | 30 | `fwd_share_24h`; `fwd_share_72h` earns 70% credit | 0.3 ... 0.8 |
| R3 | Funds from reported fraud | 25 | `taint` | 0.05 ... 0.3 |
| R8 | Fed by pass-through accounts (new) | 15 | `in_from_fast_share` | 0.3 ... 0.8 |
| R2 | Low retention | 10 | `pass_through` | 0.7 ... 0.95 |
| R4 | New account | 10 | `account_age_days` | 180 ... 30 |
| R5 | Cross-bank spread | 10 | `large_cp_banks` | 1 ... 4 |
| R6 | Exit as cash or off-ramp | 10 | `exit_share` | 0.3 ... 0.8 |
| R7 | Large incoming payments | 5 | `avg_in_amount` | 3,000 ... 15,000 |

Points sum to 115 and the total is clipped at 100.

| Code | Reduction | Max cut | Fires when |
|---|---|---|---|
| M0 | Low activity floor | 80% | total inflow below Rs 5,000 (full cut at Rs 1,000) |
| M1 | Retail hub | 60% | payers 30 ... 120 and average payment 5,000 ... 2,000 |
| M2 | Disbursement (payroll) | 60% | large-payment recipients 10 ... 40 and funders 5 ... 2 |
| M3 | Salary-funded (new) | 60% | `salary_in_share` 0.5 ... 0.9 |

### The only result so far (one world: `standard`, seed 42, threshold 50)

2,000 accounts, 60,695 transactions, 106 true mules. Flagged 99: 99 true, 0 false,
7 missed. Precision 100.0%, recall 93.4%, F1 96.6%, PR-AUC 0.992, money-weighted recall
98.6%. Rings caught 13 of 14 (a ring counts as caught when at least half its members are
flagged). Recall by ring kind: camouflaged 0.65, rented 0.91, all others 1.00.

| Method (same 99 alerts) | Precision | Recall | PR-AUC |
|---|---|---|---|
| Scorecard | 1.000 | 0.934 | 0.992 |
| Busiest accounts | 0.051 | 0.047 | 0.068 |
| Pass-through rule | 0.586 | 0.547 | 0.373 |
| Logistic regression | 1.000 | 0.934 | 1.000 |
| Gradient boosting | 1.000 | 0.934 | 1.000 |

This is a single seed of the tuning scenario. It is not a reportable result. Nothing is
known yet about `hard` or `shifted`.

### Concerns to check first

1. **`salary_in_share` reads the simulator's naming.** It recognises salary by the
   sender id prefix `EXT_EMPLOYER_`. The code comment argues a real bank can recognise
   salary credits from the corporate sender or narration. That may be defensible, but it
   is the detector using a field the generator wrote, and reduction M3 depends on it.
   Either add an explicit, documented `is_salary`-style attribute to the data contract
   and state the assumption on a slide, or replace it with something inferred from
   behaviour (regular monthly credit of similar amount from one source). Run the ablation
   with M3 disabled and report the difference.
2. **Zero false positives and PR-AUC of 1.000 for the ML baselines** mean the synthetic
   classes are very easy to separate on `standard`. This is the circularity the review
   warned about. Expect, and report, the drop on `hard` and `shifted`. If the worlds are
   too easy everywhere, make the generator harder (more camouflage, noisier legitimate
   behaviour) before tuning further, and say so.
3. **The ML models match the scorecard.** Present the scorecard as the explainable
   choice with comparable accuracy on this data, not as more accurate.
4. **R8 (`in_from_fast_share`)** classes senders as "fast" using their own features;
   check there is no label use and that the payroll exclusion is label-free.
5. **`run` takes about 7 seconds** with the ML baselines. The dashboard should cache the
   result and may need `with_ml=False` for interactive use.
6. Camouflaged mules are the main misses on `standard` (recall 0.65).

### Next steps, in order

1. Read and review the four draft files against section 5; fix what is wrong.
2. Write `tests/test_scoring.py` and `tests/test_evaluate.py` (list in section 7 and the
   original brief: ramp maths, score bounds, reductions only reduce, disabled signals,
   ring finding on a hand-made graph, metrics on a hand-made example, no train/test seed
   overlap, pipeline smoke test, regression guard on `standard` seed 42).
3. Run `benchmark` and `analyze` once; record every number as produced.
4. Commit and push the fixes (identity as in section 3, no attribution lines).
5. Continue with section 7 from step 5 (dashboard).
