# MuleGuard: cross-bank money-mule detection (HACKDAY 2.0, FIN06)

[![tests](https://github.com/strange-exe/muleguard/actions/workflows/tests.yml/badge.svg)](https://github.com/strange-exe/muleguard/actions/workflows/tests.yml)

Stolen money is moved through chains of "mule" accounts at different banks, and each bank
sees only its own hop. MuleGuard scores every account for money-mule risk from its
transactions alone, gives the reasons behind each score in plain words, groups flagged
accounts into suspected rings, and measures itself against simpler and stronger methods.
It needs no labelled fraud cases.

> **Everything here runs on synthetic data.** Every simulation parameter in
> `muleguard/config.py` is a design assumption, not a real-world statistic. The numbers
> below describe how the detector behaves in our simulated worlds and nothing else.

Who it is for: a fraud analyst reviewing alerts at a bank or payments operator.

**Live demo:** https://muleguard-exe.streamlit.app/ (Streamlit Community Cloud; it may
take a minute to wake if nobody has opened it recently).

![Dashboard view of one suspected ring: a plain-language summary of the money in, passed along and out, above a left-to-right diagram in which grey circles pay into red diamond and amber square accounts, which pass money on to crosses marking cash withdrawals.](docs/images/network.png)

*One suspected ring from a simulated month (`standard`, seed 42), drawn left to right in the
order money moved. Blue dashed lines include a payment the sender reported as fraud; green
lines leave as cash. The summary and the picture are built from transactions and scores only.*

## At a glance

Mean over 20 simulated worlds the detector was not tuned on, with every method allowed
the same number of alerts. Full tables and caveats are under [Results](#results).

| Scenario | Method | Needs labelled fraud | Precision | Recall | Rings caught |
|---|---|---|---|---|---|
| standard | **MuleGuard scorecard** | No | 0.953 | 0.925 | 97% |
| | Single pass-through rule | No | 0.466 | 0.452 | 55% |
| | Gradient boosting | Yes | 0.991 | 0.962 | 98% |
| hard | **MuleGuard scorecard** | No | 0.929 | 0.794 | 86% |
| | Single pass-through rule | No | 0.220 | 0.188 | 23% |
| | Gradient boosting | Yes | 0.988 | 0.844 | 92% |

What we claim: the scorecard is explainable, needs no labelled fraud data and is far ahead
of a simple rule. What we do not claim: that it beats trained models. They are a few
points more accurate here, on data from the simulator they were trained on. Nothing has
been run on real bank data; see [Honest limitations](#honest-limitations).

## Contents

- [Quick start](#quick-start)
- [What you can do with it](#what-you-can-do-with-it)
- [How it works](#how-it-works)
- [Evaluation design](#evaluation-design)
- [Results](#results)
- [Honest limitations](#honest-limitations)
- [Repository layout](#repository-layout)

## Quick start

Python 3.12 is the deployment target; the full test suite also passes on Python 3.13.

Set up:

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
```

Open the dashboard (it prints a local address to open in a browser):

```bash
.venv/bin/streamlit run app.py
```

Run the detector from the command line:

```bash
# one simulated world: generate, score, group into rings, print the results
.venv/bin/python -m muleguard run --scenario standard --seed 42

# every method on 5 unseen worlds per scenario (the Results tables)
.venv/bin/python -m muleguard benchmark --seeds 5 --out outputs

# ablation, reporting-rate and hard-scenario breakdown tables
.venv/bin/python -m muleguard analyze --seeds 5 --out outputs
```

Check the code the way the automated run does (lint, types, 255 tests):

```bash
.venv/bin/ruff check .
.venv/bin/mypy
.venv/bin/pytest
```

On Windows use `py -3.12 -m venv .venv` and `.\.venv\Scripts\python.exe`.

## What you can do with it

The dashboard is the detector with a screen on top, not a report on one data set.

| Action | Where | What it shows |
|---|---|---|
| Score your own data | Sidebar, Data: "Your own CSV files" | Upload an accounts file (`account_id, bank, opened_at`) and a transactions file (`timestamp, src, dst, amount`; optional `channel`, `reported`, `txn_id`). The same code scores them. No fraud labels are needed or read. Bad rows are dropped and counted on screen, never silently (`muleguard/ingest.py`). An example pair of files is offered in the sidebar. |
| Replay the period | Timeline tab | The detector is re-run at the end of each day on the data up to that day, so you see when each alert would first have been raised and how much of each ring's cash-out was still ahead (`muleguard/replay.py`). |
| Hand a case on | Rings tab, "Download case file" | One document per ring: accounts, reasons, money in, transfers, exits, and the banks that need to see it (`dashboard/casefile.py`). |
| Grade it | Evaluation tab, simulated data only | Precision, recall and baselines against the simulator's ground truth. |

Conventions the detector relies on when the data is not ours: a cash withdrawal has channel
`ATM`, a crypto purchase has channel `CRYPTO`, and `reported` marks a payment the sender
reported as fraud. Without those columns the matching signals stay at zero and the others
still work. The salary reduction (M3) recognises employers by the simulator's `EXT_EMPLOYER_`
id prefix, so on other data only in-network payroll accounts are recognised.
**The detector has never been run on real bank data**; the upload path shows that it runs
on data it did not generate, not that it is accurate there. Do not upload real customer
data to the public demo.

On the replay: a ring counts as raised at the end of the day its second account is flagged.
On `standard` seed 42 that leaves 95% of the 14 rings' cash and crypto exits still ahead
(one world, not a benchmark). This is an upper bound on what could be stopped: it assumes
the alert is acted on at once, and it depends on how fast we made the simulated rings cash
out, which is our own assumption.

## How it works

```
generate synthetic world -> compute features -> score + reasons -> group into rings
     generator.py             features.py         scoring.py        evaluate.find_rings
                                                                          |
                 dashboard (app.py)  <-  evaluation against ground truth and baselines
```

**The detector never reads labels.** `features.py`, `scoring.py` and `find_rings` see only
the `accounts` and `transactions` tables. Ground truth lives in separate tables that only
`evaluate.py` reads; tests check that the detector-visible tables carry no label columns.

### Features (`muleguard/features.py`)

- **How fast money leaves:** share of inflow forwarded within 6, 24 and 72 hours, by
  first-in-first-out matching of outgoing to incoming rupees (used for how long money
  stayed). A second pair of shares matches each outgoing payment to the **newest**
  incoming money instead, which answers "when money arrives, how soon does a matching
  amount leave?" and still works when the account already holds an old balance.
- **Link to reported fraud ("taint"):** a payment a victim reported arrives fully tainted;
  every later payment carries the sender's tainted share at that moment, processed in
  time order, so money that left before a tainted payment arrived stays clean.
- **Shape of the account:** money out over money in, number of payers and payees, banks
  among large-transfer counterparties, share leaving as cash or to a crypto exchange,
  account age, share of inflow that comes from accounts which themselves pass money on.

### Scorecard (`muleguard/scoring.py`)

Each signal turns one feature into points on a straight-line ramp. Points are added
(capped at 100) and then multiplied by reductions for known innocent patterns. An account
is flagged at 50 or more; 70 or more is "high".

| Code | Signal | Max points | Feature | From 0 points ... to full |
|---|---|---|---|---|
| R1 | Rapid pass-through | 30 | share of inflow followed out within 24 h, newest money first (72 h earns 70% credit) | 0.30 ... 0.80 |
| R3 | Funds from reported fraud | 25 | taint | 0.05 ... 0.30 |
| R8 | Fed by pass-through accounts | 15 | share of inflow from accounts that pass money on | 0.30 ... 0.80 |
| R2 | Low retention | 10 | money out / money in | 0.70 ... 0.95 |
| R4 | New account | 10 | account age in days | 180 ... 30 |
| R5 | Cross-bank spread | 10 | banks among large-transfer counterparties | 1 ... 4 |
| R6 | Exit as cash or off-ramp | 10 | share of outflow to ATM or crypto exchange | 0.30 ... 0.80 |
| R7 | Large incoming payments | 5 | average incoming payment (Rs) | 3,000 ... 15,000 |

| Code | Reduction | Largest cut | Applies when |
|---|---|---|---|
| M0 | Low activity | 80% | total inflow under Rs 5,000 (full cut at Rs 1,000) |
| M1 | Retail hub | 60% | 30 ... 120 distinct payers with average payment Rs 5,000 ... 2,000 |
| M2 | Payroll | 60% | pays 10 ... 40 people Rs 5,000+ from 5 ... 2 funders |
| M3 | Salary-funded | 60% | 50% ... 90% of inflow is salary |

**Stated data assumption for M3:** the bank can tell that a credit is a salary (a real
bank can, from the corporate sender or narration). The simulator encodes this in the
sender id `EXT_EMPLOYER_n`. This is the one place the detector relies on a field the
simulator wrote, so every benchmark also reports the scorecard with M3 switched off.

### Rings (`evaluate.find_rings`)

Flagged accounts that transacted directly form a ring. Two flagged accounts are also
joined through one unflagged "bridge" account if it passed on at least half of what it
received from flagged accounts within 72 hours and is not a hub (more than 50
counterparties, e.g. a shop). Bridges are shown to the analyst as accounts to review.

## Evaluation design

- **Scenarios:** `standard` is the tuning scenario. `hard` (more slow, rented and
  camouflaged rings, fewer reports, more look-alikes) and `shifted` (more crypto off-ramp
  exits, longer chains, structuring, a different look-alike mix) are held out.
- **Seeds:** scorecard values were chosen on `standard` seeds 1-5; the machine-learning
  baselines are trained on the same seeds. Everything reported uses seeds 101-105.
- **Baselines:** busiest accounts; one hand-written pass-through rule; logistic
  regression; gradient boosting. Each is judged at the scorecard's alert count (its
  top-scored accounts), because an analyst team has a fixed review budget.
- **Metrics:** precision, recall, F1, PR-AUC, money-weighted recall (share of illicit
  rupees moved by transactions touching a flagged account), rings caught. A ring counts
  as **caught when at least half of its member accounts are flagged**.

## Results

Five worlds per scenario (seeds 101-105), threshold 50, mean ± standard deviation over
seeds. Raw output: `docs/results/v3_revised_scorecard/`.

| Scenario | Method | Alerts | Precision | Recall | PR-AUC | Money-weighted recall | Rings caught |
|---|---|---|---|---|---|---|---|
| standard | **Scorecard** | 97.0 | 0.946 ± 0.025 | 0.949 ± 0.021 | 0.979 ± 0.011 | 0.983 | 99% |
| | Scorecard without M3 | 103.2 | 0.890 ± 0.025 | 0.949 ± 0.021 | 0.967 ± 0.015 | 0.983 | 99% |
| | Busiest accounts | 97.0 | 0.039 | 0.039 | 0.060 | 0.092 | 1% |
| | Pass-through rule | 97.0 | 0.456 | 0.457 | 0.285 | 0.443 | 57% |
| | Logistic regression | 97.0 | 0.971 | 0.975 | 0.994 | 0.989 | 99% |
| | Gradient boosting | 97.0 | 0.983 | 0.986 | 0.999 | 0.995 | 100% |
| hard | **Scorecard** | 93.4 | 0.932 ± 0.040 | 0.858 ± 0.025 | 0.933 ± 0.014 | 0.954 | 93% |
| | Scorecard without M3 | 99.4 | 0.876 ± 0.041 | 0.858 ± 0.025 | 0.905 ± 0.017 | 0.954 | 93% |
| | Busiest accounts | 93.4 | 0.029 | 0.026 | 0.071 | 0.068 | 0% |
| | Pass-through rule | 93.4 | 0.222 | 0.203 | 0.146 | 0.236 | 23% |
| | Logistic regression | 93.4 | 0.979 | 0.902 | 0.987 | 0.939 | 96% |
| | Gradient boosting | 93.4 | 0.985 | 0.907 | 0.994 | 0.949 | 96% |
| shifted | **Scorecard** | 120.0 | 0.945 ± 0.008 | 0.948 ± 0.020 | 0.978 ± 0.011 | 0.987 | 100% |
| | Scorecard without M3 | 125.6 | 0.903 ± 0.018 | 0.948 ± 0.020 | 0.970 ± 0.013 | 0.987 | 100% |
| | Busiest accounts | 120.0 | 0.135 | 0.135 | 0.115 | 0.258 | 3% |
| | Pass-through rule | 120.0 | 0.529 | 0.530 | 0.360 | 0.563 | 67% |
| | Logistic regression | 120.0 | 0.986 | 0.988 | 0.997 | 0.993 | 100% |
| | Gradient boosting | 120.0 | 0.983 | 0.985 | 0.999 | 0.992 | 100% |

"Scorecard without M3" is judged at its own alert count at threshold 50.

### Wider check: 20 worlds per scenario

Five worlds is a small sample, so the same benchmark was re-run on 20 unseen worlds per
scenario (seeds 101-120, which include the five above). Nothing was tuned or changed for
this run. Raw output: `docs/results/v3_20_worlds/`.

| Scenario | Method | Precision | Recall | PR-AUC | Rings caught |
|---|---|---|---|---|---|
| standard | **Scorecard** | 0.953 ± 0.017 | 0.925 ± 0.034 | 0.971 | 97% |
| | Pass-through rule | 0.466 | 0.452 | 0.294 | 55% |
| | Logistic regression | 0.987 | 0.957 | 0.994 | 99% |
| | Gradient boosting | 0.991 | 0.962 | 0.998 | 98% |
| hard | **Scorecard** | 0.929 ± 0.029 | 0.794 ± 0.055 | 0.913 | 86% |
| | Pass-through rule | 0.220 | 0.188 | 0.142 | 23% |
| | Logistic regression | 0.986 | 0.843 | 0.973 | 92% |
| | Gradient boosting | 0.988 | 0.844 | 0.987 | 92% |
| shifted | **Scorecard** | 0.931 ± 0.021 | 0.943 ± 0.025 | 0.975 | 99% |
| | Pass-through rule | 0.500 | 0.506 | 0.332 | 66% |
| | Logistic regression | 0.979 | 0.992 | 0.999 | 100% |
| | Gradient boosting | 0.977 | 0.989 | 0.999 | 100% |

**The five-world figures were on the favourable side for recall.** Over 20 worlds the
scorecard's recall is 0.925 on `standard` (0.949 over five) and 0.794 on `hard` (0.858
over five); precision is unchanged within its spread. The trained models fall by a
similar amount on `hard` (0.91 to 0.84), so the ordering of the methods does not change.
Treat the 20-world figures as the better estimate. The ablation, reporting-rate and
`hard` breakdown tables below were run on the five worlds only and have not been re-run.

### What the results say

- **The trained models are still more accurate than the scorecard on this data**: about
  2.5 to 5 points of precision and 2.5 to 5 of recall over five worlds, and 3 to 6 points of
  precision and 3 to 5 of recall over 20 worlds, with a higher PR-AUC (0.99 against 0.93 on
  `hard`). We do not claim otherwise.
- **That comparison flatters the models.** They are trained on labelled worlds from the
  same simulator they are tested on. A bank has few confirmed mule labels and no
  simulator. The scorecard needs no labels, and every point of every score can be traced
  to one number an analyst can check.
- **The scorecard is far ahead of the simple baselines**: the single pass-through rule
  reaches 0.22-0.53 precision at the same alert count.
- **The salary assumption (M3) is worth 4 to 6 points of precision** in every scenario
  and no recall.

### How the results got here (three stages, all kept)

| Stage | What changed | Scorecard precision / recall: standard, hard, shifted |
|---|---|---|
| v1 `docs/results/v1_original_worlds/` | First benchmark | 1.000 / 0.942, 1.000 / 0.871, 1.000 / 0.971 |
| v2 `docs/results/v2_harder_worlds/` | Data made harder, scorecard frozen | 0.954 / 0.870, 0.947 / 0.768, 0.958 / 0.889 |
| v3 `docs/results/v3_revised_scorecard/` | R1 and R8 read newest-first shares | 0.946 / 0.949, 0.932 / 0.858, 0.945 / 0.948 |

The v3 change came from an error analysis on `standard` seeds 1-5: the missed mules were
mostly rented and camouflaged accounts that already held a salary balance. First-in-
first-out matching paired their outgoing mule money with the old salary, so the money
looked as if it had stayed for weeks. Matching each outgoing payment to the newest
incoming money instead recovers them. No points, ramps or thresholds were changed.

### Which signals matter (ablation on `standard`, seeds 101-105)

| Switched off | Precision | Recall | Change in recall |
|---|---|---|---|
| nothing | 0.946 | 0.949 | |
| R1 rapid pass-through | 1.000 | 0.594 | -0.356 |
| R3 reported-fraud taint | 0.940 | 0.804 | -0.145 |
| R8 fed by pass-through accounts | 0.949 | 0.876 | -0.073 |
| R2 low retention | 0.994 | 0.904 | -0.045 |
| R7 large incoming payments | 0.966 | 0.912 | -0.037 |
| R5 cross-bank spread | 0.984 | 0.916 | -0.033 |
| R6 exit as cash or off-ramp | 0.944 | 0.927 | -0.022 |
| R4 new account | 0.962 | 0.937 | -0.013 |
| M3 salary-funded | 0.890 | 0.949 | 0.000 |
| M1 retail hub | 0.940 | 0.949 | 0.000 |
| M0 or M2 | 0.946 | 0.949 | 0.000 |

M0 and M2 change nothing at threshold 50 in these worlds, and M1 very little: shops and
payroll accounts already score below 50 without them. They are kept as documented
safeguards, not because this data shows they are needed.

### Sensitivity to the reporting rate (`standard`)

The share of victims who report is a **pure assumption** (35% by default); we found no
official figure.

| Assumed reporting rate | Precision | Recall | Money-weighted recall |
|---|---|---|---|
| 10% | 0.941 | 0.869 ± 0.024 | 0.925 |
| 20% | 0.943 | 0.905 ± 0.025 | 0.946 |
| 35% | 0.946 | 0.949 ± 0.021 | 0.983 |
| 50% | 0.947 | 0.964 ± 0.017 | 0.991 |
| 60% | 0.947 | 0.973 ± 0.019 | 0.995 |

### Why recall is lower on `hard` (one factor changed at a time)

| Variant of `standard` | Recall | Change |
|---|---|---|
| standard | 0.949 ± 0.021 | |
| only the ring mix of `hard` | 0.887 ± 0.027 | -0.062 |
| only the reporting rate of `hard` (20%) | 0.905 ± 0.025 | -0.045 |
| only the salaried-mule share of `hard` | 0.924 ± 0.050 | -0.026 |
| all `hard` settings | 0.858 ± 0.025 | -0.091 |

The ring mix and the reporting rate are the two effects clearly larger than the
seed-to-seed spread. The salaried-mule share is borderline, and the remaining
single-setting variants (look-alike shares, slow hops, new-account share, disputes) move
recall by between -0.016 and +0.003, which is noise: changing any setting re-draws the
random world. Our early hypothesis that slow rings explain the drop is **not
supported**: slow rings are caught at 1.00 recall on `standard`. The weakest kinds are
small rings under all `hard` settings (0.45), then camouflaged and rented mules (0.80 and
0.88 on `standard`, up from 0.55 and 0.60 before the v3 change).

## Honest limitations

- **We wrote both the data and the rules, so they reflect each other.** Baselines, unseen
  seeds, two scenarios not used for tuning, ablations and the error analysis above are how
  we address that; they do not remove it.
- **The data was made harder after the first benchmark.** The first run
  (`docs/results/v1_original_worlds/`) gave precision 1.000 with zero false alarms in
  all three scenarios, because every honest account that forwarded money quickly was
  salary-funded. We then added savings-circle organisers, personal-account traders,
  one-off large pass-throughs, disputes against honest payees, mules with salaries and
  mules that hold part of the money longer. This change was made **after seeing held-out
  results**. Its difficulty was checked on `standard` seeds 1-5 only.
- **One detector change was also made after seeing held-out results.** R1 and R8 were
  switched to newest-first matching (stage v3 above). The change was chosen from an error
  analysis on `standard` seeds 1-5 only, and no points, ramps or thresholds were touched,
  but we had already seen `hard` and `shifted` numbers, so those two scenarios are no
  longer clean held-out tests. The numbers before the change are kept in
  `docs/results/v2_harder_worlds/`.
- **One loophole was closed after a code review, not after any benchmark.** An account
  with one or two funders that pays ten or more people Rs 5,000+ is treated as payroll, and
  money from payroll counts as salary. A ring could copy that shape with one hub paying ten
  mules, which cut each mule's score by 60%. An account whose own inflow is linked to
  reported fraud is now never treated as payroll. On all 60 benchmark worlds (seeds 101-120,
  three scenarios) this changes no account's score, so every published figure stands. **The
  same trick still works when no victim has reported a payment**: that ring's mules score
  about 24 in our test and are missed.
- **Not privacy-preserving.** The prototype assumes one shared view of all banks'
  transactions. A real deployment would need privacy-preserving data sharing, which today
  exists as research pilots.
- **Ring linking has no minimum amount for a go-between.** An unflagged account that
  receives from one flagged account and pays another within 72 hours joins them into one
  ring even if the sums are tiny. We did not see two true rings merged this way in the
  benchmark worlds, but nothing prevents it. Adding a minimum amount changes the ring
  grouping in about a third of the worlds we checked, so we left it for after the
  deadline, where it can be chosen on `standard` seeds 1-5.
- **Payments with the same timestamp are ordered slightly differently in two features.**
  The holding-time features let a debit use any credit stamped at or before it; the
  taint feature follows transaction order. About 1.6% of timestamps are shared, so the
  effect on any one account is small, and it is not fixed here because fixing it would
  change the features after the results were recorded.
- **Thirty days, about 2,000 accounts.** Recent inflow has not had the full window to
  leave, so forwarding shares are slightly understated near the end of the data.
- **No external statistic in this repository is verified at its primary source.** The
  build environment could not open the regulators' sites. Check any figure at the source
  before it goes on a slide (`docs/Mule detection plan review.md`).

## Repository layout

| Path | Purpose |
|---|---|
| `muleguard/config.py` | Every simulation assumption, and the three scenarios |
| `muleguard/generator.py`, `storage.py` | Synthetic world and its storage (labels kept apart) |
| `muleguard/features.py` | Per-account features |
| `muleguard/scoring.py` | Scorecard and plain-English reasons |
| `muleguard/evaluate.py` | Ring finding, metrics, baselines, experiments |
| `muleguard/pipeline.py`, `__main__.py` | One-call pipeline and command line |
| `muleguard/ingest.py` | Checks and cleans uploaded CSV files |
| `muleguard/replay.py` | Day-by-day replay and ring lead time |
| `app.py`, `dashboard/graph.py`, `dashboard/story.py`, `dashboard/casefile.py` | Streamlit dashboard: charts, the plain-language ring summary and the case file |
| `tests/` | Automated tests. Lint (`ruff`), a type check (`mypy`) and the tests run on every push to `main`, on Python 3.12 and 3.13; the run fails if the tests exercise less than 95% of the code (`.github/workflows/tests.yml`) |
| `docs/results/` | Benchmark output for all three stages (v1, v2, v3); the `.txt` files are the saved console output of the two commands above |

## Team

Abhinesh ([strange-exe](https://github.com/strange-exe)) and Deepanshi
([deepanshi-code](https://github.com/deepanshi-code)). Built for HACKDAY 2.0 as an
educational project.
