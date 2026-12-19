# MuleGuard: cross-bank money-mule detection (HACKDAY 2.0, FIN06)

An explainable scorecard that scores every bank account for money-mule risk, gives the
reasons behind each score, groups flagged accounts into suspected rings, and measures
itself against baselines.

> **Everything here runs on synthetic data.** Every simulation parameter in
> `muleguard/config.py` is a design assumption, not a real-world statistic. The numbers
> below describe how the detector behaves in our simulated worlds and nothing else.

Who it is for: a fraud analyst reviewing alerts at a bank or payments operator.

## Quick start

Python 3.12 is the deployment target; the full test suite also passes on Python 3.13.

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
.venv/bin/streamlit run app.py
```

```bash
.venv/bin/python -m muleguard run --scenario standard --seed 42
```

```bash
.venv/bin/python -m muleguard benchmark --seeds 5 --out outputs
```

```bash
.venv/bin/python -m muleguard analyze --seeds 5 --out outputs
```

On Windows use `py -3.12 -m venv .venv` and `.\.venv\Scripts\python.exe`.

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
  first-in-first-out matching of outgoing to incoming rupees.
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
| R1 | Rapid pass-through | 30 | share forwarded in 24 h (72 h earns 70% credit) | 0.30 ... 0.80 |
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
seeds. Raw output: `docs/results/v2_harder_worlds/`.

| Scenario | Method | Alerts | Precision | Recall | PR-AUC | Money-weighted recall | Rings caught |
|---|---|---|---|---|---|---|---|
| standard | **Scorecard** | 88.4 | 0.954 ± 0.027 | 0.870 ± 0.026 | 0.958 ± 0.018 | 0.940 | 91% |
| | Scorecard without M3 | 94.6 | 0.892 ± 0.027 | 0.870 ± 0.026 | 0.920 ± 0.029 | 0.940 | 91% |
| | Busiest accounts | 88.4 | 0.024 | 0.023 | 0.060 | 0.035 | 1% |
| | Pass-through rule | 88.4 | 0.487 | 0.444 | 0.285 | 0.424 | 56% |
| | Logistic regression | 88.4 | 0.998 | 0.910 | 0.989 | 0.951 | 94% |
| | Gradient boosting | 88.4 | 1.000 | 0.913 | 0.997 | 0.943 | 93% |
| hard | **Scorecard** | 82.2 | 0.947 ± 0.022 | 0.768 ± 0.025 | 0.905 ± 0.017 | 0.900 | 90% |
| | Scorecard without M3 | 88.2 | 0.883 ± 0.025 | 0.768 ± 0.025 | 0.852 ± 0.013 | 0.900 | 90% |
| | Busiest accounts | 82.2 | 0.005 | 0.004 | 0.071 | 0.019 | 0% |
| | Pass-through rule | 82.2 | 0.239 | 0.193 | 0.146 | 0.202 | 23% |
| | Logistic regression | 82.2 | 1.000 | 0.811 | 0.984 | 0.867 | 90% |
| | Gradient boosting | 82.2 | 1.000 | 0.811 | 0.994 | 0.902 | 89% |
| shifted | **Scorecard** | 111.2 | 0.958 ± 0.018 | 0.889 ± 0.031 | 0.965 ± 0.007 | 0.959 | 97% |
| | Scorecard without M3 | 116.8 | 0.911 ± 0.017 | 0.889 ± 0.031 | 0.942 ± 0.009 | 0.959 | 97% |
| | Busiest accounts | 111.2 | 0.116 | 0.109 | 0.115 | 0.234 | 1% |
| | Pass-through rule | 111.2 | 0.552 | 0.513 | 0.360 | 0.538 | 64% |
| | Logistic regression | 111.2 | 1.000 | 0.929 | 0.996 | 0.962 | 97% |
| | Gradient boosting | 111.2 | 1.000 | 0.929 | 1.000 | 0.961 | 97% |

"Scorecard without M3" is judged at its own alert count at threshold 50.

### What the results say

- **The trained models are more accurate than the scorecard on this data**: about 5
  points of precision and 4 of recall, and a clearly higher PR-AUC (0.99 against 0.91 on
  `hard`). We do not claim otherwise.
- **That comparison flatters the models.** They are trained on labelled worlds from the
  same simulator they are tested on. A bank has few confirmed mule labels and no
  simulator. The scorecard needs no labels, and every point of every score can be traced
  to one number an analyst can check.
- **The scorecard is far ahead of the simple baselines**: the single pass-through rule
  reaches 0.24-0.55 precision at the same alert count.
- **The salary assumption (M3) is worth about 6 points of precision** in every scenario
  and no recall.

### Which signals matter (ablation on `standard`, seeds 101-105)

| Switched off | Precision | Recall | Change in recall |
|---|---|---|---|
| nothing | 0.954 | 0.870 | |
| R1 rapid pass-through | 1.000 | 0.582 | -0.289 |
| R3 reported-fraud taint | 0.949 | 0.683 | -0.188 |
| R2 low retention | 0.995 | 0.805 | -0.066 |
| R8 fed by pass-through accounts | 0.959 | 0.806 | -0.065 |
| R7 large incoming payments | 0.983 | 0.834 | -0.037 |
| R5 cross-bank spread | 0.985 | 0.841 | -0.029 |
| R6 exit as cash or off-ramp | 0.953 | 0.845 | -0.026 |
| R4 new account | 0.972 | 0.847 | -0.024 |
| M3 salary-funded | 0.892 | 0.870 | 0.000 |
| M0, M1 or M2 | 0.954 | 0.870 | 0.000 |

M0, M1 and M2 change nothing at threshold 50 in these worlds: shops and payroll accounts
already score below 50 without them. They are kept as documented safeguards, not because
this data shows they are needed.

### Sensitivity to the reporting rate (`standard`)

The share of victims who report is a **pure assumption** (35% by default); we found no
official figure.

| Assumed reporting rate | Precision | Recall | Money-weighted recall |
|---|---|---|---|
| 10% | 0.948 | 0.758 ± 0.034 | 0.856 |
| 20% | 0.951 | 0.814 ± 0.033 | 0.893 |
| 35% | 0.954 | 0.870 ± 0.026 | 0.940 |
| 50% | 0.956 | 0.914 ± 0.025 | 0.973 |
| 60% | 0.957 | 0.918 ± 0.026 | 0.978 |

### Why recall is lower on `hard` (one factor changed at a time)

| Variant of `standard` | Recall | Change |
|---|---|---|
| standard | 0.870 ± 0.026 | |
| only the ring mix of `hard` | 0.806 ± 0.037 | -0.065 |
| only the reporting rate of `hard` (20%) | 0.814 ± 0.033 | -0.056 |
| all `hard` settings | 0.768 ± 0.025 | -0.102 |

The other single-setting variants (look-alike shares, salaried mules, slow hops, new
account share, disputes) move recall by between -0.008 and +0.026, which is inside the
seed-to-seed spread: changing any setting re-draws the random world, so differences that
small are noise. The original plan's hypothesis that slow rings explain the drop is **not
supported**: slow rings are caught at 0.99 recall on `standard`. The weak spots are
camouflaged and rented mules, the ones with an ordinary salaried history (recall 0.55 and
0.60 on `standard`), and small rings under all `hard` settings (0.48).

## Honest limitations

- **We wrote both the data and the rules, so they reflect each other.** Baselines, five
  unseen seeds, two held-out scenarios, ablations and the error analysis above are how we
  address that; they do not remove it.
- **The data was made harder after the first benchmark.** The first run
  (`docs/results/v1_original_worlds/`) gave precision 1.000 with zero false alarms in
  all three scenarios, because every honest account that forwarded money quickly was
  salary-funded. We then added savings-circle organisers, personal-account traders,
  one-off large pass-throughs, disputes against honest payees, mules with salaries and
  mules that hold part of the money longer. This change was made **after seeing held-out
  results**. Its difficulty was checked on `standard` seeds 1-5 only, and the scorecard
  was **not retuned** afterwards: its values are those chosen on the easier worlds.
- **Not privacy-preserving.** The prototype assumes one shared view of all banks'
  transactions. A real deployment would need privacy-preserving data sharing, which today
  exists as research pilots.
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
| `app.py`, `dashboard/graph.py` | Streamlit dashboard |
| `tests/` | 202 tests |
| `docs/results/` | Benchmark output, before and after the data was made harder |

## Team

Abhinesh ([strange-exe](https://github.com/strange-exe)) and Deepanshi
([deepanshi-code](https://github.com/deepanshi-code)), Graphic Era. Built for HACKDAY 2.0
as an educational project.
