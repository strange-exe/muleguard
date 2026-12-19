# Project plan: cross-bank mule network detection (HACKDAY 2.0, FIN06)

Working name in the code: **MuleGuard**. The repo/display name is still to be decided.

This file explains what we are building, why each part exists, how it works, what is
finished and what is left. Read sections 1 to 6 until you can explain them without
looking: these are what judges will ask about.

---

## 1. The problem in one paragraph

Fraudsters trick a victim into sending money, then move it quickly through a chain of
"mule" accounts across several banks and withdraw it as cash before anyone can freeze
it. Each bank sees only its own piece. The difficulty named in the problem statement is
that **legitimate busy accounts look similar**: a shop also receives many payments and
sends money out. A rule like "flag accounts with lots of activity" catches shops, not
mules.

**Our goal:** score every account for mule risk, explain each score with reason codes,
group flagged accounts into rings, and measure how well this works.

## 2. Who it is for and how we judge success

| Question | Answer |
|---|---|
| Who uses it? | A fraud analyst at a bank or payments operator who reviews alerts |
| What do they do today? | Simple volume/velocity rules, which raise many false alarms on merchants |
| Why is ours better? | It looks at *how money moves through* an account, not how busy it is, and explains every alert |
| How do we measure success? | Precision, recall, false alarms by account type, rings caught, all against a naive baseline with the same number of alerts |

## 3. How the system fits together

```
generate synthetic world  ->  compute features  ->  score + reason codes  ->  cluster into rings
   (generator.py)             (features.py)         (scoring.py)             (evaluate.py)
                                                                                   |
                          dashboard (app.py)  <-  evaluation vs ground truth + baseline
```

One rule runs through everything: **the detector never reads the labels.** Labels
(who is really a mule) live in a separate file and are used only to grade the result.

## 4. The data (all synthetic, as the rules require)

About 2,000 accounts, 5 fictional banks, 30 days, about 63,000 transactions.
Every parameter is in `muleguard/config.py` and is a design assumption, not a real
statistic. Say this on the slides.

**Legitimate accounts, including look-alikes we added on purpose:**

| Type | Behaviour | Why it is a trap |
|---|---|---|
| Regular | Salary in, small spending out | Normal |
| Merchant | Hundreds of small payments in, settlement out | Huge fan-in, fast pass-through if settled nightly |
| Payroll | One big deposit in, salaries out within hours | Fast fan-out of large sums |
| Remitter | Salary in, 70-90% sent to family within hours | Rapid pass-through, like a mule |
| Landlord | Several rent payments in, loan payment out | Fan-in of large payments |
| Student | Many small bill-split payments in | Fan-in from many people |

**Mule rings (14 by default):** victims pay a *collector*; money hops through 1 to 3
*layering* levels across banks, each keeping a 1-3% cut; a *cash-out* account withdraws
it in ATM-sized chunks.

**Hard cases planted on purpose:** slow rings (hold money 18-60 hours), rented old
accounts, small-amount rings, mules with some normal spending. Only about 35% of victim
payments are **reported** as fraud, so the detector cannot rely on reports alone.

**Two scenarios:**
- `standard`: the rules were designed while looking at this one.
- `hard`: more slow/rented/camouflaged mules and fewer reports. We did **not** tune for
  it. It is our held-out stress test.

Account IDs are shuffled so an ID reveals nothing about the role (a test checks this).

## 5. The features: what we measure about each account

Each feature answers a question an investigator would ask.

| Feature | Question | How it is computed |
|---|---|---|
| `fast_forward_share` | Does money leave as soon as it lands? | Share of inflow that left within 24 h (FIFO, below) |
| `median_dwell_hours` | How long does money stay? | Amount-weighted median hold time |
| `pass_through` | Does it keep anything? | Money out / money in |
| `taint` | Is the money linked to reported fraud? | Share of inflow traceable to reported payments (below) |
| `large_cp_banks` | Does it move big sums across banks? | Distinct banks among counterparties of transfers >= Rs 5,000 |
| `cash_out_share` | Does it leave as cash? | Cash withdrawals / money out |
| `n_in_sources`, `avg_in_amount` | Many small payers or few large ones? | Distinct senders; average incoming payment |
| `account_age_days` | Recently opened? | Days since opening |

### FIFO dwell time (the key idea)
Treat the account as a queue: each outgoing rupee is matched to the **oldest unspent
incoming rupee** (first in, first out). The time between them is how long that money
stayed.

Example: an account receives Rs 10,000 at 0 h and Rs 10,000 at 1 h, then sends Rs 9,000
at 2 h. The 9,000 is matched to the first deposit, so it stayed 2 hours. 9,000 of the
20,000 received left within 24 h, so `fast_forward_share` = 45%.

A mule's money stays hours. A weekly-settling merchant's stays days.

### Taint (following reported fraud)
A payment a victim reported is 100% tainted. Taint then travels with the money in
proportion: if half of an account's inflow is tainted, half of what it sends on is
treated as tainted. This lets us flag layering accounts two or three hops away from any
report. A shop that received one small payment from a mule gets almost no taint, because
that payment is tiny next to its honest income.

Known simplification: we ignore the order of transactions, so taint is an indicator, not
a forensic trace.

## 6. Scoring and reason codes

`score = (sum of risk points, 0 to 100) x (reductions for legitimate hubs)`

Each signal rises smoothly from 0 to full points between two values, so a borderline
account gets partial points.

| Code | Signal | Points | From 0 points ... to full points |
|---|---|---|---|
| R1 | Rapid pass-through | 30 | 30% ... 80% of inflow gone within 24 h |
| R3 | Funds from reported fraud | 25 | taint 5% ... 40% |
| R2 | Low retention | 10 | sends out 70% ... 95% of inflow |
| R4 | New account | 10 | 180 ... 30 days old |
| R5 | Cross-bank spread | 10 | large transfers with 1 ... 4 banks |
| R6 | Cash exit | 10 | 30% ... 80% of outflow as cash |
| R7 | Large incoming payments | 5 | average Rs 3,000 ... 15,000 |

| Code | Reduction | Effect | Fires when |
|---|---|---|---|
| M1 | Retail hub | up to -60% | many distinct payers (30 ... 120) and small average payment |
| M2 | Disbursement | up to -60% | at most 2 funding sources paying 10 ... 40+ recipients |

Flag at score >= 50 (medium), >= 70 is high. The threshold is adjustable in the dashboard.

**Why rules and not machine learning?** A bank has to tell an investigator and a
regulator *why* an account was flagged. Every alert here lists its reasons in plain
words. ML is a possible later comparison (section 10), not the core.

**Rings:** flagged accounts that send money to each other are grouped into one cluster
(connected components of the graph of flagged accounts).

## 7. How we evaluate, and current results

- **Naive baseline:** flag the busiest accounts, with the *same number of alerts* as our
  model, so the comparison is fair.
- **Several seeds:** results averaged over 5 different random worlds, not one lucky run.
- **Held-out scenario:** `hard` is never used for tuning.
- **Error analysis:** we list who was missed and why.

| | Precision | Recall | F1 | Rings caught |
|---|---|---|---|---|
| Ours, standard (5 seeds) | 0.99 | 0.81 | 0.89 | 86% |
| Baseline, standard | 0.05 | 0.04 | 0.04 | - |
| Ours, hard (5 seeds) | 0.99 | 0.38 | 0.54 | 41% |
| Baseline, hard | 0.00 | 0.00 | 0.00 | - |

On the standard scenario (seed 42) the baseline's false alarms are 60 merchants and 11
payroll accounts; ours has none at threshold 50.

**What to say about these numbers:**
- The gap to the baseline is the proof that the problem is not trivial.
- Precision near 1.00 holds only at threshold 50. At 40 it is 0.87 with recall 0.93.
  Show the trade-off chart; do not present 1.00 alone.
- Recall falls to 0.38 on `hard`. The missed mules are mostly in slow rings that hold
  money longer than 24 h, which our main signal does not see.

**The honest weakness:** we wrote both the data and the rules, so they reflect each
other. The baseline, the seeds, the hard scenario and the error analysis are how we show
we did not just grade our own homework.

## 8. The dashboard (`app.py`)

| Part | Purpose |
|---|---|
| Sidebar | Scenario, seed, threshold slider, "reveal ground truth" toggle |
| Network tab | Interactive graph of flagged accounts and their money flows |
| Alerts tab | Alert queue; per account: points per signal, reason codes, transactions |
| Rings tab | Each suspected ring with money moved, cash withdrawn, banks involved |
| Evaluation tab | Ours vs baseline, threshold trade-off, score distributions, missed mules |
| Data tab | All assumptions, account counts, CSV download |

A SIMULATION banner is always visible (required by the rules).

## 9. Where we are

**Done and tested**
- [x] Synthetic data generator with look-alikes and hard cases
- [x] Features, scoring with reason codes, ring clustering
- [x] Evaluation with baseline, seeds, held-out scenario, threshold sweep
- [x] 11 automated tests passing
- [x] Dashboard, checked in the browser on both scenarios

**Left to do, in this order** (submission closes 10:00 AM IST, 20 December)

| # | Task | Time | How |
|---|---|---|---|
| 1 | Decide the name; update dashboard title and README | 10 min | Change display text only; keep the Python package name |
| 2 | Git + GitHub repo | 15 min | `git init`, first commit, push; `.venv`, `data/`, `outputs/` are already ignored |
| 3 | Deploy | 30 min | Streamlit Community Cloud: connect the repo, main file `app.py`; test the public link |
| 4 | You learn the system | 1-2 h | Read sections 4-7, run the commands in section 12, open the code beside this file |
| 5 | PPT, 7 slides | 2 h | Outline in section 11 |
| 6 | Demo recording | 30 min | Script in section 11; a backup if the live link fails |
| 7 | Submit | 15 min | Form from the WhatsApp channel; include problem ID FIN06; aim for 2+ hours before the deadline |
| 8 | Sleep | 4+ h | A rested presenter scores better than one extra feature |

Steps 1 to 3 come first because a broken deployment found late is the biggest risk.

## 10. Optional improvements (only after step 7 is safe)

| Priority | Idea | Why | Risk |
|---|---|---|---|
| 1 | Add a 72-hour pass-through signal beside the 24-hour one | Targets the slow rings we miss | Then `hard` is no longer fully held-out; say so if we do it |
| 2 | Compare against a small ML model (e.g. gradient boosting on the same features) | Answers "why not ML?" with data | Must train and test on different seeds to avoid leakage |
| 3 | Respect transaction order in taint | More correct tracing | More code, small visible gain |
| 4 | UI polish | Presentation marks | Low |

If none of these get done, they go on slide 7 ("If we had more time") as they are.

## 11. Presentation

**Slides (the organisers' recommended 7):**
1. **Problem:** mules move stolen money across banks; busy honest accounts look the same.
2. **Solution:** score how money moves through an account; explain every alert; find rings.
3. **Target users:** fraud analysts at banks and payment operators.
4. **Technical approach:** the pipeline in section 3, FIFO dwell, taint, the scoring table.
5. **Market and business potential:** fewer false alarms means less analyst time; do not
   quote fraud-loss figures unless you have checked them against an official source.
6. **Scalability and future scope:** features are per-account aggregations that can run
   incrementally; real deployment needs privacy-preserving sharing between banks.
7. **If we had more time:** section 10, plus testing on real labelled data.

**Demo script (about 3 minutes):**
1. Network tab: "13 suspected rings across 5 banks."
2. Alerts tab: open a top alert, read its reason codes aloud.
3. Evaluation tab: baseline flags 60 shops, ours flags none.
4. Move the threshold slider: show the trade-off live.
5. Switch to `hard`: "Recall drops to about 35%. Slow rings beat our 24-hour signal.
   That is our next step."

**Likely judge questions:**
- *Is the data real?* No, synthetic by rule; parameters are stated assumptions.
- *Did you tune on your own data?* Rules were designed on `standard`; `hard` was held out
  and we report the drop.
- *Why not ML?* Explainability first; ML is a planned comparison.
- *Would it work on real data?* The features carry over; the thresholds would need
  re-tuning on labelled cases, and we have not tested that.
- *Privacy across banks?* The prototype assumes a shared view; a real system would share
  hashed identifiers or risk signals only.

## 12. Commands and files

```powershell
.\.venv\Scripts\python.exe -m muleguard run --scenario standard
.\.venv\Scripts\python.exe -m muleguard benchmark --seeds 5
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m streamlit run app.py
```

| File | Contents |
|---|---|
| `muleguard/config.py` | All simulation assumptions and the two scenarios |
| `muleguard/generator.py` | The synthetic world |
| `muleguard/features.py` | FIFO dwell, taint and the other features |
| `muleguard/scoring.py` | Signals, reductions, reason codes |
| `muleguard/evaluate.py` | Metrics, baseline, ring clustering |
| `muleguard/pipeline.py`, `__main__.py`, `storage.py` | Glue, command line, CSV files |
| `dashboard/graph.py`, `app.py` | Network drawing and the dashboard |
| `tests/test_muleguard.py` | 11 tests |

## 13. Limits to state openly

- Synthetic data only; nothing here is validated on real transactions.
- Slow rings evade the 24-hour signal.
- Taint ignores transaction order.
- The data and the rules share an author; the safeguards are in section 7.
- This is a simulation for learning, not financial or legal advice.
