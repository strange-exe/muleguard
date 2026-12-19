# Project plan: cross-bank mule network detection (HACKDAY 2.0, FIN06)

Name: **MuleGuard**. Repository: `strange-exe/muleguard`. Live demo: https://muleguard-exe.streamlit.app/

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
| How do we measure success? | Precision, recall, PR-AUC, money-weighted recall, false alarms by account type, rings caught, all against simple baselines and trained ML models with the same number of alerts. A ring counts as **caught** when at least half of its member accounts are flagged |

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

About 2,000 accounts, 5 fictional banks, 30 days.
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
| Pooler | Savings-circle organiser: members pay in, the pot is paid out within hours | Other people's money passes straight through |
| Trader | Personal account used for a small business: customer payments in, most paid on to suppliers within a day or two | Fast pass-through, no salary |
| Regular, one-off | A large loan, sale or family transfer forwarded within a day | An honest large pass-through |

Poolers, traders and one-off pass-throughs were added **after** the first benchmark (see
section 7). Some customer payments to traders and circle instalments are disputed and
reported, so honest accounts can carry a little reported money.

**Mule rings (14 in each scenario):** victims pay a *collector*; money hops through
2 to 5 mule accounts across banks, each keeping a 1-3% cut; the last account exits
through ATM withdrawals in chunks, or through a crypto off-ramp. Some rings are joined
through one unflagged bridge account (not a hub).

**Hard cases planted on purpose:** slow rings (hold money 18-60 hours), rented old
accounts, small-amount rings, *camouflaged* mules (some normal spending), mules who keep
a salary, and mules that forward only part of the money promptly and hold the rest
longer. Only some victim payments are **reported** as fraud (35% in `standard`, a pure
assumption, see section 7), so the detector cannot rely on reports alone.

**Three scenarios:**
- `standard`: the scorecard values were tuned on seeds 1-5 of this one.
- `hard`: more slow/rented/camouflaged mules, salaried and part-holding mules, more honest
  look-alikes, and a 20% reporting rate. Held out.
- `shifted`: a different mix of mechanisms (more off-ramp exits, longer chains, payments
  split below a limit, reused mules). Held out.

Account IDs are shuffled so an ID reveals nothing about the role (a test checks this).

## 5. The features: what we measure about each account

Each feature answers a question an investigator would ask.

| Feature | Question | How it is computed |
|---|---|---|
| `fwd_share_6h`, `fwd_share_24h`, `fwd_share_72h` | Does money leave as soon as it lands? | Share of inflow that left within 6, 24 or 72 h (FIFO, below) |
| `quick_out_share_24h`, `quick_out_share_72h` | When money arrives, how soon does a matching amount leave? | Each outgoing payment is matched to the **newest** unspent incoming money; share of inflow followed out within 24 or 72 h (read by R1 and R8; below) |
| `median_dwell_hours` | How long does money stay? | Amount-weighted median hold time |
| `pass_through` | Does it keep anything? | Money out / money in |
| `taint` | Is the money linked to reported fraud? | Share of inflow traceable to reported payments (below) |
| `large_cp_banks` | Does it move big sums across banks? | Distinct banks among counterparties of transfers >= Rs 5,000 |
| `exit_share` | Does it leave as cash or crypto? | (ATM withdrawals + crypto off-ramp) / money out |
| `n_in_sources`, `avg_in_amount` | Many small payers or few large ones? | Distinct senders; average incoming payment |
| `account_age_days` | Recently opened? | Days since opening |
| `in_from_fast_share` | Is it fed by accounts that pass money straight on? | Share of inflow sent by accounts that themselves forward fast (`quick_out_share_72h` at least 60% and at least 80% of inflow paid out) |
| `salary_in_share` | Is the money its own salary? | Share of inflow that is salary (see the assumption in section 6) |

### FIFO dwell time (the key idea)
Treat the account as a queue: each outgoing rupee is matched to the **oldest unspent
incoming rupee** (first in, first out). The time between them is how long that money
stayed.

Example: an account receives Rs 10,000 at 0 h and Rs 10,000 at 1 h, then sends Rs 9,000
at 2 h. The 9,000 is matched to the first deposit, so it stayed 2 hours. 9,000 of the
20,000 received left within 24 h, so `fwd_share_24h` = 45%.

A mule's money stays hours. A weekly-settling merchant's stays days. We read three
windows (6, 24 and 72 hours) so that slower movers are not invisible.

### Newest-first "quick out" (the one change after the harder benchmark)
FIFO has a blind spot: a rented or camouflaged mule account already holds a salary
balance, so FIFO matches the outgoing mule money with the old salary and reports a long
stay. The `quick_out_share_*` features match each outgoing payment to the **newest**
unspent incoming money instead, which asks "when money arrives, how soon does a matching
amount leave?". FIFO is still used for `fwd_share_*` and median dwell time, and the
single pass-through-rule baseline still uses the FIFO 24 h share.

### Taint (following reported fraud)
A payment a victim reported is 100% tainted. Taint then travels with the money in
proportion, **in time order**: what an account sends on carries the tainted share of its
balance *at that moment*, so money sent before a tainted payment arrived is not marked.
This lets us flag layering accounts several hops away from any report. A shop that
received one small payment from a mule gets almost no taint, because that payment is
tiny next to its honest income.

Known simplification: taint is pro-rata (a mixing assumption, not a trace of individual
rupees), so it is an indicator, not a forensic trace.

## 6. Scoring and reason codes

`score = (sum of risk points, 0 to 100) x (reductions for legitimate hubs)`

Each signal rises smoothly from 0 to full points between two values, so a borderline
account gets partial points.

| Code | Signal | Points | From 0 points ... to full points |
|---|---|---|---|
| R1 | Rapid pass-through | 30 | 30% ... 80% of inflow followed out within 24 h, newest money first (within 72 h earns 70% of the credit) |
| R3 | Funds from reported fraud | 25 | taint 5% ... 30% |
| R8 | Fed by pass-through accounts | 15 | 30% ... 80% of inflow from accounts that forward fast (payroll senders excluded) |
| R2 | Low retention | 10 | sends out 70% ... 95% of inflow |
| R4 | New account | 10 | 180 ... 30 days old |
| R5 | Cross-bank spread | 10 | large transfers with 1 ... 4 banks |
| R6 | Cash or crypto exit | 10 | 30% ... 80% of outflow as ATM cash or crypto |
| R7 | Large incoming payments | 5 | average Rs 3,000 ... 15,000 |

The points add up to 115 and the total is capped at 100.

| Code | Reduction | Effect | Fires when |
|---|---|---|---|
| M0 | Low activity floor | up to -80% | total inflow under Rs 5,000 (full cut at Rs 1,000) |
| M1 | Retail hub | up to -60% | many distinct payers (30 ... 120) and small average payment (Rs 5,000 ... 2,000) |
| M2 | Disbursement (payroll) | up to -60% | 5 ... 2 funding sources paying Rs 5,000+ to 10 ... 40 recipients |
| M3 | Salary-funded | up to -60% | 50% ... 90% of inflow is salary |

**Data assumption behind M3:** the bank can recognise salary credits (from a corporate
sender or the narration). The simulator encodes this in the sender id
(`EXT_EMPLOYER_`), so the detector reads a field the generator wrote. We report what M3
is worth in section 7 (row `scorecard_no_M3`). Payroll accounts (M2) are recognised from
behaviour only.

Flag at score >= 50 (medium), >= 70 is high. The threshold is adjustable in the dashboard.
All ramp values were tuned on `standard` seeds 1-5 only, **before** the generator was
made harder (section 7). Afterwards exactly one change was made: R1 and the
"pass-through sender" test behind R8 read the newest-first `quick_out_share_*` features
instead of the FIFO shares. No ramp value, points or threshold changed. That choice was
made on `standard` seeds 1-5 only, but **after** results on `hard` and `shifted` seeds
101-105 had been seen (disclosed in section 7).

**Why rules and not machine learning?** A bank has to tell an investigator and a
regulator *why* an account was flagged, and a scorecard needs no labelled fraud data.
Every alert here lists its reasons in plain words. We still compare against ML (section 7).

**Rings:** flagged accounts that send money to each other are grouped into one cluster
(connected components of the graph of flagged accounts). One unflagged "bridge" account
between two flagged accounts is allowed and listed as a bridge candidate, so one missed
mule does not split a ring.

## 7. How we evaluate, and current results

- **Baselines, same number of alerts as the scorecard:** (1) flag the busiest accounts,
  (2) a single pass-through rule, (3) logistic regression, (4) gradient boosting. The two
  ML models are trained on `standard` seeds 1-5 with labels.
- **Seeds:** reported on seeds 101-105 (never used for tuning or training), threshold 50.
  Every cell is mean ± std over the 5 seeds.
- **Held-out scenarios:** `hard` and `shifted` are never used for tuning.
- **Error analysis:** we list who was missed and why.
- **Ring caught** = at least half of its member accounts flagged.

**History, stated honestly.** Our first benchmark (`docs/results/v1_original_worlds/`)
gave precision 1.000 with zero false alarms in all three scenarios. That showed the
synthetic data was too easy. We then made the generator harder (the honest look-alikes in
section 4, plus mules with salaries and mules that hold part of the money longer). We did
**not** retune the scorecard. This change was made *after* seeing held-out results, so
`hard` and `shifted` are no longer clean held-out tests; we disclose this. That benchmark
(`docs/results/v2_harder_worlds/`, scorecard frozen) is the "before this change" stage:
scorecard recall 0.870 / 0.768 / 0.889 and precision 0.954 / 0.947 / 0.958 on `standard` /
`hard` / `shifted`.

An error analysis on the tuning seeds (`standard` seeds 1-5 only) then showed that the
missed mules were mostly rented and camouflaged accounts, which already hold a salary
balance: FIFO pairs the outgoing mule money with the old salary, so it looks as if the
money stayed a long time. We made **one** change: the newest-first `quick_out_share_*`
features (section 5) replaced the FIFO shares inside R1 and the pass-through-sender test
behind R8. No ramp value, points or threshold changed. **Disclosure:** the choice was made
on `standard` seeds 1-5 only, but *after* the `hard` and `shifted` results on seeds
101-105 had been seen, so those two scenarios are still not clean held-out tests. All
numbers below come from this revised scorecard on the harder worlds
(`docs/results/v3_revised_scorecard/`). History: v1 (too easy) -> v2 (harder data, frozen
scorecard) -> v3 (one feature change). Against v2, recall rose from 0.870 to 0.95 on
`standard`, from 0.768 to 0.86 on `hard` and from 0.889 to 0.95 on `shifted`, while
precision moved from 0.954 to 0.95, from 0.947 to 0.93 and from 0.958 to 0.95 (the
precision changes are within the seed std).

Precision / recall, mean ± std over seeds 101-105:

| Scenario | Method | Precision | Recall | PR-AUC | Rings caught |
|---|---|---|---|---|---|
| standard | Scorecard | 0.95 ± 0.02 | 0.95 ± 0.02 | 0.98 ± 0.01 | 0.99 ± 0.03 |
| standard | Scorecard without M3 | 0.89 ± 0.03 | 0.95 ± 0.02 | 0.97 ± 0.01 | 0.99 ± 0.03 |
| standard | Busiest accounts | 0.04 ± 0.05 | 0.04 ± 0.05 | 0.06 ± 0.02 | 0.01 ± 0.03 |
| standard | Pass-through rule | 0.46 ± 0.02 | 0.46 ± 0.02 | 0.28 ± 0.02 | 0.57 ± 0.00 |
| standard | Logistic regression | 0.97 ± 0.02 | 0.97 ± 0.03 | 0.99 ± 0.01 | 0.99 ± 0.03 |
| standard | Gradient boosting | 0.98 ± 0.02 | 0.99 ± 0.01 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| hard | Scorecard | 0.93 ± 0.04 | 0.86 ± 0.03 | 0.93 ± 0.01 | 0.93 ± 0.07 |
| hard | Scorecard without M3 | 0.88 ± 0.04 | 0.86 ± 0.03 | 0.91 ± 0.02 | 0.93 ± 0.07 |
| hard | Busiest accounts | 0.03 ± 0.02 | 0.03 ± 0.02 | 0.07 ± 0.01 | 0.00 ± 0.00 |
| hard | Pass-through rule | 0.22 ± 0.03 | 0.20 ± 0.01 | 0.15 ± 0.02 | 0.23 ± 0.06 |
| hard | Logistic regression | 0.98 ± 0.03 | 0.90 ± 0.05 | 0.99 ± 0.02 | 0.96 ± 0.04 |
| hard | Gradient boosting | 0.98 ± 0.02 | 0.91 ± 0.05 | 0.99 ± 0.01 | 0.96 ± 0.06 |
| shifted | Scorecard | 0.95 ± 0.01 | 0.95 ± 0.02 | 0.98 ± 0.01 | 1.00 ± 0.00 |
| shifted | Scorecard without M3 | 0.90 ± 0.02 | 0.95 ± 0.02 | 0.97 ± 0.01 | 1.00 ± 0.00 |
| shifted | Busiest accounts | 0.13 ± 0.06 | 0.13 ± 0.06 | 0.11 ± 0.03 | 0.03 ± 0.04 |
| shifted | Pass-through rule | 0.53 ± 0.03 | 0.53 ± 0.04 | 0.36 ± 0.03 | 0.67 ± 0.06 |
| shifted | Logistic regression | 0.99 ± 0.02 | 0.99 ± 0.01 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| shifted | Gradient boosting | 0.98 ± 0.02 | 0.98 ± 0.02 | 1.00 ± 0.00 | 1.00 ± 0.00 |

(The scorecard alert count differs from the baselines only in the no-M3 row, which flags
more accounts.)

**What to say about these numbers:**
- The scorecard is explainable and needs no labelled fraud data. On this synthetic data
  the trained ML baselines are still more accurate on average (for example on `standard`:
  recall 0.97 ± 0.03 for logistic regression and 0.99 ± 0.01 for gradient boosting against
  0.95 ± 0.02 for the scorecard; precision 0.97 and 0.98 against 0.95; on `hard` recall
  0.90 ± 0.05 and 0.91 ± 0.05 against 0.86 ± 0.03). The gap is smaller than before the
  change. The ML models are flattered, because they are trained on labelled worlds from
  the same simulator.
- The scorecard beats the simple baselines by a wide margin (`standard` precision
  0.95 ± 0.02 against 0.04 ± 0.05 for busiest accounts and 0.46 ± 0.02 for the
  pass-through rule).
- **Cost of the salary assumption:** without M3, precision on `standard` falls from
  0.95 ± 0.02 to 0.89 ± 0.03 with the same recall.
- **Which signals matter (`standard`, ablation):** removing R1 drops recall from 0.95 to
  0.59, removing R3 drops it to 0.80; removing M0 or M2 changes no alerts here, and
  removing M1 adds only 0.6 alerts on average (precision 0.95 to 0.94).
- **Why recall drops on `hard` (0.86 ± 0.03):** we tested the idea "slow rings explain
  it" and it is **not supported**. Changing one hard setting at a time
  (`hard_decomposition.csv`, `standard` recall 0.95 ± 0.02), only three rows differ by
  more than seed noise (a drop larger than the std of either row): `only ring_kinds`
  0.89 ± 0.03, `only report_rate` 0.90 ± 0.02 and `all hard factors` 0.86 ± 0.03. The
  other single-factor rows are within noise: for example `only mule_salaried_share`
  0.92 ± 0.05 and `only mule_slow_hop_share` 0.93 ± 0.02 (changing any setting re-draws
  the random world). Camouflaged and rented mules (ordinary salaried history) improved
  with the change: recall by kind on `standard` rose from 0.55 and 0.60 (v2) to 0.80 and
  0.88, and under all hard factors from 0.67 and 0.72 to 0.84 and 0.87. They are still
  below the other kinds on `standard` (fast, off-ramp and slow rings: 1.00), but under
  all hard factors the weakest kind is now small-amount rings (recall 0.45).
- **The 35% reporting rate is a pure assumption.** `standard` recall at reporting rates of
  10%, 20%, 35%, 50% and 60%: 0.87, 0.90, 0.95, 0.96, 0.97 (precision stays 0.94 to 0.95).
  Reports help, but the detector still works with few.

**The honest weakness:** we wrote both the data and the rules, so they reflect each
other, and we changed the generator, and then one feature, after seeing results. The baselines, the seeds, the
held-out scenarios, the ablation and the error analysis are how we show we did not just
grade our own homework, but none of it replaces real labelled data.

## 8. The dashboard (`app.py`)

| Part | Purpose |
|---|---|
| Sidebar | Data source (simulated world, or your own two CSV files), scenario (standard, hard, shifted), seed, threshold slider, "reveal ground truth" toggle, optional ML baselines |
| Network tab | Interactive graph of flagged accounts and their money flows |
| Alerts tab | Alert queue; per account: points per signal, reason codes, transactions |
| Rings tab | Each suspected ring with money moved, amount exited, banks involved, bridge candidates, and a downloadable case file |
| Timeline tab | The detector re-run at the end of each day: when each alert was first raised, and how much of each ring's cash-out was still ahead |
| Evaluation tab | Ours vs baselines, threshold trade-off, score distributions, missed mules (one seed at a time; the 5-seed numbers are in section 7) |
| Data tab | Channel shares, accounts, transactions, the scorecard table, CSV download |

A SIMULATION banner is always visible (required by the rules).

## 9. Where we are

**Done and tested**
- [x] Synthetic data generator with look-alikes and hard cases (made harder after the first benchmark)
- [x] Features (three time windows, newest-first quick-out shares, time-ordered taint), scoring with reason codes, ring clustering
- [x] Evaluation with four baselines, seeds 101-105, two scenarios not used for tuning, ablation, reporting-rate sweep, hard-factor decomposition
- [x] Automated tests passing (Python 3.12 and 3.13)
- [x] Benchmark and analysis (`docs/results/v3_revised_scorecard/`; v2 kept as the "before this change" stage)
- [x] Dashboard (`app.py`)
- [x] README with the regenerated numbers
- [x] Deployed on Streamlit Community Cloud and tested in a browser
- [x] Lint and tests run on every push (GitHub Actions, Python 3.12 and 3.13)

**Left to do** (submission closes 10:00 AM IST, 20 December 2026)

| # | Task | How |
|---|---|---|
| 1 | Open the public link before judging | Test it on a second device; a broken deployment found late is the biggest risk |
| 2 | Record a backup demo | Script in section 11; a backup if the live link fails |
| 3 | Slides | Rehearse the deck against the outline in section 11 |
| 4 | Submit | Form from the WhatsApp channel; include problem ID FIN06; aim for 2+ hours before the deadline |

Also: learn the system (read sections 4-7, run the commands in section 12) and sleep; a
rested presenter scores better than one extra feature.

## 10. Optional improvements (only after the submission is safe)

Already done: the 72-hour window, the ML comparison (trained on seeds 1-5, tested on
101-105), time-ordered taint, and the newest-first quick-out shares (partly addressing
item 1 below).

| Priority | Idea | Why | Risk |
|---|---|---|---|
| 1 | Catch the remaining camouflaged and rented mules (ordinary salaried history); partly done by the quick-out change | Recall on `standard` for these kinds rose to 0.80 and 0.88 but is still below the 1.00 of fast, off-ramp and slow rings; under all hard factors small-amount rings are weakest (0.45) | Any retuning must use `standard` only, and `hard` is no longer fully held-out |
| 2 | Replace the salary assumption in M3 with something inferred from behaviour (regular credit of similar size from one source) | Removes a field the generator wrote | Needs testing; M3 is worth the precision shown in section 7 |
| 3 | Test on real labelled data | The only real validation | Needs a partner bank |
| 4 | UI polish | Presentation marks | Low |

These go on slide 7 ("If we had more time") as they are.

## 11. Presentation

**Slides (the organisers' recommended 7):**
1. **Problem:** mules move stolen money across banks; busy honest accounts look the same.
2. **Solution:** score how money moves through an account; explain every alert; find rings.
3. **Target users:** fraud analysts at banks and payment operators.
4. **Technical approach:** the pipeline in section 3, FIFO dwell, taint, the scoring table.
5. **Market and business potential:** fewer false alarms means less analyst time. **No
   external statistic is verified**: a second attempt to open the primary sources (FCA,
   BIS, PIB, RBIH, SWIFT, Streamlit docs) also failed from the build environment. Check
   the source before putting any figure on a slide. Do not quote: MuleHunter.AI accuracy
   (85, 90 or 95%) or bank counts, "95-98% false positives", "8.5 lakh mule accounts per
   CBI", "28 lakh complaints in 2025", any statement that 35% of fraud is reported (it is
   our assumption), or any claim that the prototype is privacy-preserving.
6. **Scalability and future scope:** features are per-account aggregations that can run
   incrementally; real deployment needs privacy-preserving sharing between banks.
7. **If we had more time:** section 10, plus testing on real labelled data.

**Demo script (about 3 minutes):**
1. Network tab: read the number of suspected rings shown for the chosen seed (do not
   quote a count from memory).
2. Alerts tab: open a top alert, read its reason codes aloud.
3. Evaluation tab (reveal ground truth): the simple baselines miss almost everything at
   the same alert count; say that the trained ML models are more accurate but need labels.
4. Move the threshold slider: show the trade-off live.
5. Switch to `hard`: "Recall drops from 0.95 to 0.86. We tested whether slow rings explain
   it; they do not. Camouflaged and rented mules are still below our other kinds, and
   small-amount rings are the weakest case under hard."

**Likely judge questions:**
- *Is the data real?* No, synthetic by rule; parameters are stated assumptions.
- *Did you tune on your own data?* Scorecard values were tuned on `standard` seeds 1-5.
  We then made the generator harder after seeing held-out results, and made one feature
  change (newest-first quick-out shares in R1 and R8) chosen on `standard` seeds 1-5 but
  after seeing `hard` and `shifted` results (both disclosed in section 7). No ramp
  values, points or thresholds were changed.
- *Why not ML?* The scorecard is explainable and needs no labels. The ML models are more
  accurate here (on `standard` recall 0.97 and 0.99 against 0.95), but are trained on
  labelled worlds from the same simulator.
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
| `muleguard/config.py` | All simulation assumptions and the three scenarios |
| `muleguard/generator.py` | The synthetic world |
| `muleguard/features.py` | FIFO dwell, newest-first quick-out shares, taint and the other features |
| `muleguard/scoring.py` | Signals, reductions, reason codes |
| `muleguard/evaluate.py` | Metrics, baselines, ring clustering, benchmark, ablation |
| `muleguard/pipeline.py`, `__main__.py`, `storage.py` | Glue, command line, CSV files |
| `dashboard/graph.py`, `app.py` | Network drawing and the dashboard |
| `tests/` | Automated tests |
| `.github/workflows/tests.yml`, `ruff.toml` | Lint and tests on every push |
| `docs/results/v1_original_worlds/`, `docs/results/v2_harder_worlds/`, `docs/results/v3_revised_scorecard/` | First (too easy), harder worlds with the frozen scorecard, and current (revised scorecard) benchmark outputs |

## 13. Limits to state openly

- Synthetic data only; nothing here is validated on real transactions.
- The first benchmark was too easy (precision 1.000, no false alarms); we made the
  generator harder afterwards, after seeing held-out results. We then changed one feature
  (newest-first quick-out shares), chosen on `standard` seeds 1-5 but after seeing `hard`
  and `shifted` results, so those scenarios are not clean held-out tests.
- Camouflaged and rented mules (ordinary salaried history) improved with that change but
  are still below the other kinds on `standard`; under all hard factors small-amount rings
  are weakest. The recall drop on `hard` is not explained by slow rings alone.
- The trained ML baselines are more accurate on this data and are flattered by training
  on the same simulator.
- M3 relies on the assumption that the bank can recognise salary credits.
- A ring that copies a payroll run (one hub paying ten or more mules) is caught only when
  a victim has reported a payment; without a report its mules are missed.
- The upload path shows the detector runs on data it did not generate. It has never been
  run on real bank data, so nothing is known about its accuracy there.
- The 35% reporting rate is a pure assumption.
- No external statistic is verified.
- Taint is pro-rata, so it is an indicator, not a forensic trace.
- The data and the rules share an author; the safeguards are in section 7.
- This is a simulation for learning, not financial or legal advice.
