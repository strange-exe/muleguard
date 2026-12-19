# CONTEXT: hand-over for a new chat

Paste or attach this file at the start of a new chat. It contains everything needed to
continue the project without the earlier conversation.

Snapshot taken: 19 December 2026, during the build. Submission closes **10:00 AM IST,
20 December**.

---

## 0. Read this first: where the files are

The work so far was done in a **temporary cloud session**. Its files are not on your
computer and are deleted when that session ends. A new chat starts with none of them
unless you do one of these:

1. Continue in the same session (files are still there), or
2. Download the project folder / push it to GitHub from that session, then attach or
   clone it in the new chat.

If the new chat has no files, it must rebuild from sections 4 to 6 of this document,
which are written to be sufficient for that. Attach `PLAN.md` as well if you have it.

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

## 3. Status at the time of this snapshot

Project root in the session: `/home/user/mule-detection`

| Item | State |
|---|---|
| Research (3 threads) and written review | Done: `docs/Mule detection plan review.md` |
| Virtual environment `.venv` with libraries | Done |
| Scaffolding: `requirements.txt`, `requirements-dev.txt`, `.gitignore`, `.streamlit/config.toml`, `.python-version` (3.12), `pytest.ini` | Done |
| `muleguard/features.py` + `tests/test_features.py` | Done, 18 tests pass, 0.29 s on 2,000 accounts / 100,000 transactions |
| `muleguard/config.py`, `generator.py`, `storage.py`, `tests/test_generator.py` | **Was still being written when this file was made. Check whether the files exist and whether `pytest tests/test_generator.py` passes before relying on them.** |
| `muleguard/scoring.py` | Not started |
| `muleguard/evaluate.py`, `pipeline.py`, `__main__.py` | Not started |
| `app.py`, `dashboard/graph.py` | Not started |
| `README.md`, updated `PLAN.md` | Not started |
| Git repository, GitHub push, deployment | Not started (no git repo exists yet) |

Installed versions (also pinned in `requirements.txt`): streamlit 1.68.0, pandas 3.1.2,
numpy 2.5.5, networkx 3.7, plotly 7.2.0, scikit-learn 1.10.0, pytest 9.2.0.
Development ran on Python 3.13; the deployment target is **Python 3.12, which has not
been tested yet**.

Commands (Linux session; on Windows use `.\.venv\Scripts\python.exe`):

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
.venv/bin/python -m streamlit run app.py
```

(The `muleguard` commands and `app.py` do not exist yet.)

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
