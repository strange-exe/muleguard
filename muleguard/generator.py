"""Synthetic world generator: legitimate accounts (with look-alikes) plus mule rings.

How it works, in four steps:
1. Plan the mule rings (how many mules, which levels) so we know how many accounts are mules.
2. Create all accounts with shuffled random ids, a bank and an opening date.
3. Simulate legitimate behaviour (salaries, shopping, rent, payroll, remittances, settlement,
   plus the honest fast-forwarders that look most like mules: savings-circle organisers,
   small traders and one-off large pass-throughs).
4. Simulate each ring as a time-ordered event queue, so every mule only forwards money it
   has already received (causally valid flows).

Times are kept internally as float hours since the start of the window and converted to
timestamps at the end. Only `numpy.random.default_rng(seed)` is used, so a (scenario, seed)
pair always gives the same world.
"""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import SimConfig, get_config

LEGIT_ROLES = ("regular", "merchant", "payroll", "remitter", "landlord", "student", "pooler", "trader")
MULE_ROLES = ("collector", "layer", "cashout")


@dataclass
class World:
    """Everything the simulator produces. Detector code may only read accounts + transactions."""

    accounts: pd.DataFrame
    transactions: pd.DataFrame
    labels: pd.DataFrame
    txn_labels: pd.DataFrame
    scenario: str
    seed: int
    start: pd.Timestamp
    end: pd.Timestamp


@dataclass
class _Ring:
    """Internal plan of one ring. levels[0] = collectors, levels[-1] = exits."""

    ring_id: int
    kind: str
    levels: list[list[int]]
    edges: dict[int, list[int]] = field(default_factory=dict)
    start_day: int = 0
    cut: dict[int, float] = field(default_factory=dict)
    exchange: str = ""

    @property
    def members(self) -> list[int]:
        return [a for level in self.levels for a in level]

    @property
    def exits(self) -> list[int]:
        return self.levels[-1]


def _floor2(x: float) -> float:
    """Round DOWN to paise so a mule never sends more than it holds."""
    return float(np.floor(x * 100.0 + 1e-6) / 100.0)


class _WorldBuilder:
    """Holds the random generator and the growing list of transactions."""

    def __init__(self, cfg: SimConfig, seed: int) -> None:
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.horizon = cfg.n_days * 24.0
        # transaction columns (parallel lists are fast and simple)
        self.src: list[str] = []
        self.dst: list[str] = []
        self.t: list[float] = []
        self.amount: list[float] = []
        self.channel: list[str] = []
        self.ring: list[int] = []
        self.reported: list[bool] = []
        self.purpose: list[str] = []  # internal only: used to pick mistaken reports
        self.atm_day_total: dict[tuple[int, int], float] = {}
        self.passthrough_accounts: set[int] = set()  # internal only (tests/diagnostics)

    # ------------------------------------------------------------------ helpers
    def _add(self, src: str, dst: str, t: float, amount: float, channel: str,
             ring: int = -1, reported: bool = False, purpose: str = "") -> None:
        amount = round(float(amount), 2)
        if amount <= 0:
            return
        self.src.append(src)
        self.dst.append(dst)
        self.t.append(float(t))
        self.amount.append(amount)
        self.channel.append(channel)
        self.ring.append(ring)
        self.reported.append(reported)
        self.purpose.append(purpose)

    def _channel(self, amount: float, bulk: bool = False) -> str:
        """UPI only up to the UPI limit; larger or bulk transfers use IMPS/NEFT."""
        r = self.rng.random()
        if amount > self.cfg.upi_limit:
            return "NEFT" if r < (0.7 if bulk else 0.4) else "IMPS"
        if bulk:
            return "NEFT" if r < 0.6 else "IMPS"
        return "UPI" if r < self.cfg.upi_share_small else "IMPS"

    def _daytime(self, day: int) -> float:
        """A time on `day` during waking hours (people mostly pay between 07:00 and 23:00)."""
        return day * 24.0 + self.rng.uniform(7.0, 23.0)

    def _lognormal(self, median: float, sigma: float, lo: float, hi: float) -> float:
        return round(float(np.clip(median * np.exp(sigma * self.rng.normal()), lo, hi)), 2)

    def _pick(self, items: list, p: np.ndarray | None = None):
        return items[int(self.rng.choice(len(items), p=p))]

    def _structure(self, amount: float) -> list[float]:
        """Split an amount into pieces just below a round threshold (only in `shifted`).

        Why: structuring (staying under a reporting/scrutiny amount) is a known evasion
        mechanism; we add it so the held-out scenario differs in mechanism, not only in rates.
        """
        thr = self.cfg.structuring_threshold
        if thr is None or amount < thr:
            return [amount]
        pieces, remaining = [], amount
        while remaining >= thr:
            piece = _floor2(thr * self.rng.uniform(0.95, 0.999))
            pieces.append(piece)
            remaining = round(remaining - piece, 2)
        if remaining > 0:
            pieces.append(remaining)
        return pieces

    # ------------------------------------------------------------------ step 1: plan rings
    def plan_rings(self) -> list[_Ring]:
        """Decide ring shapes before accounts exist, so we know how many mules we need."""
        cfg, rng = self.cfg, self.rng
        rings: list[_Ring] = []
        next_idx = 0
        ring_id = 0
        for kind, count in cfg.ring_kinds.items():
            for _ in range(count):
                n_coll = int(rng.integers(cfg.collectors_per_ring[0], cfg.collectors_per_ring[1] + 1))
                n_levels = int(rng.integers(cfg.layer_levels[0], cfg.layer_levels[1] + 1))
                widths = [n_coll] + [int(rng.integers(1, cfg.max_split + 1)) for _ in range(n_levels)]
                exits_hi = 1 if kind == "small" else cfg.exits_per_ring[1]
                widths.append(int(rng.integers(cfg.exits_per_ring[0], exits_hi + 1)))
                levels = []
                for w in widths:
                    levels.append(list(range(next_idx, next_idx + w)))
                    next_idx += w
                lo, hi = cfg.rented_start_day if kind == "rented" else cfg.ring_start_day
                if kind == "slow":
                    hi = min(hi, 12)  # slow rings need time to finish inside the window
                ring = _Ring(ring_id, kind, levels, start_day=int(rng.integers(lo, hi + 1)))
                ring.edges = self._ring_edges(levels)
                ring.cut = {m: float(rng.uniform(*cfg.mule_cut)) for m in ring.members}
                ring.exchange = f"EXT_EXCHANGE_{int(rng.integers(1, cfg.n_ext_exchanges + 1))}"
                rings.append(ring)
                ring_id += 1
        return rings

    def _ring_edges(self, levels: list[list[int]]) -> dict[int, list[int]]:
        """Who pays whom inside a ring. Every mule gets a payer; every payer has 1..max_split payees.

        Two payers may share a payee, which is how split money re-merges.
        """
        edges: dict[int, list[int]] = {a: [] for level in levels for a in level}
        for parents, children in zip(levels[:-1], levels[1:], strict=True):
            for c in children:                               # every child must receive something
                edges[self._pick(parents)].append(c)
            for p in parents:                                # every parent must send somewhere
                n_targets = int(self.rng.integers(1, min(self.cfg.max_split, len(children)) + 1))
                for c in self.rng.permutation(children)[:n_targets]:
                    if int(c) not in edges[p]:
                        edges[p].append(int(c))
        return edges

    # ------------------------------------------------------------------ step 2: accounts
    def make_accounts(self, rings: list[_Ring]) -> None:
        """Create roles, random ids, banks and opening dates. Mules use indices 0..M-1."""
        cfg, rng = self.cfg, self.rng
        n_mules = sum(len(r.members) for r in rings)
        n_legit = cfg.n_accounts - n_mules
        shares = {"merchant": cfg.merchant_share, "payroll": cfg.payroll_share,
                  "remitter": cfg.remitter_share, "landlord": cfg.landlord_share,
                  "student": cfg.student_share, "pooler": cfg.pooler_share,
                  "trader": cfg.trader_share}
        legit_roles: list[str] = []
        for role, share in shares.items():
            legit_roles += [role] * int(round(share * n_legit))
        legit_roles += ["regular"] * (n_legit - len(legit_roles))

        self.role = [""] * n_mules + legit_roles
        self.ring_of = np.full(cfg.n_accounts, -1, dtype=np.int64)
        self.kind_of = [""] * cfg.n_accounts
        for ring in rings:
            for depth, level in enumerate(ring.levels):
                role = "collector" if depth == 0 else ("cashout" if depth == len(ring.levels) - 1 else "layer")
                for a in level:
                    self.role[a] = role
                    self.ring_of[a] = ring.ring_id
                    self.kind_of[a] = ring.kind

        # Random, unique ids: the number says nothing about role, bank or creation order.
        numbers = rng.choice(np.arange(100_000, 1_000_000), size=cfg.n_accounts, replace=False)
        self.ids = [f"AC{int(n):06d}" for n in numbers]

        weights = np.asarray(cfg.bank_weights) / np.sum(cfg.bank_weights)
        self.bank = [cfg.banks[int(i)] for i in rng.choice(len(cfg.banks), size=cfg.n_accounts, p=weights)]
        for ring in rings:                                   # mules hop across banks on purpose
            prev_banks: set[str] = set()
            for level in ring.levels:
                options = [b for b in cfg.banks if b not in prev_banks] or list(cfg.banks)
                for a in level:
                    self.bank[a] = self._pick(options)
                prev_banks = {self.bank[a] for a in level}

        self.age_days = np.array([self._age_for(a) for a in range(cfg.n_accounts)])
        self.by_role = {r: [i for i, x in enumerate(self.role) if x == r] for r in LEGIT_ROLES + MULE_ROLES}

    def _age_for(self, a: int) -> float:
        """Account age in days at the window start. Not a perfect separator by design."""
        cfg, rng = self.cfg, self.rng
        role, kind = self.role[a], self.kind_of[a]
        if kind == "rented":
            return rng.uniform(365, 6 * 365)                 # rented = old, established accounts
        if role in MULE_ROLES:
            new = rng.random() < cfg.mule_new_account_share
            return rng.uniform(3, 120) if new else rng.uniform(120, 900)
        new_share = {"student": cfg.student_new_account_share,
                     "trader": cfg.trader_new_account_share}.get(role, cfg.legit_new_account_share)
        return rng.uniform(5, 180) if rng.random() < new_share else rng.uniform(180, 8 * 365)

    # ------------------------------------------------------------------ step 3: legitimate activity
    def legit_activity(self, rings: list[_Ring]) -> None:
        cfg, rng = self.cfg, self.rng
        R = self.by_role
        self.merchant_weights = rng.lognormal(0.0, 0.7, size=len(R["merchant"]))  # a few very busy shops
        self.merchant_weights /= self.merchant_weights.sum()

        # Earners have a salary. Rented/camouflaged mules get ordinary cover activity too,
        # and so does a share of other recruited mules who simply lend their own account.
        earners = R["regular"] + R["remitter"] + R["landlord"] + R["pooler"]
        cover_until: dict[int, float] = {}
        self.salaried_mules: set[int] = set()
        for ring in rings:
            for m in ring.members:
                if ring.kind == "rented":
                    cover_until[m] = ring.start_day * 24.0   # ordinary history, then rented out
                elif ring.kind == "camouflaged":
                    cover_until[m] = self.horizon            # ordinary life all month long
                elif rng.random() < cfg.mule_salaried_share:
                    cover_until[m] = self.horizon            # an ordinary earner lending the account
                    self.salaried_mules.add(m)

        salaries = self._salaries(earners, list(cover_until), cover_until)
        self._remittances(salaries)
        for a in earners:
            self._everyday_spending(a, cfg.spend_per_day, 0.0, self.horizon, purpose="purchase")
            self._bills(a, 0.0, self.horizon)
            self._cash_and_crypto(a, 0.0, self.horizon)
            if rng.random() < cfg.other_income_share:
                for _ in range(int(rng.integers(1, 3))):
                    amt = self._lognormal(5_000, 0.8, 200, 80_000)
                    self._add(f"EXT_OTHER_{int(rng.integers(1, cfg.n_ext_other + 1))}", self.ids[a],
                              self._daytime(int(rng.integers(cfg.n_days))), amt, self._channel(amt))
        for a, until in cover_until.items():
            ordinary = self.kind_of[a] == "rented" or a in self.salaried_mules
            rate = cfg.spend_per_day if ordinary else cfg.camouflage_spend_per_day
            self._everyday_spending(a, rate, 0.0, until, purpose="cover_purchase")
            self._bills(a, 0.0, until)
        self._students()
        self._rent()
        self._payroll_bills()
        self._savings_circles()
        self._traders()
        self._one_off_passthroughs()
        self._merchant_settlement()   # last: settlement sweeps what shops actually received

    def _salaries(self, earners: list[int], cover: list[int],
                  cover_until: dict[int, float]) -> list[tuple[int, float, float]]:
        """Monthly salaries from external employers or in-network payroll accounts.

        Payroll accounts are the 'fast fan-out of large sums' look-alike: a big deposit
        from an external funder, then salaries out within hours.
        """
        cfg, rng = self.cfg, self.rng
        payrolls = self.by_role["payroll"]
        via_payroll = [a for a in earners if payrolls and rng.random() < cfg.payroll_paid_share]
        via_payroll_set = set(via_payroll)
        events: list[tuple[int, float, float]] = []   # (account, time, amount)

        # External employers pay directly (NEFT/IMPS) on their payday.
        ext_paydays = rng.integers(0, 5, size=cfg.n_ext_employers + 1)
        for a in [e for e in earners if e not in via_payroll_set] + cover:
            emp = int(rng.integers(1, cfg.n_ext_employers + 1))
            day = int(ext_paydays[emp])
            t = day * 24.0 + rng.uniform(9, 14)
            if t >= cover_until.get(a, self.horizon):
                continue
            amt = self._lognormal(cfg.salary_median, cfg.salary_sigma, 12_000, 300_000)
            self._add(f"EXT_EMPLOYER_{emp}", self.ids[a], t, amt, self._channel(amt, bulk=True))
            events.append((a, t, amt))

        # Payroll accounts: funded, then pay employees within hours.
        employees: dict[int, list[int]] = {p: [] for p in payrolls}
        for a in via_payroll:
            employees[self._pick(payrolls)].append(a)
        for p, staff in employees.items():
            if not staff:
                continue
            pay = {a: self._lognormal(cfg.salary_median, cfg.salary_sigma, 12_000, 300_000) for a in staff}
            runs = [int(rng.integers(0, 5))]
            if rng.random() < cfg.payroll_biweekly_share:
                runs.append(runs[0] + 15)
            funder = f"EXT_EMPLOYER_{int(rng.integers(1, cfg.n_ext_employers + 1))}"
            for day in runs:
                share = 1.0 / len(runs)
                total = sum(pay.values()) * share
                t_fund = day * 24.0 + rng.uniform(8, 11)
                fund = round(total * rng.uniform(1.005, 1.03), 2)   # small buffer stays in the account
                self._add(funder, self.ids[p], t_fund, fund, self._channel(fund, bulk=True))
                t_pay = t_fund + rng.uniform(*cfg.payroll_payout_delay_hours)
                for a in staff:
                    amt = round(pay[a] * share, 2)
                    t_pay += rng.uniform(0.005, 0.05)            # salaries go out seconds-minutes apart
                    self._add(self.ids[p], self.ids[a], t_pay, amt, self._channel(amt, bulk=True))
                    events.append((a, t_pay, amt))
        return events

    def _remittances(self, salaries: list[tuple[int, float, float]]) -> None:
        """Remitters forward 70-90% of salary to family within hours (mule look-alike)."""
        cfg, rng = self.cfg, self.rng
        remitters = set(self.by_role["remitter"])
        regulars = self.by_role["regular"]
        for a, t, amt in salaries:
            if a not in remitters:
                continue
            total = amt * rng.uniform(*cfg.remit_fraction)
            n = int(rng.integers(1, 3))
            parts = rng.dirichlet(np.full(n, 3.0)) * total
            t_send = t + rng.uniform(*cfg.remit_delay_hours)
            for part in parts:
                if rng.random() < 0.6:
                    dst = f"EXT_OTHER_{int(rng.integers(1, cfg.n_ext_other + 1))}"
                else:
                    dst = self.ids[self._pick(regulars)]           # family member, often another bank
                part = _floor2(part)
                self._add(self.ids[a], dst, t_send, part, self._channel(part))
                t_send += rng.uniform(0.02, 0.5)

    def _everyday_spending(self, a: int, per_day: float, t_lo: float, t_hi: float, purpose: str) -> None:
        """Small payments to shops, friends (bill splits) and outside accounts."""
        cfg, rng = self.cfg, self.rng
        if t_hi <= t_lo:
            return
        days = (t_hi - t_lo) / 24.0
        merchants, students, regulars = self.by_role["merchant"], self.by_role["student"], self.by_role["regular"]
        for _ in range(int(rng.poisson(per_day * days))):
            t = rng.uniform(t_lo, t_hi)
            t = np.floor(t / 24.0) * 24.0 + rng.uniform(7.0, 23.0)  # keep it in waking hours
            if t >= t_hi:
                continue
            r = rng.random()
            if r < cfg.merchant_spend_share:
                dst = self.ids[merchants[int(rng.choice(len(merchants), p=self.merchant_weights))]]
                amt, p = self._lognormal(350, 1.0, 10, 20_000), purpose
            elif r < cfg.merchant_spend_share + cfg.peer_spend_share:
                pool = students if rng.random() < cfg.peer_to_student_share else regulars
                dst = self.ids[self._pick(pool)]
                if dst == self.ids[a]:
                    continue
                amt, p = self._lognormal(600, 0.8, 50, 10_000), "peer"
            else:
                dst = f"EXT_OTHER_{int(rng.integers(1, cfg.n_ext_other + 1))}"
                amt, p = self._lognormal(1_500, 0.9, 50, 60_000), "other"
            self._add(self.ids[a], dst, t, amt, self._channel(amt), purpose=p)

    def _bills(self, a: int, t_lo: float, t_hi: float) -> None:
        cfg, rng = self.cfg, self.rng
        for _ in range(int(rng.integers(1, 5))):
            t = self._daytime(int(rng.integers(cfg.n_days)))
            if t_lo <= t < t_hi:
                amt = self._lognormal(1_200, 0.7, 150, 15_000)
                self._add(self.ids[a], f"EXT_BILLER_{int(rng.integers(1, cfg.n_ext_billers + 1))}",
                          t, amt, self._channel(amt))

    def _cash_and_crypto(self, a: int, t_lo: float, t_hi: float) -> None:
        """Ordinary ATM use and occasional crypto buys, so these exits are not a perfect giveaway."""
        cfg, rng = self.cfg, self.rng
        if rng.random() < cfg.legit_atm_share:
            for _ in range(int(rng.integers(1, 5))):
                t = self._daytime(int(rng.integers(cfg.n_days)))
                if t_lo <= t < t_hi:
                    self._add(self.ids[a], "CASH", t, 500.0 * int(rng.integers(2, 21)), "ATM")
        if rng.random() < cfg.legit_crypto_share:
            for _ in range(int(rng.integers(1, 3))):
                t = self._daytime(int(rng.integers(cfg.n_days)))
                if t_lo <= t < t_hi:
                    amt = self._lognormal(8_000, 0.9, 1_000, 50_000)
                    self._add(self.ids[a], f"EXT_EXCHANGE_{int(rng.integers(1, cfg.n_ext_exchanges + 1))}",
                              t, amt, "CRYPTO")

    def _students(self) -> None:
        """Pocket money from a parent, plus shopping. Bill splits arrive via peers' spending."""
        cfg, rng = self.cfg, self.rng
        regulars = self.by_role["regular"]
        for s in self.by_role["student"]:
            parent = self._pick(regulars)
            for _ in range(int(rng.integers(1, 3))):
                amt = self._lognormal(6_000, 0.5, 1_000, 25_000)
                self._add(self.ids[parent], self.ids[s], self._daytime(int(rng.integers(cfg.n_days))),
                          amt, self._channel(amt), purpose="peer")
            self._everyday_spending(s, cfg.student_spend_per_day, 0.0, self.horizon, purpose="purchase")
            self._cash_and_crypto(s, 0.0, self.horizon)

    def _rent(self) -> None:
        """Renters pay landlords early in the month; landlords pay a loan EMI a few days later."""
        cfg, rng = self.cfg, self.rng
        landlords = self.by_role["landlord"]
        if not landlords:
            return
        received = dict.fromkeys(landlords, 0.0)
        last_rent = dict.fromkeys(landlords, 0.0)
        for a in self.by_role["regular"]:
            if rng.random() >= cfg.renter_share:
                continue
            lord = self._pick(landlords)
            t = self._daytime(int(rng.integers(0, 6)))
            amt = self._lognormal(15_000, 0.4, 6_000, 60_000)
            self._add(self.ids[a], self.ids[lord], t, amt, self._channel(amt), purpose="rent")
            received[lord] += amt
            last_rent[lord] = max(last_rent[lord], t)
        for lord in landlords:
            if received[lord] > 0:
                emi = _floor2(received[lord] * rng.uniform(*cfg.landlord_emi_fraction))
                t = last_rent[lord] + rng.uniform(24, 120)
                self._add(self.ids[lord], f"EXT_BILLER_{int(rng.integers(1, cfg.n_ext_billers + 1))}",
                          t, emi, self._channel(emi, bulk=True))

    def _payroll_bills(self) -> None:
        for p in self.by_role["payroll"]:
            self._bills(p, 0.0, self.horizon)

    # ------------------------------------------------------------------ honest fast-forwarders
    def _log_uniform(self, lo: float, hi: float) -> float:
        """Amounts spread evenly on a log scale: as many Rs 2k-5k as Rs 20k-50k payments."""
        return round(float(np.exp(self.rng.uniform(np.log(lo), np.log(hi)))), 2)

    def _ext_other(self) -> str:
        return f"EXT_OTHER_{int(self.rng.integers(1, self.cfg.n_ext_other + 1))}"

    def _savings_circles(self) -> None:
        """Savings-circle organisers ("pooler"): collect instalments, pay the pot to one member.

        Why it is hard: many in-network payers, cross-bank, and most of the money leaves
        within a day, while salary is only a small part of the organiser's inflow.
        """
        cfg, rng = self.cfg, self.rng
        regulars = self.by_role["regular"]
        for p in self.by_role["pooler"]:
            pool = [r for r in regulars if r != p]
            n_mem = min(int(rng.integers(cfg.pooler_members[0], cfg.pooler_members[1] + 1)), len(pool))
            if n_mem < 2:
                continue
            members = [pool[int(i)] for i in rng.choice(len(pool), size=n_mem, replace=False)]
            instalment = round(float(rng.uniform(*cfg.pooler_contribution)), -2)  # fixed, round amount
            n_cycles = int(rng.integers(cfg.pooler_cycles[0], cfg.pooler_cycles[1] + 1))
            winners = list(rng.permutation(n_mem))
            day = int(rng.integers(0, 10))
            for cycle in range(n_cycles):
                if cycle > 0:
                    day += int(rng.integers(12, 17))     # roughly a fortnightly second draw
                collect = int(rng.integers(cfg.pooler_collect_days[0], cfg.pooler_collect_days[1] + 1))
                pot, last = 0.0, 0.0
                for m in members:
                    t = self._daytime(day + int(rng.integers(0, collect)))
                    amt = round(instalment * rng.uniform(0.98, 1.0), 2)  # some pay a little short
                    self._add(self.ids[m], self.ids[p], t, amt, self._channel(amt), purpose="pool")
                    pot += amt
                    last = max(last, t)
                payout = _floor2(pot * (1.0 - rng.uniform(*cfg.pooler_commission)))
                winner = members[int(winners[cycle % n_mem])]
                t_pay = last + rng.uniform(*cfg.pooler_payout_delay_hours)
                self._add(self.ids[p], self.ids[winner], t_pay, payout, self._channel(payout))

    def _traders(self) -> None:
        """Small traders / freelancers on a personal account ("trader"): no salary,
        customer payments in, most of it paid on to a supplier within a day or two."""
        cfg, rng = self.cfg, self.rng
        regulars, merchants, traders = self.by_role["regular"], self.by_role["merchant"], self.by_role["trader"]
        for a in traders:
            suppliers: list[str] = []
            for _ in range(int(rng.integers(1, 3))):
                in_net = [x for x in merchants + traders if x != a]
                if in_net and rng.random() < cfg.trader_in_network_supplier_share:
                    suppliers.append(self.ids[self._pick(in_net)])
                else:
                    suppliers.append(self._ext_other())
            sales: list[tuple[float, float]] = []
            for _ in range(int(rng.integers(cfg.trader_customers[0], cfg.trader_customers[1] + 1))):
                t = self._daytime(int(rng.integers(cfg.n_days)))
                amt = self._log_uniform(*cfg.trader_sale_amount)
                if rng.random() < cfg.trader_external_customer_share:
                    self._add(self._ext_other(), self.ids[a], t, amt, self._channel(amt), purpose="sale")
                else:
                    self._add(self.ids[self._pick(regulars)], self.ids[a], t, amt, self._channel(amt),
                              purpose="sale")
                sales.append((t, amt))
            sales.sort()
            # Pay suppliers in batches: the first unpaid sale starts a clock; when it runs
            # out, a share of everything received since the last payment goes to a supplier.
            frac = rng.uniform(*cfg.trader_forward_fraction)
            withdraws = rng.random() < cfg.trader_atm_share
            i = 0
            while i < len(sales):
                t_pay = sales[i][0] + rng.uniform(*cfg.trader_forward_delay_hours)
                batch = 0.0
                while i < len(sales) and sales[i][0] < t_pay:
                    batch += sales[i][1]
                    i += 1
                amt = _floor2(batch * frac)
                self._add(self.ids[a], self._pick(suppliers), t_pay, amt, self._channel(amt))
                if withdraws:
                    # cash for running costs and living, taken from the margin kept back
                    margin_cash = batch * (1 - frac) * rng.uniform(*cfg.trader_cash_fraction)
                    cash = 500.0 * min(int(margin_cash // 500), int(cfg.atm_withdrawal_cap // 500))
                    if cash > 0:
                        self._add(self.ids[a], "CASH", t_pay + rng.uniform(0.2, 6.0), cash, "ATM")
            self._everyday_spending(a, cfg.trader_spend_per_day, 0.0, self.horizon, purpose="purchase")
            self._bills(a, 0.0, self.horizon)
            self._cash_and_crypto(a, 0.0, self.horizon)

    def _one_off_passthroughs(self) -> None:
        """A few ordinary accounts receive one large sum (loan, sale proceeds, family money)
        and send almost all of it on within a day, often to another bank or partly as cash."""
        cfg, rng = self.cfg, self.rng
        regulars = self.by_role["regular"]
        n = int(round(cfg.passthrough_share * len(regulars)))
        if n == 0 or len(regulars) < 3:
            return
        chosen = [regulars[int(i)] for i in rng.choice(len(regulars), size=n, replace=False)]
        self.passthrough_accounts = set(chosen)
        for a in chosen:
            amt = self._log_uniform(*cfg.passthrough_amount)
            t = self._daytime(int(rng.integers(0, cfg.n_days - 1)))
            if rng.random() < cfg.passthrough_in_network_source_share:
                src = self.ids[self._pick([r for r in regulars if r != a])]
            else:
                src = self._ext_other()
            self._add(src, self.ids[a], t, amt, self._channel(amt, bulk=True))
            to_send = _floor2(amt * rng.uniform(*cfg.passthrough_forward_fraction))
            t_out = t + rng.uniform(*cfg.passthrough_delay_hours)
            if rng.random() < cfg.passthrough_cash_share:
                for _ in range(int(rng.integers(1, 4))):      # under the per-withdrawal cap, same day
                    cash = 500.0 * int(rng.integers(10, int(cfg.atm_withdrawal_cap // 500) + 1))
                    cash = min(cash, 500.0 * int(to_send * 0.5 // 500))
                    if cash <= 0:
                        break
                    t_out += rng.uniform(0.05, 0.5)
                    self._add(self.ids[a], "CASH", t_out, cash, "ATM")
                    to_send = round(to_send - cash, 2)
            other_bank = [r for r in regulars if self.bank[r] != self.bank[a]]
            if other_bank and rng.random() < 0.5:
                dst = self.ids[self._pick(other_bank)]        # e.g. a relative or seller at another bank
            else:
                dst = self._ext_other()                       # e.g. a dealer or builder outside the network
            self._add(self.ids[a], dst, t_out + rng.uniform(0.02, 0.5), to_send, self._channel(to_send, bulk=True))

    def _merchant_settlement(self) -> None:
        """Shops sweep receipts out nightly or weekly (the 'fast pass-through' look-alike)."""
        cfg, rng = self.cfg, self.rng
        t_arr = np.asarray(self.t)
        dst_arr = np.asarray(self.dst, dtype=object)
        amt_arr = np.asarray(self.amount)
        for m in self.by_role["merchant"]:
            mask = dst_arr == self.ids[m]
            times, amts = t_arr[mask], amt_arr[mask]
            nightly = rng.random() < cfg.nightly_settler_share
            period = 1 if nightly else 7
            offset = 0 if nightly else int(rng.integers(0, 7))
            settle_to = f"EXT_OTHER_{int(rng.integers(1, cfg.n_ext_other + 1))}"  # owner's/acquirer's account
            prev_cut = 0.0
            for day in range(offset, cfg.n_days, period):
                cut = day * 24.0 + 23.0 + rng.uniform(0.0, 0.9)
                got = amts[(times >= prev_cut) & (times < cut)].sum()
                prev_cut = cut
                if got > 0:
                    amt = _floor2(got * rng.uniform(*cfg.settle_fraction))
                    self._add(self.ids[m], settle_to, cut + 0.01, amt, self._channel(amt, bulk=True))
            self._bills(m, 0.0, self.horizon)

    # ------------------------------------------------------------------ step 4: mule rings
    def mule_activity(self, rings: list[_Ring]) -> None:
        cfg, rng = self.cfg, self.rng
        # Victims are ordinary people; each belongs to at most one ring.
        victim_pool = list(rng.permutation(self.by_role["regular"]))
        for ring in rings:
            payments = self._victim_payments(ring, victim_pool, ring.levels[0])
            if (cfg.reuse_layer_as_collector_prob > 0 and len(ring.levels) > 2
                    and rng.random() < cfg.reuse_layer_as_collector_prob):
                # A layer mule also collects directly from a second, smaller set of victims.
                payments += self._victim_payments(ring, victim_pool, [self._pick(ring.levels[1])], n=(3, 8))
            self._simulate_ring(ring, payments)

    def _victim_payments(self, ring: _Ring, pool: list, entries: list[int],
                         n: tuple[int, int] | None = None) -> list[tuple[float, int, int, float, bool]]:
        """Victims pay entry mules; a victim who reports flags all their payments."""
        cfg, rng = self.cfg, self.rng
        if n is None:
            n = cfg.small_victims_per_ring if ring.kind == "small" else cfg.victims_per_ring
        n_victims = int(rng.integers(n[0], n[1] + 1))
        span = int(rng.integers(cfg.victim_span_days[0], cfg.victim_span_days[1] + 1))
        out = []
        for i in range(n_victims):
            victim = int(pool.pop())
            entry = entries[i % len(entries)]                 # every collector gets victims
            reported = bool(rng.random() < cfg.report_rate)
            n_pay = 2 if rng.random() < cfg.repeat_victim_share else 1
            t = self._daytime(ring.start_day + int(rng.integers(0, span)))
            for _ in range(n_pay):
                if ring.kind == "small":
                    amt = round(float(rng.uniform(*cfg.small_victim_amount)), 2)
                else:
                    amt = self._lognormal(cfg.victim_amount_median, cfg.victim_amount_sigma, 2_000, 250_000)
                for piece in self._structure(amt):
                    out.append((t, victim, entry, piece, reported))
                    t += rng.uniform(0.02, 0.2)
                t += rng.uniform(1.0, 48.0)                   # follow-up "fee" payment later
        return out

    def _simulate_ring(self, ring: _Ring, payments: list[tuple[float, int, int, float, bool]]) -> None:
        """Event-driven money flow. A mule's sweep only moves what has already arrived.

        Events are (time, seq, kind, account, amount). On 'credit' the balance grows and a
        sweep is scheduled after a kind-specific hold; on 'sweep' the mule keeps its cut and
        forwards (or withdraws) the rest. Because sweeps happen strictly after credits, the
        running balance can never go negative.
        """
        rng = self.rng
        seq = itertools.count()
        heap: list[tuple[float, int, str, int, float]] = []
        for t, victim, entry, amt, reported in payments:
            self._add(self.ids[victim], self.ids[entry], t, amt, self._channel(amt),
                      ring=ring.ring_id, reported=reported, purpose="victim")
            heapq.heappush(heap, (t, next(seq), "credit", entry, amt))

        cfg = self.cfg
        balance = dict.fromkeys(ring.members, 0.0)
        kept = dict.fromkeys(ring.members, 0.0)
        pending = dict.fromkeys(ring.members, False)
        exits = set(ring.exits)
        lo, hi = cfg.hop_delay_hours[ring.kind]
        while heap:
            t, _, event, acct, amt = heapq.heappop(heap)
            if event == "credit":
                balance[acct] += amt
                if not pending[acct]:
                    pending[acct] = True
                    heapq.heappush(heap, (t + rng.uniform(lo, hi), next(seq), "sweep", acct, 0.0))
                continue
            pending[acct] = False
            available = balance[acct] - kept[acct]
            keep = round(available * ring.cut[acct], 2)
            kept[acct] += keep
            to_move = _floor2(available - keep)
            if event == "sweep" and rng.random() < cfg.mule_slow_hop_share:
                # Slow hop: forward only part now and hold the rest several times longer.
                # The cut is taken again on the held remainder (a slightly bigger fee).
                to_move = _floor2(to_move * rng.uniform(*cfg.mule_slow_hop_prompt_fraction))
                pending[acct] = True
                delay = rng.uniform(lo, hi) * rng.uniform(*cfg.mule_slow_hop_factor)
                heapq.heappush(heap, (t + delay, next(seq), "late_sweep", acct, 0.0))
                if to_move <= 0:
                    continue
            if acct in exits:
                moved = self._cash_out(ring, acct, t, to_move)
            else:
                moved = self._forward(ring, acct, t, to_move, heap, seq)
            balance[acct] = round(balance[acct] - moved, 2)

    def _forward(self, ring: _Ring, acct: int, t: float, total: float, heap: list, seq) -> float:
        """Split money over this mule's next-level targets; returns the amount actually sent."""
        rng = self.rng
        targets = ring.edges[acct]
        weights = rng.dirichlet(np.full(len(targets), 2.0))
        sent = 0.0
        t_send = t
        for target, w in zip(targets, weights, strict=True):
            for piece in self._structure(_floor2(total * w)):
                if piece <= 0:
                    continue
                t_send += rng.uniform(1.0, 10.0) / 60.0          # 1-10 minutes between transfers
                self._add(self.ids[acct], self.ids[target], t_send, piece, self._channel(piece), ring=ring.ring_id)
                heapq.heappush(heap, (t_send, next(seq), "credit", target, piece))
                sent += piece
        return round(sent, 2)

    def _cash_out(self, ring: _Ring, acct: int, t: float, total: float) -> float:
        """Exit: ATM chunks under per-withdrawal and daily caps, or crypto for off-ramp rings."""
        cfg, rng = self.cfg, self.rng
        moved, t_cur = 0.0, t
        if ring.kind == "offramp":
            remaining = total
            while remaining > 0:
                chunk = min(remaining, _floor2(cfg.crypto_chunk_cap * rng.uniform(0.6, 1.0)))
                for piece in self._structure(chunk):
                    t_cur += rng.uniform(2.0, 30.0) / 60.0
                    self._add(self.ids[acct], ring.exchange, t_cur, piece, "CRYPTO", ring=ring.ring_id)
                    moved += piece
                remaining = round(remaining - chunk, 2)
            return round(moved, 2)

        remaining = total
        while remaining >= 500:
            max_notes = int(cfg.atm_withdrawal_cap // 500)            # chunk is a multiple of Rs 500
            notes = int(rng.integers(max_notes // 2, max_notes + 1))  # 50-100% of the per-withdrawal cap
            chunk = 500.0 * min(int(remaining // 500), notes)
            t_cur += rng.uniform(3.0, 20.0) / 60.0
            day = int(t_cur // 24)
            if self.atm_day_total.get((acct, day), 0.0) + chunk > cfg.atm_daily_cap:
                t_cur = (day + 1) * 24.0 + rng.uniform(7.0, 11.0)  # wait for tomorrow's limit
                continue
            self.atm_day_total[(acct, day)] = self.atm_day_total.get((acct, day), 0.0) + chunk
            self._add(self.ids[acct], "CASH", t_cur, chunk, "ATM", ring=ring.ring_id)
            moved += chunk
            remaining -= chunk
        return round(moved, 2)

    # ------------------------------------------------------------------ mistaken reports + output
    def mistaken_reports(self) -> None:
        """Noise in 'reported': a few honest shop payments are disputed by mistake, and a few
        customer payments to traders / savings-circle instalments are disputed too, so
        reported money can land on honest fast-forwarders. Only in-network payers report."""
        rate = {"purchase": self.cfg.mistaken_report_rate,
                "sale": self.cfg.dispute_report_rate, "pool": self.cfg.dispute_report_rate}
        for i, p in enumerate(self.purpose):
            r = rate.get(p, 0.0)
            if r > 0 and self.rng.random() < r and not self.src[i].startswith("EXT_"):
                self.reported[i] = True

    def to_world(self, scenario: str, seed: int) -> World:
        cfg = self.cfg
        start = pd.Timestamp(cfg.start_date)
        end = start + pd.Timedelta(days=cfg.n_days)

        t = np.asarray(self.t)
        keep = t < self.horizon                               # flows after the window are not observed
        order = np.argsort(t[keep], kind="stable")
        idx = np.flatnonzero(keep)[order]
        seconds = np.round(t[idx] * 3600.0).astype(np.int64)
        ring = np.asarray(self.ring, dtype=np.int64)[idx]
        txn_ids = [f"T{i:07d}" for i in range(1, len(idx) + 1)]
        transactions = pd.DataFrame({
            "txn_id": pd.array(txn_ids, dtype="str"),
            "timestamp": (start + pd.to_timedelta(seconds, unit="s")).astype("datetime64[ns]"),
            "src": pd.array(np.asarray(self.src, dtype=object)[idx], dtype="str"),
            "dst": pd.array(np.asarray(self.dst, dtype=object)[idx], dtype="str"),
            "amount": np.asarray(self.amount, dtype=float)[idx],
            "channel": pd.array(np.asarray(self.channel, dtype=object)[idx], dtype="str"),
            "reported": np.asarray(self.reported, dtype=bool)[idx],
        })
        txn_labels = pd.DataFrame({
            "txn_id": pd.array(txn_ids, dtype="str"),
            "is_illicit": ring >= 0,
            "ring_id": ring,
        })

        opened = start - pd.to_timedelta(np.round(self.age_days * 86400.0).astype(np.int64), unit="s")
        accounts = pd.DataFrame({
            "account_id": pd.array(self.ids, dtype="str"),
            "bank": pd.array(self.bank, dtype="str"),
            "opened_at": opened.astype("datetime64[ns]"),
        })
        labels = pd.DataFrame({
            "account_id": pd.array(self.ids, dtype="str"),
            "role": pd.array(self.role, dtype="str"),
            "is_mule": self.ring_of >= 0,
            "ring_id": self.ring_of.astype(np.int64),
            "ring_kind": pd.array(self.kind_of, dtype="str"),
        })
        accounts = accounts.sort_values("account_id", ignore_index=True)
        labels = labels.sort_values("account_id", ignore_index=True)
        return World(accounts, transactions, labels, txn_labels, scenario, seed, start, end)


def generate_world(scenario: str = "standard", seed: int = 42, config: SimConfig | None = None) -> World:
    """Build a synthetic world. Same (scenario, seed) -> identical world.

    `config` lets tests or experiments override a scenario's assumptions; by default the
    named scenario's SimConfig is used.
    """
    cfg = config if config is not None else get_config(scenario)
    builder = _WorldBuilder(cfg, seed)
    rings = builder.plan_rings()
    builder.make_accounts(rings)
    builder.legit_activity(rings)
    builder.mule_activity(rings)
    builder.mistaken_reports()
    return builder.to_world(scenario, seed)
