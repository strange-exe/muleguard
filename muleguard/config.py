"""Simulation assumptions for the synthetic world.

Every number in this file is a DESIGN ASSUMPTION chosen so the synthetic world contains
the behaviours we want to study (look-alike legitimate accounts, several kinds of mule
ring). None of them is a measured real-world statistic, and they must never be presented
as one.

The three scenarios share one dataclass; a scenario is only a different set of values,
so it is easy to show judges exactly what changed between them.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

RING_KINDS = ("fast", "slow", "rented", "small", "camouflaged", "offramp")


def _standard_ring_kinds() -> dict[str, int]:
    # Assumption: a mix dominated by fast rings, with every hard case present at least twice.
    return {"fast": 4, "slow": 2, "rented": 2, "small": 2, "camouflaged": 2, "offramp": 2}


def _standard_hop_delays() -> dict[str, tuple[float, float]]:
    # Assumption: hours a mule holds money before forwarding it, per ring kind (min, max).
    return {
        "fast": (0.08, 4.0),         # minutes to a few hours
        "slow": (18.0, 60.0),        # deliberately longer than a 24 h window
        "rented": (0.5, 12.0),       # rented accounts move money within the day
        "small": (0.1, 4.0),         # small rings are fast but move little money
        "camouflaged": (2.0, 30.0),  # mixed with ordinary spending, so less hurried
        "offramp": (0.1, 6.0),       # fast, then out through a crypto exchange
    }


@dataclass
class SimConfig:
    """All knobs of the simulator. Each field is an assumption, not a fact."""

    # ---------------- world size ----------------
    n_accounts: int = 2000                      # assumption: small enough to run in seconds
    banks: tuple[str, ...] = ("BANK_A", "BANK_B", "BANK_C", "BANK_D", "BANK_E")
    bank_weights: tuple[float, ...] = (0.30, 0.25, 0.20, 0.15, 0.10)  # assumption: uneven market shares
    n_days: int = 30                            # assumption: one month of data
    start_date: str = "2025-06-01"              # arbitrary fictional calendar start

    # ---------------- legitimate role mix (shares of legitimate accounts) ----------------
    merchant_share: float = 0.05                # assumption; regular takes whatever is left
    payroll_share: float = 0.01
    remitter_share: float = 0.04
    landlord_share: float = 0.03
    student_share: float = 0.07

    # ---------------- external counterparties ----------------
    n_ext_employers: int = 40                   # assumption: companies banking elsewhere
    n_ext_billers: int = 30                     # utilities, telecom, loan servicers
    n_ext_exchanges: int = 4                    # crypto off-ramp exchanges
    n_ext_other: int = 200                      # any other outside account (suppliers, family abroad)

    # ---------------- legitimate behaviour ----------------
    payroll_paid_share: float = 0.35            # assumption: share of earners paid via an in-network payroll account
    payroll_biweekly_share: float = 0.3         # assumption: payroll accounts paying twice a month
    salary_median: float = 35_000.0             # assumption (rupees/month)
    salary_sigma: float = 0.5                   # lognormal spread of salaries
    spend_per_day: float = 0.9                  # assumption: everyday payments per earner per day
    student_spend_per_day: float = 0.6
    merchant_spend_share: float = 0.72          # share of everyday payments that go to merchants
    peer_spend_share: float = 0.12              # share that go to friends (bill splits); rest to EXT_OTHER
    peer_to_student_share: float = 0.7          # bill splits mostly land on students
    renter_share: float = 0.30                  # share of regular accounts paying rent to an in-network landlord
    landlord_emi_fraction: tuple[float, float] = (0.4, 0.7)  # loan EMI as share of rent received
    remit_fraction: tuple[float, float] = (0.7, 0.9)        # remitters send this share of salary home
    remit_delay_hours: tuple[float, float] = (0.3, 6.0)     # ...within this many hours
    other_income_share: float = 0.2             # earners with occasional transfers from outside
    legit_atm_share: float = 0.35               # legit accounts that withdraw cash (so ATM is not a giveaway)
    legit_crypto_share: float = 0.03            # legit accounts that buy crypto (so CRYPTO is not a giveaway)
    nightly_settler_share: float = 0.5          # merchants settling nightly (others weekly)
    settle_fraction: tuple[float, float] = (0.85, 0.98)     # share of receipts swept at settlement
    payroll_payout_delay_hours: tuple[float, float] = (1.0, 6.0)  # funding -> salaries out
    legit_new_account_share: float = 0.08       # assumption: some honest accounts are new too
    student_new_account_share: float = 0.30     # students often open accounts recently
    upi_limit: float = 100_000.0                # UPI per-payment cap; larger amounts go IMPS/NEFT
    upi_share_small: float = 0.88               # share of small payments that use UPI rather than IMPS

    # ---------------- mule rings ----------------
    ring_kinds: dict[str, int] = field(default_factory=_standard_ring_kinds)  # number of rings per kind
    hop_delay_hours: dict[str, tuple[float, float]] = field(default_factory=_standard_hop_delays)
    collectors_per_ring: tuple[int, int] = (1, 2)    # assumption
    layer_levels: tuple[int, int] = (1, 3)           # layering levels between collector and exit
    max_split: int = 3                               # a mule pays at most this many next-level mules
    exits_per_ring: tuple[int, int] = (1, 3)
    mule_cut: tuple[float, float] = (0.01, 0.03)     # share each mule keeps as its fee
    victims_per_ring: tuple[int, int] = (6, 20)
    small_victims_per_ring: tuple[int, int] = (15, 35)
    victim_amount_median: float = 25_000.0           # assumption (rupees per victim payment)
    victim_amount_sigma: float = 0.7
    small_victim_amount: tuple[float, float] = (300.0, 3_000.0)
    repeat_victim_share: float = 0.2                 # victims tricked into a second "fee" payment
    ring_start_day: tuple[int, int] = (0, 18)
    rented_start_day: tuple[int, int] = (8, 18)      # rented accounts show ordinary history first
    victim_span_days: tuple[int, int] = (2, 8)
    atm_withdrawal_cap: float = 10_000.0             # per withdrawal (assumed card limit)
    atm_daily_cap: float = 50_000.0                  # per account per day (assumed card limit)
    crypto_chunk_cap: float = 100_000.0              # largest single off-ramp purchase
    mule_new_account_share: float = 0.75             # recruited mules mostly open fresh accounts
    camouflage_spend_per_day: float = 0.6            # ordinary spending by camouflaged mules
    structuring_threshold: float | None = None       # if set, transfers are split just below this amount
    reuse_layer_as_collector_prob: float = 0.0       # chance a ring's layer also collects from a 2nd victim set

    # ---------------- reports ----------------
    # PURE ASSUMPTION: share of victims who report the fraud during the window. We have no
    # source for this number; it is set low on purpose so the detector cannot rely on reports.
    report_rate: float = 0.35
    # Assumption: share of ordinary shop payments that are mistakenly reported (e.g. a
    # customer dispute against a merchant). Makes "reported" noisy, as in reality.
    mistaken_report_rate: float = 0.001

    @property
    def n_rings(self) -> int:
        return sum(self.ring_kinds.values())


SCENARIOS: dict[str, SimConfig] = {
    # Design/tuning scenario.
    "standard": SimConfig(),
    # Held-out stress test: more hard-case rings and fewer reports.
    "hard": SimConfig(
        ring_kinds={"fast": 2, "slow": 4, "rented": 3, "small": 1, "camouflaged": 3, "offramp": 1},
        report_rate=0.20,
        mule_new_account_share=0.5,
    ),
    # Held-out, different mechanism mix: off-ramp exits, longer chains, structuring, reused mules.
    "shifted": SimConfig(
        ring_kinds={"fast": 3, "slow": 2, "rented": 1, "small": 2, "camouflaged": 1, "offramp": 5},
        layer_levels=(1, 4),
        structuring_threshold=50_000.0,
        reuse_layer_as_collector_prob=0.5,
    ),
}


def get_config(scenario: str) -> SimConfig:
    """Return a fresh copy of a scenario's config, so callers can tweak it safely."""
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario!r}; choose from {sorted(SCENARIOS)}")
    base = SCENARIOS[scenario]
    return replace(base, ring_kinds=dict(base.ring_kinds), hop_delay_hours=dict(base.hop_delay_hours))
