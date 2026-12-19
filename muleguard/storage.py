"""Save and load a World as CSV files.

Layout (labels live in a separate sub-folder so detector code cannot read them by accident):

    out_dir/accounts.csv
    out_dir/transactions.csv
    out_dir/meta.json                    scenario, seed, window start/end
    out_dir/ground_truth/labels.csv
    out_dir/ground_truth/txn_labels.csv
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .generator import World

TIME_FORMAT = "%Y-%m-%d %H:%M:%S"  # explicit, so every row parses the same way on load
GROUND_TRUTH_DIR = "ground_truth"

# Column dtypes restored on load (CSV itself has no types).
_DTYPES = {
    "accounts": {"account_id": "str", "bank": "str"},
    "transactions": {"txn_id": "str", "src": "str", "dst": "str", "amount": "float64",
                     "channel": "str", "reported": "bool"},
    "labels": {"account_id": "str", "role": "str", "is_mule": "bool", "ring_id": "int64", "ring_kind": "str"},
    "txn_labels": {"txn_id": "str", "is_illicit": "bool", "ring_id": "int64"},
}
_DATETIMES = {"accounts": ["opened_at"], "transactions": ["timestamp"], "labels": [], "txn_labels": []}


def save_world(world: World, out_dir: str | Path) -> Path:
    """Write the world to `out_dir` and return the directory path."""
    out = Path(out_dir)
    (out / GROUND_TRUTH_DIR).mkdir(parents=True, exist_ok=True)
    world.accounts.to_csv(out / "accounts.csv", index=False, date_format=TIME_FORMAT)
    world.transactions.to_csv(out / "transactions.csv", index=False, date_format=TIME_FORMAT)
    world.labels.to_csv(out / GROUND_TRUTH_DIR / "labels.csv", index=False)
    world.txn_labels.to_csv(out / GROUND_TRUTH_DIR / "txn_labels.csv", index=False)
    meta = {"scenario": world.scenario, "seed": world.seed,
            "start": world.start.strftime(TIME_FORMAT), "end": world.end.strftime(TIME_FORMAT)}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return out


def _read(path: Path, name: str) -> pd.DataFrame:
    # keep_default_na=False keeps empty strings (e.g. ring_kind "") as "" instead of NaN.
    df = pd.read_csv(path, dtype=_DTYPES[name], keep_default_na=False)
    for col in _DATETIMES[name]:
        df[col] = pd.to_datetime(df[col], format=TIME_FORMAT).astype("datetime64[ns]")
    return df


def load_world(out_dir: str | Path) -> World:
    """Read a world written by save_world, with the same dtypes as when it was generated."""
    out = Path(out_dir)
    meta = json.loads((out / "meta.json").read_text())
    return World(
        accounts=_read(out / "accounts.csv", "accounts"),
        transactions=_read(out / "transactions.csv", "transactions"),
        labels=_read(out / GROUND_TRUTH_DIR / "labels.csv", "labels"),
        txn_labels=_read(out / GROUND_TRUTH_DIR / "txn_labels.csv", "txn_labels"),
        scenario=meta["scenario"],
        seed=int(meta["seed"]),
        start=pd.Timestamp(meta["start"]),
        end=pd.Timestamp(meta["end"]),
    )
