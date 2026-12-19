"""Uploads: cleaned into the detector's shape, with every repair reported."""

import pandas as pd
import pytest

from muleguard.evaluate import find_rings
from muleguard.features import compute_features
from muleguard.generator import generate_world
from muleguard.ingest import MAX_TRANSACTIONS, InputError, prepare_inputs
from muleguard.scoring import score_accounts


@pytest.fixture(scope="module")
def world():
    return generate_world("standard", 7)


def _as_text(df: pd.DataFrame) -> pd.DataFrame:
    """What pd.read_csv(dtype=str) gives the app."""
    return pd.read_csv(pd.io.common.StringIO(df.to_csv(index=False)), dtype=str)


def test_clean_csv_round_trip_gives_the_same_scores(world):
    acc, tx, notes = prepare_inputs(_as_text(world.accounts), _as_text(world.transactions))
    assert notes == []
    ours = score_accounts(compute_features(acc, tx))["score"]
    ref = score_accounts(compute_features(world.accounts, world.transactions))["score"]
    pd.testing.assert_series_equal(ours.sort_index(), ref.sort_index())


def test_missing_columns_are_all_named():
    with pytest.raises(InputError) as err:
        prepare_inputs(pd.DataFrame({"account_id": ["a"]}), pd.DataFrame({"src": ["a"]}))
    text = " ".join(err.value.problems)
    for col in ("bank", "opened_at", "timestamp", "dst", "amount"):
        assert f"'{col}'" in text


def test_optional_columns_are_filled_and_reported(world):
    tx = _as_text(world.transactions).drop(columns=["txn_id", "channel", "reported"])
    acc, out, notes = prepare_inputs(_as_text(world.accounts), tx)
    assert out["txn_id"].is_unique and (out["channel"] == "UNKNOWN").all() and not out["reported"].any()
    joined = " ".join(notes)
    assert "No 'channel' column" in joined and "No 'reported' column" in joined
    scored = score_accounts(compute_features(acc, out))       # still runs end to end
    find_rings(scored, out, accounts=acc)
    assert scored["score"].between(0, 100).all()


def test_bad_rows_are_dropped_and_counted():
    acc = pd.DataFrame({"Account_ID": ["A1", "A2", "A2", ""], "bank": ["X", "Y", "Y", "Z"],
                        "opened_at": ["2025-01-01", "2025-02-01", "2025-02-01", "2025-01-01"]})
    tx = pd.DataFrame({
        "timestamp": ["2025-06-01 10:00", "not a time", "2025-06-01T12:00:00+05:30",
                      "2025-06-02", "2025-06-03", "2025-06-04"],
        "src": ["A1", "A1", "A2", "A1", "A1", "Z9"], "dst": ["A2", "A2", "CASH", "A1", "A2", "Z8"],
        "amount": ["100", "5", "50.5", "10", "-3", "7"],
        "channel": ["upi", "upi", " atm ", "upi", "upi", "upi"],
        "reported": ["YES", "no", "0", "no", "no", "maybe"]})
    a, t, notes = prepare_inputs(acc, tx)
    assert list(a["account_id"]) == ["A1", "A2"]
    assert len(t) == 3 and list(t["channel"]) == ["ATM", "UPI", "UPI"]
    assert t["reported"].tolist() == [False, True, False]
    assert t["timestamp"].iloc[0] == pd.Timestamp("2025-06-01 06:30:00")   # +05:30 -> UTC
    joined = " ".join(notes)
    for phrase in ("account rows", "repeated account ids", "Dropped 2 transactions with",
                   "sender and receiver are the same", "not true/false", "involve no listed account"):
        assert phrase in joined, phrase


def test_unusable_uploads_are_refused(world):
    acc = _as_text(world.accounts)
    tx = _as_text(world.transactions.head(50))
    with pytest.raises(InputError, match="no usable rows in the accounts"):
        prepare_inputs(acc.assign(opened_at="x"), tx)
    with pytest.raises(InputError, match="no usable rows in the transactions"):
        prepare_inputs(acc, tx.assign(amount="0"))
    with pytest.raises(InputError, match="same format in both files"):
        prepare_inputs(acc.assign(account_id=acc["account_id"] + "_x"), tx)
    big = pd.concat([tx] * (MAX_TRANSACTIONS // 50 + 1), ignore_index=True).drop(columns=["txn_id"])
    with pytest.raises(InputError, match="limit"):
        prepare_inputs(acc, big)


def test_repeated_transaction_ids_and_missing_signals_are_noted(world):
    tx = _as_text(world.transactions.head(40))
    tx = tx[tx["channel"].isin(["UPI", "IMPS", "NEFT"])].assign(reported="false")
    tx = pd.concat([tx, tx.head(3)], ignore_index=True)
    _, out, notes = prepare_inputs(_as_text(world.accounts), tx)
    assert out["txn_id"].is_unique
    joined = " ".join(notes)
    assert "repeated transaction ids" in joined
    assert "No payment is marked as reported" in joined and "ATM or CRYPTO" in joined
