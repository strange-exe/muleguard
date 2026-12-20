"""Smoke test for the Streamlit dashboard (app.py), run headless with AppTest.

It checks that the page renders without an exception in its main states and that
the honesty rules hold: the SIMULATION banner is always shown, and accuracy
numbers appear only after "Reveal ground truth" is switched on.
"""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


@pytest.fixture(scope="module")
def page() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=180).run()
    assert not at.exception, at.exception
    return at


def _precision_metrics(at: AppTest) -> list:
    return [m for m in at.metric if m.label == "Precision"]


def _label_columns(at: AppTest) -> list[str]:
    """Columns of any table on the page that would reveal ground truth."""
    hidden = ("is_mule", "true_mule", "role", "ring_kind", "ring_id", "is_illicit", "truth")
    return [str(c) for df in at.dataframe for c in df.value.columns
            if any(h in str(c).lower().replace(" ", "_") for h in hidden)]


def _all_text(at: AppTest) -> str:
    parts = [str(x.value) for x in at.markdown]
    for kind in (at.info, at.warning, at.error, at.caption):
        parts += [str(x.value) for x in kind]
    return " ".join(parts)


def test_default_page_renders_with_banner_and_no_labels(page):
    assert len(page.tabs) == 6
    assert "SIMULATION" in _all_text(page)
    assert "Ground truth is hidden" in _all_text(page)
    assert _precision_metrics(page) == []
    assert not _label_columns(page)


def test_reveal_scenario_and_threshold_changes_render(page):
    page.sidebar.toggle[0].set_value(True).run()
    assert not page.exception, page.exception
    assert _precision_metrics(page)
    assert _label_columns(page)

    page.sidebar.selectbox[0].set_value("hard").run()
    assert not page.exception, page.exception

    page.sidebar.slider[0].set_value(60).run()
    assert not page.exception, page.exception

    page.sidebar.toggle[0].set_value(False).run()
    assert not page.exception, page.exception
    assert _precision_metrics(page) == []
    assert not _label_columns(page)


def test_timeline_replay_renders_without_labels(page):
    replay_toggle = next(t for t in page.toggle if t.key == "run_replay")
    replay_toggle.set_value(True).run()
    assert not page.exception, page.exception
    assert any(m.label == "Rings raised" for m in page.metric)
    assert not _label_columns(page)
    next(t for t in page.toggle if t.key == "run_replay").set_value(False).run()


def test_own_data_path_scores_the_example_files_and_hides_grading():
    at = AppTest.from_file(APP, default_timeout=180).run()
    at.sidebar.radio[0].set_value("Your own CSV files").run()
    assert not at.exception, at.exception
    assert "Upload an accounts CSV" in _all_text(at)
    assert not at.tabs                                   # nothing is shown before there is data

    at.sidebar.checkbox(key="use_example").set_value(True).run()
    assert not at.exception, at.exception
    assert len(at.tabs) == 6
    assert "no ground truth" in _all_text(at)
    assert _precision_metrics(at) == [] and not _label_columns(at)
    flagged = next(m for m in at.metric if m.label == "Flagged accounts")
    assert int(str(flagged.value).replace(",", "")) > 0
    assert at.sidebar.toggle[0].disabled                 # no ground truth to reveal


def test_header_tiles_and_alert_table_are_readable(page):
    """The first screen names the money at stake, and the alert table counts signals."""
    labels = [m.label for m in page.metric]
    assert {"Flagged accounts", "Suspected rings", "Cash and crypto out (Rs)"} <= set(labels)
    money = next(m for m in page.metric if m.label == "Cash and crypto out (Rs)")
    assert str(money.value)[0].isdigit()
    alerts = next(df.value for df in page.dataframe if "n_signals" in df.value.columns)
    assert alerts["n_signals"].between(1, 8).all()
    assert set(alerts["band"]) <= {"High", "Medium"}
