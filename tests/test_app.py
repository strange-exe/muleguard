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
    assert len(page.tabs) == 5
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
