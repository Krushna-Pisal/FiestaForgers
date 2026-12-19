"""Every dashboard page renders without exceptions against a quick results dir."""
import os

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAGES = ["Overview", "Training", "Privacy", "Security & Attack Lab", "Analytics / Consensus", "Governance", "Deployment"]


@pytest.mark.parametrize("page", PAGES)
def test_page_renders(page, quick_results, monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("MEDFED_RESULTS_DIR", str(quick_results[0]))
    at = AppTest.from_file(os.path.join(ROOT, "dashboard", "app.py"), default_timeout=120)
    at.run()
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]


def test_attack_lab_button(quick_results, monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("MEDFED_RESULTS_DIR", str(quick_results[0]))
    at = AppTest.from_file(os.path.join(ROOT, "dashboard", "app.py"), default_timeout=120)
    at.run()
    at.sidebar.radio[0].set_value("Security & Attack Lab").run()
    at.slider[0].set_value(4)
    at.button[0].click().run()
    assert not at.exception, at.exception
    assert any("Final AUC" in m.label for m in at.metric)
