"""Smoke tests that render the Streamlit app against the built app data."""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app" / "Home.py"

pytestmark = pytest.mark.skipif(
    not (ROOT / "data" / "app" / "entities.parquet").exists(),
    reason="app data not built",
)


def _app(company: str | None = None):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(APP), default_timeout=120)
    if company:
        at.query_params["company"] = company
    return at


def _markdown(at) -> str:
    return "\n".join(m.value for m in at.markdown)


def test_home_renders():
    at = _app()
    at.run()
    assert not at.exception
    assert at.selectbox(key="home_search") is not None
    assert "hire international students" in _markdown(at)


def test_typeahead_pick_opens_company():
    at = _app()
    at.run()
    at.selectbox(key="home_search").set_value("MICROSOFT").run()
    assert not at.exception
    assert at.query_params["company"] in ("MICROSOFT", ["MICROSOFT"])
    assert "International Student Employment" in _markdown(at)


@pytest.mark.parametrize("query", ["microsoft", "univ of washington", "zzzz no such employer"])
def test_free_text_search_renders(query):
    at = _app()
    at.session_state["query"] = query
    at.run()
    assert not at.exception


def test_search_lists_readable_names():
    at = _app()
    at.session_state["query"] = "microsoft"
    at.run()
    assert "Microsoft Corporation" in _markdown(at)
    assert any(b.label == "View" for b in at.button)


def test_dashboard_puts_student_employment_first_and_no_certainty():
    at = _app("MICROSOFT")
    at.run()
    assert not at.exception
    text = _markdown(at)
    order = [
        "International Student Employment",
        "Career Compatibility",
        "H-1B Sponsorship Outlook",
        "Green Card Sponsorship",
    ]
    positions = [text.index(t) for t in order]
    assert positions == sorted(positions)
    assert "Internships (CPT)" in text and "OPT and STEM OPT" in text
    assert "not a current hiring policy" in text
    assert "Choose your field" in text and "XGBoost" in text
    assert "not your hiring odds" in text
    assert [t.label for t in at.tabs][:2] == ["Student Employment", "H-1B Sponsorship"]
    values = [m.value for m in at.metric]
    assert "100%" not in values and "0%" not in values


def test_company_without_student_lists_says_unknown_not_zero():
    at = _app("ZILLOW")
    at.run()
    assert not at.exception
    text = _markdown(at)
    assert "No CPT or OPT counts" in text and "top-200 lists" in text
    assert "0 students" not in text


def test_dashboard_grades_career_for_job_title():
    at = _app("MICROSOFT")
    at.run()
    at.text_input(key="job_title").input("Data Scientist").run()
    assert not at.exception
    assert "of its H-1B job filings were in your field" in _markdown(at)


def test_forecast_factors_use_plain_language():
    at = _app("MICROSOFT")
    at.run()
    text = _markdown(at)
    assert "New H-1B hires and transfers last year" in text
    assert "Initial-employment" not in text


def test_invalid_company_link_falls_back():
    at = _app("NO SUCH EMPLOYER ID")
    at.run()
    assert not at.exception
    assert at.warning


def test_methodology_renders():
    at = _app()
    at.run()
    at.switch_page("views/methodology.py").run()
    assert not at.exception
    assert "Company grades" in _markdown(at)
