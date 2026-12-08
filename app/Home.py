"""VisaLens Streamlit app entry point: page setup, theme and navigation bar."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

APP_DIR = Path(__file__).resolve().parent
for path in (APP_DIR, APP_DIR.parent / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import ui  # noqa: E402  (needs the paths above)

st.set_page_config(page_title="VisaLens", page_icon=str(ui.ASSETS / "icon.svg"), layout="wide")
ui.apply_theme()

pages = [
    st.Page(APP_DIR / "views" / "companies.py", title="Search", default=True),
    st.Page(APP_DIR / "views" / "methodology.py", title="How it works", url_path="how-it-works"),
]
# Streamlit's own menu collapses into a sidebar on phones, so VisaLens draws its own bar.
page = st.navigation(pages, position="hidden")
ui.nav_bar(pages)
page.run()
