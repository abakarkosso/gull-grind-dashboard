"""AppTest harness: draws one view with given controls, without the app sidebar.

Usage from a test:
    at = AppTest.from_file("tests/harness.py", default_timeout=120)
    at.session_state["view"] = "overview"
    at.session_state["controls"] = {...}   # same dict app.py builds
    at.run()
"""
import importlib
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import data_prep  # noqa: E402


@st.cache_data
def load():
    """Cleaned daily sales, same as app.py."""
    return data_prep.clean_sales(data_prep.load_sales())


view = importlib.import_module(f"views.{st.session_state['view']}")
view.render(load(), st.session_state["controls"])
