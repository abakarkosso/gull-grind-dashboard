"""Gull & Grind Sales Dashboard: page setup, shared sidebar and page navigation.

Run with: streamlit run app.py
"""
import datetime as dt
import importlib

import pandas as pd
import streamlit as st

import charts
import data_prep

st.set_page_config(page_title="Gull & Grind Sales Dashboard", page_icon="☕", layout="wide")

# Limits and defaults for the sidebar (SPEC "Sidebar").
FIRST_DAY = dt.date(2022, 1, 1)
LAST_DAY = dt.date(2025, 12, 31)
DEFAULT_RANGE = (dt.date(2025, 1, 1), dt.date(2025, 12, 31))
DEFAULT_MEASURE = "Total sales"

# Plain label shown in the radio -> column name used by the views.
MEASURE_BY_LABEL = {info["label"]: key for key, info in charts.MEASURES.items()}

# Pages in menu order: (module in views/, menu title, url path).
PAGES = [
    ("overview", "Overview", "overview"),
    ("trends", "Trends", "trends"),
    ("patterns", "Patterns", "patterns"),
    ("weather", "Weather", "weather"),
    ("efficiency", "Efficiency", "efficiency"),
    ("forecast_view", "Forecast", "forecast"),
    ("about", "About", "about"),
]


@st.cache_data
def load():
    """Cleaned daily sales, read from disk once and then kept in memory."""
    return data_prep.clean_sales(data_prep.load_sales())


def sidebar_controls():
    """Draw the shared sidebar and return the controls dict every view receives."""
    st.sidebar.header("Choose what to look at")
    stores = st.sidebar.multiselect(
        "Stores",
        options=data_prep.STORE_IDS,
        default=data_prep.STORE_IDS,
        format_func=lambda store_id: charts.STORE_NAMES[store_id],
        key="stores",
        help="Pick one or more stores; every chart shows only these stores.",
    )
    picked = st.sidebar.date_input(
        "Dates",
        value=DEFAULT_RANGE,
        min_value=FIRST_DAY,
        max_value=LAST_DAY,
        key="date_range",
        help="First and last day of history to show (2022 to 2025). The Forecast page ignores this.",
    )
    measure_label = st.sidebar.radio(
        "Measure",
        options=list(MEASURE_BY_LABEL),
        index=list(MEASURE_BY_LABEL).index(DEFAULT_MEASURE),
        key="measure",
        help="What the charts count: customers or dollars of sales.",
    )

    # While the user has clicked only the first day of a new range, use it as both ends.
    if isinstance(picked, (tuple, list)):
        start = picked[0] if len(picked) > 0 else DEFAULT_RANGE[0]
        end = picked[1] if len(picked) > 1 else start
    else:
        start = end = picked

    measure = MEASURE_BY_LABEL[measure_label]
    return {
        "stores": list(stores),
        "start": pd.Timestamp(start),
        "end": pd.Timestamp(end),
        "measure": measure,
        "measure_label": measure_label,
        "unit": charts.MEASURES[measure]["unit"],
    }


def make_page(module_name, title, controls):
    """Return a no-argument function that draws one page.

    The view module is imported only when its page is opened, so one
    unfinished or broken page cannot stop the others from loading.
    """
    def draw_page():
        st.title(title)
        try:
            view = importlib.import_module(f"views.{module_name}")
        except ImportError:
            st.info("This page is not ready yet.")
            return
        view.render(load(), controls)

    draw_page.__name__ = f"page_{module_name}"
    return draw_page


controls = sidebar_controls()
pages = [
    st.Page(make_page(module, title, controls), title=title, url_path=path, default=(i == 0))
    for i, (module, title, path) in enumerate(PAGES)
]
st.navigation(pages).run()
