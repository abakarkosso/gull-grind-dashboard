"""About the data page: closed days, missing values, price steps, and what we did about each.

Every number on this page comes from data_prep.data_quality_report(); none is typed in by hand.
"""

import pandas as pd
import streamlit as st

import charts
import data_prep


@st.cache_data
def load_report():
    """Data quality counts for the full raw sales file (cached: it does not change)."""
    return data_prep.data_quality_report(data_prep.load_sales())


def render(df, controls):
    report = load_report()

    st.info("This page describes the whole sales file (all stores, "
            f"{report['n_rows']:,} store-days from 2022 to 2025), whatever is picked in the sidebar.")

    st.subheader("Averages use open days only")
    st.write("Every average in this app is taken over days a store was open and has sales recorded. "
             "A closed day is not a slow day, so it never pulls an average down.")

    st.subheader("Closed days")
    st.write(f"There are **{report['n_closed_days']:,} closed store-days** in the data. On a closed day "
             "every sales and customer number is zero, so those days are left out of averages and the "
             "forecast shows 0 for them.")
    closed = pd.DataFrame({
        "Store": [charts.STORE_NAMES[s] for s in report["closed_by_store"]],
        "Closed days": list(report["closed_by_store"].values()),
    })
    st.dataframe(closed, hide_index=True)

    st.subheader("Missing sales")
    st.write(f"**{report['n_missing_sales']} open days** have no sales or customer numbers recorded. "
             + report["fixes"]["sales"])
    missing = pd.DataFrame({
        "Date": [row["date"].strftime("%Y-%m-%d") for row in report["missing_sales_rows"]],
        "Store": [row["store_name"] for row in report["missing_sales_rows"]],
    })
    st.dataframe(missing, hide_index=True)

    st.subheader("Missing temperatures")
    st.write(f"**{report['n_missing_temp']} rows** are missing the daily high temperature, spread over "
             f"**{report['n_missing_temp_dates']} dates** (weather is the same for the whole region, so "
             "every store open that day is missing it). " + report["fixes"]["temp"])

    st.subheader("Menu price increases")
    st.write(f"Sales per customer point to **{len(report['price_shifts'])} estimated price increases** in the past. "
             "Before fitting the forecast, older sales are converted to late-2025 prices using these steps, "
             "and the planned +3% for 2026 is added once, from 2026-04-01.")
    steps = pd.DataFrame({
        "Month prices rose": [s["date"].strftime("%B %Y") for s in report["price_shifts"]],
        "Increase (%)": [round(100 * s["pct"], 1) for s in report["price_shifts"]],
    })
    st.dataframe(steps, hide_index=True)
