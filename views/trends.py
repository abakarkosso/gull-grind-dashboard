"""Trends page: how sales moved over time, one line per store.

A Daily / Weekly / Monthly toggle picks how the chosen measure is added up.
Only open days with sales count; closed periods show as gaps, never as zero.
"""

import pandas as pd
import streamlit as st

import charts
import data_prep

# Toggle choice -> (column holding the period start, x-axis label, word used in titles)
PERIODS = {
    "Daily": ("date", "Date", "day"),
    "Weekly": ("week_start", "Week starting (Monday)", "week"),
    "Monthly": ("month_start", "Month", "month"),
}


def empty_message(controls):
    """Plain sentence for when there is nothing to show."""
    if not controls["stores"]:
        return "Choose at least one store in the sidebar to see this page."
    if controls["stores"] == ["S05"] and pd.Timestamp(controls["start"]) < pd.Timestamp("2024-05-17"):
        return "Niagara Falls had not opened yet in these dates (it opened on 2024-05-17)."
    if len(controls["stores"]) == 1:
        name = charts.STORE_NAMES[controls["stores"][0]]
        return f"{name} was not open on any day in these dates. Try a wider date range."
    return "None of the chosen stores were open in these dates. Try a wider date range."


# Toggle choice -> pandas frequency used to list every period in the date range.
FREQ = {"date": "D", "week_start": "W-MON", "month_start": "MS"}


def period_starts(start, end, period_col):
    """Every period start from the one holding `start` to the one holding `end`."""
    start = pd.Timestamp(start)
    if period_col == "week_start":
        start = start - pd.Timedelta(days=start.day_of_week)
    elif period_col == "month_start":
        start = start.replace(day=1)
    return pd.date_range(start, pd.Timestamp(end), freq=FREQ[period_col])


def period_totals(days, period_col, measure, start, end):
    """Sum of the measure per store and period, over open days only.

    Every store gets a row for every period in the range; periods with no open day
    stay empty (NaN), so the chart breaks the line there instead of joining across.
    """
    days = days.assign(month_start=days["date"].dt.to_period("M").dt.to_timestamp())
    totals = days.groupby(["store_name", period_col])[measure].sum()
    full = pd.MultiIndex.from_product([sorted(set(days["store_name"])),
                                       period_starts(start, end, period_col)],
                                      names=["store_name", period_col])
    totals = totals.reindex(full).reset_index()
    return totals.sort_values([period_col, "store_name"], ignore_index=True)


def money_or_count(value, unit):
    return f"${value:,.0f}" if unit == "$" else f"{value:,.0f} customers"


def render(df, controls):
    label, stores = controls["measure_label"].lower(), controls["stores"]
    if len(stores) == 1:
        st.markdown(f"How {label} moved over time at {charts.STORE_NAMES[stores[0]]}.")
    else:
        st.markdown(f"How {label} moved over time, with one line per store so you can compare them.")

    days = data_prep.open_days(data_prep.filter_df(df, stores, controls["start"], controls["end"]))
    if days.empty:
        st.info(empty_message(controls))
        return

    choice = st.radio("Show totals per", list(PERIODS), index=1, horizontal=True, key="trend_period")
    period_col, x_label, word = PERIODS[choice]
    measure, label, unit = controls["measure"], controls["measure_label"], controls["unit"]

    totals = period_totals(days, period_col, measure, controls["start"], controls["end"])
    title = f"{label} per {word}, by store"
    y_label = charts.axis_title(f"{label} per {word}", unit if unit == "$" else "")
    chart = charts.line_chart(totals, period_col, measure, "store_name", title, x_label, y_label)
    st.altair_chart(chart, width="stretch")

    # One sentence that makes the point: which store led, and by how much.
    by_store = totals.groupby("store_name")[measure].sum().sort_values(ascending=False)
    lead = by_store.index[0]
    share = 100 * by_store.iloc[0] / by_store.sum() if by_store.sum() > 0 else 0
    if len(by_store) > 1:
        sentence = (f"{lead} had the most {label.lower()} in these dates "
                    f"({money_or_count(by_store.iloc[0], unit)}, {share:.0f}% of the chosen stores' total)")
    elif unit == "$":
        sentence = f"{lead} took {money_or_count(by_store.iloc[0], unit)} in {label.lower()} in these dates"
    else:
        sentence = f"{lead} served {money_or_count(by_store.iloc[0], unit)} in these dates"
    if totals[measure].isna().any():
        sentence += f"; a gap in a line is a {word} when the store was not open (or had no sales recorded)"
    if choice != "Daily":
        sentence += f"; the first and last {word} may be only part of a {word}"
    st.caption(sentence + ".")
