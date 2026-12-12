"""Efficiency page: are we getting more per customer and per staff hour, and do promotions pay?"""

import pandas as pd
import streamlit as st

import charts
import data_prep

MONEY_MEASURES = ["total_sales", "coffee_sales", "ice_cream_sales", "food_sales"]


def empty_message(controls):
    """One plain sentence explaining why there is nothing to show."""
    if not controls["stores"]:
        return "Choose at least one store in the sidebar to see this page."
    if controls["stores"] == ["S05"] and pd.Timestamp(controls["start"]) < pd.Timestamp("2024-05-17"):
        return "Niagara Falls had not opened yet in these dates (it opened on 2024-05-17)."
    if len(controls["stores"]) == 1:
        name = charts.STORE_NAMES[controls["stores"][0]]
        return f"{name} was not open on any day in these dates. Try a wider date range."
    return "None of the chosen stores were open in these dates. Try a wider date range."


def add_store_and_month(df):
    """Plain store names and the first day of each month (for monthly lines)."""
    df = df.copy()
    df["store_name"] = df["store_id"].map(charts.STORE_NAMES)
    df["month_start"] = df["date"].dt.to_period("M").dt.to_timestamp()
    return df


def sales_per_customer_chart(data, controls):
    """Monthly sales per customer by store. Uses the chosen money measure (total sales if Customers is chosen)."""
    num = controls["measure"] if controls["measure"] in MONEY_MEASURES else "total_sales"
    label = charts.MEASURES[num]["label"]
    monthly = data_prep.ratio_by(data, ["month_start", "store_name"], num, "customers")
    chart = charts.line_chart(
        monthly, "month_start", "ratio", "store_name",
        title=f"{label} per customer, by month",
        x_label="Month",
        y_label=f"{label} per customer ($)",
    )
    st.altair_chart(chart, width="stretch")
    note = "" if num == controls["measure"] else " (Customers is chosen, so this uses total sales)"
    st.caption(f"Each point is one month's {label.lower()} divided by its customers{note}; "
               "a rising line means each visit is worth more, from prices or bigger orders.")


def customers_per_staff_hour_chart(data):
    """Monthly customers served per paid staff hour by store."""
    monthly = data_prep.ratio_by(data, ["month_start", "store_name"], "customers", "staff_hours")
    chart = charts.line_chart(
        monthly, "month_start", "ratio", "store_name",
        title="Customers served per staff hour, by month",
        x_label="Month",
        y_label="Customers per staff hour",
    )
    st.altair_chart(chart, width="stretch")
    st.caption("Each point is one month's customers divided by its staff hours; "
               "higher means the team served more people for each hour worked.")


def promo_chart(data, controls):
    """Average promotion day vs average ordinary day on the same weekdays, per store."""
    label, unit = controls["measure_label"], controls["unit"]
    result = data_prep.promo_vs_ordinary(data, controls["measure"])
    if result.empty:
        st.info("There were no promotion days for the chosen stores in these dates, "
                "so there is nothing to compare.")
        return
    result["store_name"] = result["store_id"].map(charts.STORE_NAMES)
    # Long format: one row per store and type of day.
    long = pd.concat([
        result.assign(day_type="Promotion day", average=result["promo_avg"]),
        result.assign(day_type="Ordinary day, same weekday", average=result["ordinary_avg"]),
    ])[["store_name", "day_type", "average"]]
    chart = charts.bar_chart(
        long, "store_name", "average", "day_type",
        title=f"Promotion days vs ordinary days: average {label.lower()}",
        x_label="Store",
        # Customers are already a count, so only money gets a unit: "(customers)" would repeat it.
        y_label=charts.axis_title(f"Average {label.lower()} per open day", unit if unit == "$" else ""),
    )
    st.altair_chart(chart, width="stretch")
    diffs = "; ".join(f"{row.store_name} {row.pct_diff:+.1f}%" for row in result.itertuples())
    st.caption("Ordinary days are open days with no promotion and no holiday, on the same weekdays "
               f"as the promotions. Difference on promotion days: {diffs}.")


def render(df, controls):
    st.write("Are we getting more from each customer and each staff hour, and do promotion days pay off?")

    data = data_prep.filter_df(df, controls["stores"], controls["start"], controls["end"])
    if data_prep.open_days(data).empty:
        st.info(empty_message(controls))
        return
    data = add_store_and_month(data)

    sales_per_customer_chart(data, controls)
    customers_per_staff_hour_chart(data)
    promo_chart(data, controls)
