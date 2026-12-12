"""Weather page: how much does weather move sales, and which products?

Three charts, all on open days only:
1. the measure vs the daily high (°C), one dot per store-day, a straight trend line per store;
2. average open day on rainy vs dry days, by store;
3. average coffee / ice-cream / food sales by temperature band, stacked.
"""
import numpy as np
import pandas as pd
import streamlit as st

import charts
from data_prep import avg_by, filter_df, open_days

# Temperature bands Jordan plans with. right=False: 0 °C goes in "0 to 10 °C".
BAND_EDGES = [-np.inf, 0, 10, 20, 25, np.inf]
BAND_NAMES = ["Below 0 °C", "0 to 10 °C", "10 to 20 °C", "20 to 25 °C", "Above 25 °C"]
PRODUCTS = {"coffee_sales": "Coffee", "ice_cream_sales": "Ice cream", "food_sales": "Food"}
NIAGARA_FALLS = "S05"
NIAGARA_FALLS_OPENED = pd.Timestamp("2024-05-17")


def empty_message(controls):
    """Plain sentence for when there is nothing to show."""
    if not controls["stores"]:
        return "Choose at least one store in the sidebar to see this page."
    if controls["stores"] == [NIAGARA_FALLS] and controls["end"] < NIAGARA_FALLS_OPENED:
        return "Niagara Falls had not opened yet in these dates (it opened on 2024-05-17)."
    if len(controls["stores"]) == 1:
        name = charts.STORE_NAMES[controls["stores"][0]]
        return f"{name} was not open on any day in these dates. Try a wider date range."
    return "None of the chosen stores were open in these dates. Try a wider date range."


def scope_text(days):
    """'Across the chosen stores' for several stores, 'At Niagara-on-the-Lake' for one."""
    names = sorted(set(days["store_name"]))
    return f"At {names[0]}" if len(names) == 1 else "Across the chosen stores"


def lower_first(text):
    """'Below 0 °C' -> 'below 0 °C' for use mid-sentence."""
    return text[0].lower() + text[1:]


def fmt(value, unit):
    """$1,234 for money, 1,234 customers for counts."""
    if unit == "$":
        return f"${value:,.0f}"
    return f"{value:,.0f} customers"


def day_title(controls):
    """Axis title for one day's value, e.g. 'Total sales per day ($)'."""
    if controls["unit"] == "$":
        return f"{controls['measure_label']} per day ($)"
    return f"{controls['measure_label']} per day"


def avg_title(controls):
    """Axis title for an average, e.g. 'Average total sales per open day ($)'."""
    label = controls["measure_label"].lower()
    if controls["unit"] == "$":
        return f"Average {label} per open day ($)"
    return f"Average {label} per open day"


def slopes_by_store(days, measure):
    """Straight-line slope (measure per 1 °C) for each store, same fit as the chart's trend lines."""
    slopes = {}
    for name, store_days in days.dropna(subset=[measure]).groupby("store_name"):
        # A line needs at least 3 days with different temperatures.
        if len(store_days) >= 3 and store_days["temp_high_c"].nunique() > 1:
            slopes[name] = np.polyfit(store_days["temp_high_c"], store_days[measure], 1)[0]
    return pd.Series(slopes, dtype=float)


def scatter_section(days, controls):
    measure, unit = controls["measure"], controls["unit"]
    data = days[["date", "store_name", "temp_high_c", measure]]
    chart = charts.scatter_chart(data, "temp_high_c", measure, "store_name",
                                 f"{controls['measure_label']} vs the daily high temperature",
                                 "Daily high (°C)", day_title(controls))
    st.altair_chart(chart, width="stretch")

    slopes = slopes_by_store(days, measure)
    if slopes.empty:
        st.caption("Each dot is one open day at one store; there are too few days here to draw a trend line.")
        return
    top = slopes.abs().idxmax()
    word = "adds" if slopes[top] >= 0 else "takes away"
    where = f"at {top}" if len(slopes) == 1 else f"at {top}, the store where temperature matters most here"
    st.caption(f"Each dot is one open day; {where}, "
               f"each extra 1 °C {word} about {fmt(abs(slopes[top]), unit)} on a typical day.")


def rain_section(days, controls):
    measure, unit = controls["measure"], controls["unit"]
    days = days.assign(day_type=np.where(days["is_rainy"], "Rainy", "Dry"))
    by_store = avg_by(days, ["store_name", "day_type"], measure)
    chart = charts.bar_chart(by_store, "store_name", measure, "day_type",
                             f"{controls['measure_label']} on rainy vs dry days",
                             "Store", avg_title(controls))
    st.altair_chart(chart, width="stretch")

    overall = avg_by(days, ["day_type"], measure).set_index("day_type")[measure]
    if {"Rainy", "Dry"} <= set(overall.index) and overall["Dry"] > 0:
        pct = 100 * (overall["Rainy"] - overall["Dry"]) / overall["Dry"]
        direction = "lower" if pct < 0 else "higher"
        st.caption(f"{scope_text(days)}, a rainy or snowy open day averages "
                   f"{fmt(overall['Rainy'], unit)}, {abs(pct):.0f}% {direction} than a dry one "
                   f"({fmt(overall['Dry'], unit)}).")
    else:
        kind = "rainy" if "Rainy" in overall.index else "dry"
        st.caption(f"Only {kind} open days fall in these dates, so rain and dry days cannot be compared here.")


def product_section(days):
    days = days.assign(temp_band=pd.cut(days["temp_high_c"], BAND_EDGES, right=False,
                                        labels=BAND_NAMES).astype(str))
    # Average each product per open day in each band, then stack the three products.
    parts = []
    for col, name in PRODUCTS.items():
        part = avg_by(days, ["temp_band"], col).rename(columns={col: "sales"})
        parts.append(part.assign(product=name))
    split = pd.concat(parts, ignore_index=True)
    order = [b for b in BAND_NAMES if b in set(split["temp_band"])]
    chart = charts.stacked_bar_chart(split, "temp_band", "sales", "product",
                                     "Coffee, ice-cream and food sales by temperature",
                                     "Daily high band (°C)", "Average sales per open day ($)", sort=order)
    st.altair_chart(chart, width="stretch")

    if len(order) < 2:
        st.caption(f"All open days here fall in one band ({order[0]}), so this shows the product mix "
                   f"of an average open day rather than a weather effect.")
        return
    # Which product changes most (in $) between the coldest and the warmest band in these dates.
    table = split.pivot(index="temp_band", columns="product", values="sales").reindex(order)
    swing = (table.iloc[-1] - table.iloc[0]).abs().sort_values(ascending=False)
    top, rest = swing.index[0], list(swing.index[1:])
    st.caption(f"{top} moves most with the weather: on an average open day it brings "
               f"{fmt(table[top].iloc[0], '$')} when the high is {lower_first(order[0])} and "
               f"{fmt(table[top].iloc[-1], '$')} when it is {lower_first(order[-1])}, "
               f"while {' and '.join(p.lower() for p in rest)} change less.")


def render(df, controls):
    st.markdown(f"How much warm, cold, rainy and dry days move {controls['measure_label'].lower()}. "
                "Only open days are used; the daily high is the same for all stores (one regional reading).")

    if not controls["stores"]:
        st.info(empty_message(controls))
        return
    days = open_days(filter_df(df, controls["stores"], controls["start"], controls["end"]))
    if days.empty:
        st.info(empty_message(controls))
        return

    scatter_section(days, controls)
    rain_section(days, controls)
    product_section(days)
