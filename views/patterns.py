"""Patterns page: which days are busy?

Five bar charts of the AVERAGE OPEN DAY of the chosen measure, by store:
weekday, month, holiday, festival and Brock session. Closed days are left out
(a closed day is not a slow day), and so are open days with missing sales.
"""
import pandas as pd
import streamlit as st

import charts
from data_prep import avg_by, filter_df, open_days

WEEKDAY_ORDER = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
MONTH_ORDER = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
               "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
# Holidays in calendar order, with ordinary days first for comparison.
HOLIDAY_ORDER = ["No holiday", "New Year's Day", "Family Day", "Good Friday", "Victoria Day",
                 "Canada Day", "Civic Holiday", "Labour Day", "Thanksgiving",
                 "Christmas Day", "Boxing Day"]
EVENT_ORDER = ["No event", "Icewine Festival", "Henley Regatta", "Grape & Wine Festival"]
# Brock session codes in the data -> plain names Jordan reads.
SESSION_NAMES = {
    "classes": "Classes",
    "reading_week": "Reading week",
    "exams": "Exams",
    "summer_session": "Summer session",
    "break": "Break",
}
SESSION_ORDER = list(SESSION_NAMES.values())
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


def fmt(value, unit):
    """$1,234 for money, 1,234 customers for counts."""
    if unit == "$":
        return f"${value:,.0f}"
    return f"{value:,.0f} customers"


def y_title(controls):
    """Axis title such as 'Average total sales per open day ($)'."""
    label = controls["measure_label"].lower()
    if controls["unit"] == "$":
        return f"Average {label} per open day ($)"
    return f"Average {label} per open day"


def pattern_chart(days, col, order, x_label, title, controls):
    """Average open day of the measure by `col` and store, as grouped bars.

    Returns the chart and the all-store average per category (for the caption).
    """
    measure = controls["measure"]
    by_store = avg_by(days, [col, "store_name"], measure)
    overall = avg_by(days, [col], measure).set_index(col)[measure]
    order = [v for v in order if v in set(by_store[col])]
    chart = charts.bar_chart(by_store, col, measure, "store_name", title,
                             x_label, y_title(controls), sort=order)
    return chart, overall.reindex(order).dropna()


# Short chart labels -> full words for the sentences under the charts.
FULL_NAMES = dict(zip(WEEKDAY_ORDER, ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
                                      "Saturday", "Sunday"]))
FULL_NAMES.update(zip(MONTH_ORDER, ["January", "February", "March", "April", "May", "June", "July",
                                    "August", "September", "October", "November", "December"]))


def full(name):
    return FULL_NAMES.get(name, name)


def scope_text(days):
    """'Across the chosen stores' for several stores, 'At Niagara-on-the-Lake' for one."""
    names = sorted(set(days["store_name"]))
    return f"At {names[0]}" if len(names) == 1 else "Across the chosen stores"


def high_low_sentence(overall, unit, what, scope):
    """'Across the chosen stores, Saturday is the busiest weekday ($3,100 ...) and Monday the quietest ($2,200).'"""
    if len(overall) < 2:
        only = full(overall.index[0])
        return f"Only {only} falls in these dates: {fmt(overall.iloc[0], unit)} on an average open day."
    best, worst = overall.idxmax(), overall.idxmin()
    return (f"{scope}, {full(best)} is the busiest {what} "
            f"({fmt(overall[best], unit)} on an average open day) and {full(worst)} the quietest "
            f"({fmt(overall[worst], unit)}).")


def vs_baseline_sentence(overall, baseline, unit, what, scope, note=""):
    """Compare the special days with the ordinary-day baseline, in %.

    Says "busiest" only when there are two or more special days to rank and the best one is
    above the baseline; when even the best is below it, the sentence says these days are quieter.
    """
    others = overall.drop(baseline, errors="ignore")
    if others.empty:
        return f"No {what} falls on an open day in these dates, so there is nothing to compare."
    best = others.idxmax()
    if baseline not in overall.index or overall[baseline] <= 0:
        if len(others) == 1:
            lead = f"{scope}, {best} averaged {fmt(others[best], unit)} on an open day"
        else:
            lead = f"{scope}, {best} is the busiest {what} ({fmt(others[best], unit)} on an average open day)"
        return f"{lead}; there are no {baseline_text(baseline)}s here to compare with{note}."
    pct = 100 * (others[best] - overall[baseline]) / overall[baseline]
    if pct < 0:
        # even the best special day is below an ordinary day, so do not call it "busiest"
        best_text = best if len(others) == 1 else f"{best}, the best of them,"
        return (f"{scope}, {what}s are quieter: {best_text} averaged {fmt(others[best], unit)} on an open day, "
                f"{abs(pct):.0f}% below {baseline_text(baseline, article=True)}{note}.")
    if len(others) == 1:
        lead = f"{scope}, {best} averaged {fmt(others[best], unit)} on an open day"
    else:
        lead = f"{scope}, {best} is the busiest {what} ({fmt(others[best], unit)} on an average open day)"
    return f"{lead}, {pct:.0f}% above {baseline_text(baseline, article=True)}{note}."


def baseline_text(baseline, article=False):
    """'No holiday' -> '(an) ordinary day', 'No event' -> '(a) day with no event'."""
    if baseline == "No holiday":
        return "an ordinary day" if article else "ordinary day"
    return "a day with no event" if article else "day with no event"


def render(df, controls):
    st.markdown(f"Each bar is the **average open day** of {controls['measure_label'].lower()} "
                "for one store. Closed days and days with missing sales are left out, "
                "so a closed holiday does not look like a slow one.")

    if not controls["stores"]:
        st.info(empty_message(controls))
        return
    days = open_days(filter_df(df, controls["stores"], controls["start"], controls["end"]))
    if days.empty:
        st.info(empty_message(controls))
        return

    # Plain labels for month and Brock session (the data holds numbers and codes).
    days = days.assign(
        month_name=days["month"].map(lambda m: MONTH_ORDER[m - 1]),
        brock_session=days["brock_session"].map(SESSION_NAMES).fillna("Other"),
    )
    unit = controls["unit"]
    label = controls["measure_label"]
    scope = scope_text(days)

    # 1. Weekday
    chart, overall = pattern_chart(days, "weekday_name", WEEKDAY_ORDER, "Day of the week",
                                   f"{label} on an average open day, by weekday", controls)
    st.altair_chart(chart, width="stretch")
    st.caption(high_low_sentence(overall, unit, "weekday", scope))

    # 2. Month
    chart, overall = pattern_chart(days, "month_name", MONTH_ORDER, "Month",
                                   f"{label} on an average open day, by month", controls)
    st.altair_chart(chart, width="stretch")
    st.caption(high_low_sentence(overall, unit, "month", scope))

    # 3. Holidays
    chart, overall = pattern_chart(days, "holiday_name", HOLIDAY_ORDER, "Holiday",
                                   f"{label} on holidays vs ordinary days", controls)
    st.altair_chart(chart, width="stretch")
    st.caption(vs_baseline_sentence(overall, "No holiday", unit, "holiday", scope,
                                    note=" (holidays when a store was closed are left out)"))

    # 4. Festivals
    chart, overall = pattern_chart(days, "event_name", EVENT_ORDER, "Festival or event",
                                   f"{label} during festivals vs no event", controls)
    st.altair_chart(chart, width="stretch")
    st.caption(vs_baseline_sentence(overall, "No event", unit, "festival", scope))

    # 5. Brock session
    chart, overall = pattern_chart(days, "brock_session", SESSION_ORDER, "Brock University session",
                                   f"{label} on an average open day, by Brock session", controls)
    st.altair_chart(chart, width="stretch")
    st.caption(high_low_sentence(overall, unit, "part of the Brock year", scope))
