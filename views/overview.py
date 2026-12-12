"""Overview page: how each store is doing compared with a year earlier.

Four headline tiles (sales, customers, sales per customer, customers per staff
hour) with the change vs the same dates one year earlier, a map of the chosen
stores, and a small table of the chosen measure by store.
"""

import pandas as pd
import streamlit as st

import charts
import data_prep

NO_DATA = "no data a year earlier"
# Opening date per store, from the stores file.
OPENED = data_prep.load_stores().set_index("store_id")["opened"]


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


def totals(days):
    """Sums and ratios for one period. `days` must already be open days only."""
    sales = days["total_sales"].sum()
    customers = days["customers"].sum()
    staff = days["staff_hours"].sum()
    return {
        "sales": sales,
        "customers": customers,
        "per_customer": sales / customers if customers > 0 else None,
        "per_staff_hour": customers / staff if staff > 0 else None,
    }


def pct_change(now, before):
    """Delta text for a metric tile, or None when there is nothing to compare with."""
    if before is None or now is None or pd.isna(before) or before == 0:
        return None
    return f"{100 * (now - before) / before:+.1f}% vs a year earlier"


def show_metric(column, label, value_text, delta, part_year=False):
    """One tile. Without year-earlier data the delta says so, in grey, with no arrow.

    part_year: a chosen store opened inside the year-earlier dates, so the delta is tagged
    "(part year)", as in the table below.
    """
    if delta is None:
        column.metric(label, value_text, NO_DATA, delta_color="off", delta_arrow="off")
    else:
        column.metric(label, value_text, delta + (" (part year)" if part_year else ""))


def change_cell(now, before, tag=""):
    """Table cell such as '+4.2%', with a tag for part-year comparisons."""
    change = pct_change(now, before)
    return change.split(" ")[0] + tag if change else NO_DATA


def partial_stores(now_days, start):
    """Chosen stores that opened after the first year-earlier day, so the comparison is not like for like.

    A store with no year-earlier days at all just shows 'no data a year earlier' instead.
    """
    year_earlier_start = start - pd.DateOffset(years=1)
    return [s for s in sorted(set(now_days["store_id"])) if OPENED[s] > year_earlier_start]


def join_names(store_ids):
    """'A', 'A and B', 'A, B and C' from store ids."""
    names = [charts.STORE_NAMES[s] for s in store_ids]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def format_value(value, unit):
    """$ amounts with a dollar sign, counts with commas."""
    if pd.isna(value):
        return "-"
    return f"${value:,.0f}" if unit == "$" else f"{value:,.0f}"


def render(df, controls):
    st.markdown("How the chosen stores did in the chosen dates, compared with the same dates one year earlier.")

    stores, start, end = controls["stores"], pd.Timestamp(controls["start"]), pd.Timestamp(controls["end"])
    now_days = data_prep.open_days(data_prep.filter_df(df, stores, start, end))
    if now_days.empty:
        st.info(empty_message(controls))
        return

    # Same stores, same dates, one year earlier.
    one_year = pd.DateOffset(years=1)
    before_days = data_prep.open_days(data_prep.filter_df(df, stores, start - one_year, end - one_year))
    now = totals(now_days)
    before = totals(before_days) if not before_days.empty else {k: None for k in now}

    # Stores that were not open for all of the year-earlier dates (Niagara Falls opened 2024-05-17).
    partial = partial_stores(now_days, start)
    part_year = bool(partial) and not before_days.empty

    # ------------------------------------------------------------ metric tiles
    c1, c2, c3, c4 = st.columns(4)
    show_metric(c1, "Total sales", f"${now['sales']:,.0f}", pct_change(now["sales"], before["sales"]), part_year)
    show_metric(c2, "Customers", f"{now['customers']:,.0f}", pct_change(now["customers"], before["customers"]),
                part_year)
    show_metric(c3, "Sales per customer",
                f"${now['per_customer']:,.2f}" if now["per_customer"] else "-",
                pct_change(now["per_customer"], before["per_customer"]), part_year)
    show_metric(c4, "Customers per staff hour",
                f"{now['per_staff_hour']:,.1f}" if now["per_staff_hour"] else "-",
                pct_change(now["per_staff_hour"], before["per_staff_hour"]), part_year)

    note = ("Totals count open days only; days with missing sales are left out, never counted as zero."
            " Sales per customer is total sales divided by customers.")
    if partial and not before_days.empty:
        note += (f" {join_names(partial)} {'was' if len(partial) == 1 else 'were'} not open for all of the "
                 "year-earlier dates, so part of each change above comes from "
                 f"{'that store' if len(partial) == 1 else 'those stores'} opening, not from growth.")
    st.caption(note)

    # ------------------------------------------------------------ map
    st.subheader("Where the chosen stores are")
    shops = data_prep.load_stores()
    shops = shops[shops["store_id"].isin(stores)].copy()
    shops["color"] = shops["store_id"].map(charts.STORE_COLORS)
    st.map(shops, latitude="latitude", longitude="longitude", color="color", size=400, zoom=9)
    st.caption("Each dot is one chosen store, in the same colour it has on every chart.")

    # ------------------------------------------------------------ table by store
    measure, label, unit = controls["measure"], controls["measure_label"], controls["unit"]
    st.subheader("How each store did")
    total_col = f"{label} in these dates"
    averages = data_prep.avg_by(now_days, ["store_id"], measure).set_index("store_id")[measure]
    order = now_days.groupby("store_id")[measure].sum().sort_values(ascending=False).index

    rows = []
    for store_id in order:
        here = totals(now_days[now_days["store_id"] == store_id])
        prior_days = before_days[before_days["store_id"] == store_id]
        prior = totals(prior_days) if not prior_days.empty else {k: None for k in here}
        here["measure"] = now_days.loc[now_days["store_id"] == store_id, measure].sum()
        prior["measure"] = prior_days[measure].sum() if not prior_days.empty else None
        tag = " (part year)" if store_id in partial else ""
        rows.append({
            "Store": charts.STORE_NAMES[store_id],
            total_col: format_value(here["measure"], unit),
            "Change vs a year earlier": change_cell(here["measure"], prior["measure"], tag),
            "Average open day": format_value(averages[store_id], unit),
            "Open days": int((now_days["store_id"] == store_id).sum()),
            "Sales per customer ($)": f"${here['per_customer']:,.2f}" if here["per_customer"] else "-",
            "Sales per customer, change": change_cell(here["per_customer"], prior["per_customer"], tag),
            "Customers per staff hour": f"{here['per_staff_hour']:,.1f}" if here["per_staff_hour"] else "-",
            "Customers per staff hour, change": change_cell(here["per_staff_hour"],
                                                            prior["per_staff_hour"], tag),
        })
    table = pd.DataFrame(rows)
    st.dataframe(table, hide_index=True, width="stretch")

    top = table.iloc[0]
    if len(table) > 1:
        caption = (f"{top['Store']} had the most {label.lower()} in these dates "
                   f"({top[total_col]} over {top['Open days']} open days).")
    elif unit == "$":
        caption = f"{top['Store']} took {top[total_col]} in {label.lower()} over {top['Open days']} open days."
    else:
        caption = f"{top['Store']} served {top[total_col]} customers over {top['Open days']} open days."
    caption += " Each change compares the same store with the same dates one year earlier."
    for store_id in partial:
        opened = OPENED[store_id].strftime("%Y-%m-%d")
        if store_id in set(before_days["store_id"]):
            caption += (f" {charts.STORE_NAMES[store_id]} opened on {opened}, so it has no full year-earlier "
                        "period to compare with; its changes are marked (part year) and partly reflect the "
                        "opening, not growth.")
        else:
            caption += (f" {charts.STORE_NAMES[store_id]} opened on {opened}, so it has no year-earlier "
                        "days to compare with.")
    st.caption(caption)
