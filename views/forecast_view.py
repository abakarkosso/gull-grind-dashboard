"""Forecast page: what 2026 should look like, how far to trust it, and weather what-ifs.

The forecast always covers all of 2026 for the chosen stores; the sidebar date range
is ignored here. Models are fitted once and kept in memory, so moving a slider only
re-runs the (fast) prediction step.
"""

import pandas as pd
import streamlit as st

import charts
import data_prep
import forecast

HISTORY_YEARS = [2022, 2023, 2024, 2025]
MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


# ------------------------------------------------------------------ cached work

@st.cache_resource(show_spinner="Fitting the forecast models (first time only)...")
def store_models(_df):
    """One regression per store on all history (2022-2025). Fitted once per session."""
    return forecast.fit_store_models(_df, last_year=2025)


@st.cache_data(show_spinner="Running the 2025 test (first time only)...")
def backtest_result():
    """2025 test: fit on 2022-2024, forecast 2025, weekly error per store."""
    return forecast.backtest_2025()


@st.cache_data(show_spinner=False)
def forecast_for(_df, temp_shift, rain_pct, months):
    """Daily 2026 forecast for every store under one weather scenario."""
    return forecast.forecast_2026(temp_shift=temp_shift, rain_pct=rain_pct, months=months,
                                  models=store_models(_df), history=_df)


@st.cache_data(show_spinner=False)
def price_steps(_df):
    return data_prep.detect_price_shifts(_df)


# ------------------------------------------------------------------ helpers

def add_period(frame, period):
    """Add a 'period' column: week of the year 1-52 (day 358+ folded into week 52) or month name."""
    if period == "Weekly":
        week = (frame["date"].dt.day_of_year - 1) // 7 + 1
        return frame.assign(period=week.clip(upper=52))
    return frame.assign(period=frame["date"].dt.month.map(lambda m: MONTH_NAMES[m - 1]),
                        month_no=frame["date"].dt.month)


def period_order(frame, period):
    return "period" if period == "Weekly" else "month_no"


def comparison_table(df, fc, stores, period):
    """Per store and period: 2026 forecast and 2025 actual, both in $."""
    fc = add_period(fc[fc["store_id"].isin(stores)], period)
    actual = data_prep.open_days(df[(df["year"] == 2025) & df["store_id"].isin(stores)])
    actual = add_period(actual, period)
    keys = ["store_id", "period"] + (["month_no"] if period == "Monthly" else [])
    f = fc.groupby(keys, as_index=False)["forecast_total_sales"].sum()
    a = actual.groupby(keys, as_index=False)["total_sales"].sum()
    out = f.merge(a, on=keys, how="left").fillna({"total_sales": 0.0})
    out["store_name"] = out["store_id"].map(charts.STORE_NAMES)
    return out.sort_values(["store_id", period_order(out, period)]).reset_index(drop=True)


def fit_sentence(store, r2, mape):
    name = charts.STORE_NAMES[store]
    text = (f"For **{name}** the model explains {100 * r2:.0f}% of the day-to-day percentage ups and downs "
            f"in this store's sales (R² = {r2:.2f})")
    if mape is None:
        return text + "; it could not be tested on 2025 because it had no earlier history."
    return (text + f"; in the 2025 test (fitted on 2022-2024 only) its weekly total was off by "
            f"{mape:.1f}% on average, so a typical week's forecast could be about {mape:.0f}% too high or too low.")


def method_text(steps):
    """Plain description of the model, matching forecast.STORE_CHOICES and the latest price step."""
    text = ("Each store has its own regression that predicts a day's sales from the weekday, month, holidays, "
            "festivals, promotions, the Brock calendar, the daily high and rain. "
            "Downtown St. Catharines dipped in late 2024, so it continues its latest level with no growth; "
            "Port Dalhousie, open April to October only, is fitted on those months with a steady growth trend, "
            "as are Niagara-on-the-Lake and Brock University Campus. "
            "Niagara Falls (opened 2024-05-17) uses its own short history, and its slower first three months "
            "are not carried into the forecast; in the 2025 test, before it had seen every month, it borrowed "
            "month, holiday and Brock calendar patterns from Niagara-on-the-Lake.")
    if steps:
        last = steps[-1]
        text += (" Past menu price rises are estimated from sales per customer, since the data has no price "
                 f"list; the latest is about {100 * last['pct']:+.1f}% from {last['date']:%B %Y}.")
    return text


# ------------------------------------------------------------------ page

def render(df, controls):
    st.markdown("What total sales should look like in 2026, how far you can trust the numbers, "
                "and what happens if the weather turns out warmer, colder, wetter or drier than usual.")

    stores = [s for s in controls["stores"] if s in data_prep.STORE_IDS]
    if not stores:
        st.info("Choose at least one store in the sidebar to see this page.")
        return

    # Weather what-if controls: a hot or rainy summer (or year)
    scope = st.radio("Apply the weather change to", ["Summer (Jun–Aug)", "Whole year"], horizontal=True,
                     key="fc_scope")
    months = forecast.SUMMER_MONTHS if scope.startswith("Summer") else None
    when = "summer" if months else "year"
    typical_rain = forecast.typical_rainy_pct(df, HISTORY_YEARS, months)
    col1, col2 = st.columns(2)
    temp_shift = col1.slider(f"Temperature vs a typical year (°C, {when})", min_value=-5.0, max_value=5.0,
                             value=0.0, step=0.5, key="fc_temp",
                             help="Each day gets the typical daily high for its date, plus this shift.")
    rain_pct = col2.slider(f"Rainy days vs typical (%) - in a typical {when} {typical_rain}% of days are rainy",
                           min_value=-50, max_value=50, value=0, step=10, key="fc_rain",
                           help="-50 = half as many rainy days as usual in every month, +50 = 1.5 times as many. "
                                "0 = the usual number.")

    fc = forecast_for(df, float(temp_shift), float(rain_pct), months)
    base = forecast_for(df, 0.0, 0.0, None)
    total = fc.loc[fc["store_id"].isin(stores), "forecast_total_sales"].sum()
    base_total = base.loc[base["store_id"].isin(stores), "forecast_total_sales"].sum()
    change = 100 * (total - base_total) / base_total if base_total else 0.0
    gap = total - base_total
    st.metric("Total 2026 forecast sales for the chosen stores ($)", f"${total:,.0f}",
              delta=f"{change:+.1f}% vs typical weather ({'+' if gap >= 0 else '-'}${abs(gap):,.0f})",
              delta_color="normal" if round(gap) != 0 else "off")
    st.caption("The forecast always covers all of 2026 (January 1 to December 31) for the chosen stores; "
               "the date range in the sidebar only applies to the history pages.")

    # 2025 actual vs 2026 forecast on one chart
    period = st.radio("Show totals per", ["Weekly", "Monthly"], horizontal=True, key="fc_period")
    table = comparison_table(df, fc, stores, period)
    keys = ["period"] + (["month_no"] if period == "Monthly" else [])
    chain = table.groupby(keys, as_index=False)[["forecast_total_sales", "total_sales"]].sum()
    chain = chain.sort_values(period_order(chain, period))
    long = pd.concat([
        pd.DataFrame({"period": chain["period"], "value": chain["total_sales"], "Year": "2025 actual"}),
        pd.DataFrame({"period": chain["period"], "value": chain["forecast_total_sales"], "Year": "2026 forecast"}),
    ], ignore_index=True)
    word = "week" if period == "Weekly" else "month"
    x_label = "Week of the year (1-52)" if period == "Weekly" else "Month"
    chart = charts.line_chart(long, "period", "value", "Year",
                              f"Total sales per {word}: 2025 actual vs 2026 forecast",
                              x_label, charts.axis_title(f"Total sales per {word}", "$"))
    st.altair_chart(chart, width="stretch")
    actual_total = chain["total_sales"].sum()
    diff = 100 * (chain["forecast_total_sales"].sum() - actual_total) / actual_total if actual_total else 0.0
    st.caption(f"Grey is what the chosen stores actually sold in 2025, orange is the 2026 forecast under the "
               f"weather above; for the full year the forecast is {diff:+.1f}% vs 2025 "
               f"(2025 days with missing sales are left out).")

    period_name = "Week" if period == "Weekly" else "Month"
    shown = table.rename(columns={"store_name": "Store", "period": period_name,
                                  "forecast_total_sales": "2026 forecast ($)",
                                  "total_sales": "2025 actual ($)"})
    shown = shown[["Store", period_name, "2026 forecast ($)", "2025 actual ($)"]]
    st.dataframe(shown.round(0), hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(c, format="$%,.0f")
                                for c in ["2026 forecast ($)", "2025 actual ($)"]})
    st.caption(f"Forecast and 2025 actual total sales per store and {word}, in dollars.")

    # How it is made, then how far to trust it
    st.subheader("How the forecast is made")
    st.markdown(method_text(price_steps(df)))

    st.subheader("How far can you trust it?")
    models = store_models(df)
    test = backtest_result()
    st.markdown(f"Across all stores, the 2025 test was off by {test['overall']:.1f}% per store-week on average. "
                "The test used only what was known at the end of 2024, so it did not know about the menu "
                "price rise estimated for May 2025; that rise counts as part of its error.")
    for store in stores:
        if store in models:
            st.markdown(fit_sentence(store, models[store]["r2"], test["by_store"].get(store)))

    # Prices
    st.subheader("How prices are handled")
    steps = ", ".join(f"{s['date']:%Y-%m} ({100 * s['pct']:+.1f}%)" for s in price_steps(df))
    st.markdown(
        f"Menu prices went up in steps in the past. The data has no price list, so the steps are "
        f"estimated from jumps in coffee and food sales per customer ({steps}). Before fitting, all "
        f"history is converted to late-2025 prices with these estimates; the model then learns how busy each store is, not old prices. "
        f"The planned +{100 * forecast.PRICE_STEP:.0f}% increase is applied once, only to days from "
        f"{forecast.PRICE_STEP_DATE} on, so no price increase is counted twice.")
