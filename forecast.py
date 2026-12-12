"""2026 sales forecast for Gull & Grind: one regression per store.

Method in plain words:
- For each store we fit an OLS regression of log(daily sales in late-2025 prices) on the
  calendar (weekday, month, holiday, festival, promo, Brock session) and the weather
  (daily high, its square, rain). Only open days with sales present are used.
- Past menu price steps (estimated from sales per customer, see data_prep) are removed
  first (sales / price index), so the model learns "how busy" a store is, not old prices.
  The planned +3% is put back once, from 2026-04-01.
- 2026 weather is not known, so each day gets the typical weather for that time of year.
  What-ifs shift the temperature and scale each month's typical rain share, in summer
  (Jun-Aug) or the whole year.

Run `python forecast.py` to write forecast_2026.csv, `python forecast.py --backtest` for the 2025 test.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from data_prep import clean_sales, load_calendar, load_sales, open_days, price_index

ROOT = Path(__file__).parent
PRICE_STEP_DATE = "2026-04-01"
PRICE_STEP = 0.03
SUMMER_MONTHS = (6, 7, 8)

# Jan-Feb 2022 sales sit 10-25% below the rest of the history in every store at once
# (an early-2022 slump), so that stretch is left out of model fitting.
TRAIN_START = "2022-03-01"

# Per-store choices, picked by backtest. Each lowered the weekly error in the 2025 test
# (fit <= 2024) and did not hurt a 2024 test (fit <= 2023):
# - trend: straight-line growth (log scale, so % per year). S02, S03 and S04 grow steadily.
#   S01 rose and then dipped in late 2024, so it gets no trend.
# - recent_months: a "latest level" dummy for the last N months of history; the forecast
#   continues that level. Used for S01, whose level shifted down in late 2024.
# - opening_months: a dummy for a new store's first N months, while customers find it; the
#   forecast leaves it off. Used for S05 (opened 2024-05-17).
# - borrow: while a store has not yet seen all 12 months (S05 in the 2025 test), its month,
#   holiday and Brock-session effects come from Niagara-on-the-Lake (S03), the other tourist
#   store. With 2024-2025 history S05 has seen every month and uses its own effects.
STORE_CHOICES = {
    "S01": {"trend": False, "recent_months": 3},
    "S02": {"trend": True},
    "S03": {"trend": True},
    "S04": {"trend": True},
    "S05": {"trend": False, "opening_months": 3, "borrow": "S03"},
}
BORROW_PREFIXES = ("month_", "holiday_", "brock_")

# Dummy groups: (column in the data, prefix, baseline level that gets no dummy)
DUMMIES = [
    ("weekday", "weekday_", 0),
    ("month", "month_", 1),
    ("holiday_name", "holiday_", "No holiday"),
    ("event_name", "event_", "No event"),
    ("brock_session", "brock_", "classes"),
]


# ---------------------------------------------------------------- typical weather

def typical_temperature(df, years):
    """Average daily high by day of year (1..366) over `years`, smoothed with a ±7-day circular window."""
    days = df[df["year"].isin(years)].drop_duplicates("date")
    by_day = days.groupby(days["date"].dt.day_of_year)["temp_high_c"].mean()
    by_day = by_day.reindex(range(1, 367)).interpolate(limit_direction="both")
    # wrap the year around so late December and early January smooth into each other
    wrapped = pd.concat([by_day.iloc[-7:], by_day, by_day.iloc[:7]])
    smooth = wrapped.rolling(15, center=True).mean().iloc[7:-7]
    return pd.Series(smooth.values, index=range(1, 367), name="temp_high_c")


def typical_rain_share(df, years):
    """Share of rainy (or snowy) days in each month (1..12) over `years`."""
    days = df[df["year"].isin(years)].drop_duplicates("date")
    return days.groupby("month")["is_rainy"].mean().rename("rain")


def typical_rainy_pct(df, years, months=None):
    """Share of days with rain or snow in `years` (only `months` if given), as a whole percent."""
    days = df[df["year"].isin(years)].drop_duplicates("date")
    if months is not None:
        days = days[days["month"].isin(months)]
    return int(round(100 * days["is_rainy"].mean()))


def add_typical_weather(frame, temp, rain_share, temp_shift=0.0, rain=None, rain_pct=0.0, months=None):
    """Put typical temperature and rain share on each row, then apply the what-if.

    temp_shift: °C added to the typical high. rain_pct: % change in each month's typical
    rain share (-50 = half as many rainy days, capped at 100% of days). Both apply only to
    `months` (None = the whole year). rain: a fixed 0-1 share for every day instead.
    """
    frame = frame.copy()
    hit = frame["month"].isin(months).values if months is not None else np.ones(len(frame), bool)
    frame["temp_high_c"] = temp.loc[frame["date"].dt.day_of_year].values + np.where(hit, temp_shift, 0.0)
    if rain is None:
        share = frame["month"].map(rain_share).values
        frame["is_rainy"] = np.where(hit, np.clip(share * (1 + rain_pct / 100), 0.0, 1.0), share)
    else:
        frame["is_rainy"] = float(rain)
    return frame


# ---------------------------------------------------------------- regression

def build_features(frame, store_id):
    """Design matrix for one store: dummies, promo, temperature, temp², rain (+ trend if chosen).

    History and calendar rows get the same set of possible columns; fit/predict line them up.
    """
    X = pd.DataFrame(index=frame.index)
    X["const"] = 1.0
    for col, prefix, base in DUMMIES:
        for level in sorted(frame[col].dropna().unique(), key=str):
            if level != base:
                X[f"{prefix}{level}"] = (frame[col] == level).astype(float)
    X["promo"] = frame["promo"].astype(float)
    X["temp"] = frame["temp_high_c"]
    X["temp_sq"] = frame["temp_high_c"] ** 2
    X["rain"] = frame["is_rainy"].astype(float)
    if STORE_CHOICES[store_id]["trend"]:
        X["trend_years"] = (frame["date"] - pd.Timestamp("2022-01-01")).dt.days / 365.25
    return X


def add_price_index(df):
    """Attach the daily price index (1.0 = late-2025 prices)."""
    return df.merge(price_index(df), on="date", how="left")


def borrowed_offset(X, donor):
    """Log-sales effect of month and holiday dummies taken from the donor store's model."""
    cols = [c for c in donor["model"].params.index if c.startswith(BORROW_PREFIXES)]
    return X.reindex(columns=cols, fill_value=0.0) @ donor["model"].params[cols]


def fix_missing_baselines(X, rows):
    """If a store never has a group's baseline level (S02 is never open in January), the
    group's dummies plus the constant are collinear, so the first dummy of that group
    becomes the baseline instead."""
    for col, prefix, base in DUMMIES:
        group = [c for c in X if c.startswith(prefix)]
        if group and not (rows[col] == base).any():
            X = X.drop(columns=group[0])
    return X


def fit_store_models(df, last_year=2025):
    """Fit one OLS per store on open days with sales, TRAIN_START..last_year.

    Returns {store_id: {"model", "r2", "columns", "smear", "borrow"}}.
    y = log(total_sales / price_index). smear = mean(exp(residual)), which turns the
    log-scale prediction back into an average in dollars.
    """
    df = add_price_index(df) if "price_index" not in df else df
    hist = open_days(df)
    hist = hist[(hist["date"] >= TRAIN_START) & (hist["year"] <= last_year)]
    models = {}
    # donors first, so a borrowing store can use them
    order = sorted(STORE_CHOICES, key=lambda s: "borrow" in STORE_CHOICES[s])
    for store in order:
        rows = hist[hist["store_id"] == store]
        if rows.empty:                              # store not open yet in the fit years
            continue
        y = np.log(rows["total_sales"] / rows["price_index"])
        X = build_features(rows, store)
        donor = STORE_CHOICES[store].get("borrow")
        # borrow only while the store has not yet seen every month
        borrow = donor if donor and rows["month"].nunique() < 12 else None
        offset = pd.Series(0.0, index=rows.index)
        if borrow:
            offset = borrowed_offset(X, models[borrow])
            X = X.drop(columns=[c for c in X if c.startswith(BORROW_PREFIXES)])
        ramp = STORE_CHOICES[store].get("opening_months")
        if ramp:
            first_day = rows["date"].min()
            X["opening_period"] = (rows["date"] < first_day + pd.DateOffset(months=ramp)).astype(float)
        recent = STORE_CHOICES[store].get("recent_months")
        if recent:
            cut = rows["date"].max() - pd.DateOffset(months=recent)
            X["recent_level"] = (rows["date"] > cut).astype(float)
        X = X.loc[:, (X != 0).any()]               # drop dummies that never happen
        X = fix_missing_baselines(X, rows)
        model = sm.OLS(y - offset, X).fit()
        resid = model.resid
        # R² of the full prediction (borrowed part included) on the log scale
        r2 = 1 - (resid ** 2).sum() / ((y - y.mean()) ** 2).sum()
        models[store] = {"model": model, "r2": float(r2), "columns": list(X.columns),
                         "smear": float(np.mean(np.exp(resid))), "borrow": borrow}
    return {s: models[s] for s in STORE_CHOICES if s in models}


def predict(models, frame, temp_shift=0.0, rain=None, weather_years=None, weather_df=None,
            rain_pct=0.0, months=None):
    """Forecast total sales for calendar-like rows (date, store_id, open, calendar columns).

    Weather is the typical weather of `weather_years` in `weather_df` (default: all history),
    with the what-if from add_typical_weather (temp_shift, rain_pct, months, or a fixed rain).
    Result is in late-2025 prices (price index 1.0); closed days are 0.0.
    """
    if weather_df is None:
        weather_df = clean_sales(load_sales())
    if weather_years is None:
        weather_years = sorted(weather_df["year"].unique())
    temp = typical_temperature(weather_df, weather_years)
    rain_share = typical_rain_share(weather_df, weather_years)
    frame = add_typical_weather(frame, temp, rain_share, temp_shift, rain, rain_pct, months)

    out = []
    for store, fit in models.items():
        rows = frame[frame["store_id"] == store]
        X = build_features(rows, store)
        X["recent_level"] = 1.0                    # the future continues the latest level
        log_pred = X.reindex(columns=fit["columns"], fill_value=0.0) @ fit["model"].params
        if fit["borrow"]:
            log_pred = log_pred + borrowed_offset(X, models[fit["borrow"]])
        sales = np.exp(log_pred) * fit["smear"]
        if "rain" in fit["columns"]:
            # average of a dry-day and a rainy-day forecast, weighted by the rain share
            share = rows["is_rainy"].astype(float)
            b = fit["model"].params["rain"]
            sales = sales / np.exp(b * share) * (1 - share + share * np.exp(b))
        sales = np.where(rows["open"] == 1, sales, 0.0)
        out.append(pd.DataFrame({"date": rows["date"], "store_id": store,
                                 "forecast_total_sales": sales}))
    return pd.concat(out).sort_values(["date", "store_id"]).reset_index(drop=True)


# ---------------------------------------------------------------- 2026 forecast

def forecast_2026(temp_shift=0.0, rain=None, price_step=True, models=None, history=None,
                  rain_pct=0.0, months=None):
    """1,825 rows: date, store_id, forecast_total_sales for every 2026 calendar day.

    Fitted on all history (prices already in late-2025 terms), typical weather from 2022-2025.
    What-if: temp_shift (°C) and rain_pct (% change in rainy days) on `months`
    (e.g. SUMMER_MONTHS; None = whole year); rain = a fixed 0-1 share for every day.
    The planned +3% is applied once, only from 2026-04-01, and only when price_step=True.
    """
    history = clean_sales(load_sales()) if history is None else history
    models = fit_store_models(history, last_year=2025) if models is None else models
    cal = load_calendar()
    fc = predict(models, cal, temp_shift, rain, weather_years=[2022, 2023, 2024, 2025], weather_df=history,
                 rain_pct=rain_pct, months=months)
    if price_step:
        after = fc["date"] >= pd.Timestamp(PRICE_STEP_DATE)
        fc.loc[after, "forecast_total_sales"] *= 1 + PRICE_STEP
    fc["forecast_total_sales"] = fc["forecast_total_sales"].round(2)
    return fc


# ---------------------------------------------------------------- accuracy

def weekly_mape(actual, forecast):
    """Grader formula. Both frames: date, store_id, value (third column).

    Sum by store and Monday-Sunday week over days that have an actual value, then
    MAPE = 100 * mean(|actual - forecast| / actual) over store-weeks with actual > 0.
    """
    a = actual.rename(columns={actual.columns[2]: "actual"})
    f = forecast.rename(columns={forecast.columns[2]: "forecast"})
    both = a.merge(f, on=["date", "store_id"], how="left").dropna(subset=["actual"])
    both["week_start"] = both["date"] - pd.to_timedelta(both["date"].dt.day_of_week, unit="D")
    weeks = both.groupby(["store_id", "week_start"])[["actual", "forecast"]].sum()
    weeks = weeks[weeks["actual"] > 0]
    return float((100 * (weeks["actual"] - weeks["forecast"]).abs() / weeks["actual"]).mean())


def backtest(test_year=2025):
    """Fit on years before test_year, forecast test_year with typical weather from the fit years.

    No look-ahead: the price steps are estimated from the fit years only, so the forecast
    stays at the last price level seen before test_year (a price change during the test
    year is not known in advance and counts as forecast error). The test year's own
    calendar (open, holiday, event, Brock session, promo) is used, as the 2026 plan is.
    Returns {"overall", "by_store", "r2"}.
    """
    clean = clean_sales(load_sales())
    history = clean.merge(price_index(clean[clean["year"] < test_year]), on="date", how="left")
    fit_years = sorted(y for y in history["year"].unique() if y < test_year)
    models = fit_store_models(history, last_year=test_year - 1)
    test = history[history["year"] == test_year]
    # in the last fit-year price level: the price index is 1.0 on every test-year day
    fc = predict(models, test, weather_years=fit_years, weather_df=history)
    actual = open_days(test)[["date", "store_id", "total_sales"]]
    by_store = {s: weekly_mape(actual[actual["store_id"] == s], fc[fc["store_id"] == s]) for s in models}
    return {"overall": weekly_mape(actual[actual["store_id"].isin(models)], fc),
            "by_store": by_store, "r2": {s: m["r2"] for s, m in models.items()}}


def backtest_2025():
    """Weekly MAPE of the 2025 test (fit <= 2024): {"overall": float, "by_store": {id: float}}."""
    result = backtest(2025)
    return {"overall": result["overall"], "by_store": result["by_store"]}


def main():
    if "--backtest" in sys.argv:
        result = backtest_2025()
        r2 = {s: m["r2"] for s, m in fit_store_models(clean_sales(load_sales())).items()}
        print(f"overall mape={result['overall']:.1f}")
        for store, mape in result["by_store"].items():
            print(f"{store} r2={r2[store]:.2f} mape={mape:.1f}")
    else:
        forecast_2026().to_csv(ROOT / "forecast_2026.csv", index=False, float_format="%.2f")
        print("wrote forecast_2026.csv")


if __name__ == "__main__":
    main()
