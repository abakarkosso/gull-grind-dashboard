"""Data layer for the Gull & Grind dashboard.

Loads the three CSVs, cleans the daily sales, and gives the helpers every page uses
for averages. Rule used everywhere: averages use OPEN days with sales present only.
A closed day is not a slow day, and a missing value is not a zero.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).parent
DATA = ROOT / "data"

STORE_IDS = ["S01", "S02", "S03", "S04", "S05"]
WEEKDAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

# Price-step search settings (see detect_price_shifts).
MIN_STEP_PCT = 0.02      # a step smaller than 2% is treated as noise
MIN_SSE_DROP = 0.30      # a new step must remove at least 30% of the remaining misfit
MAX_STEPS = 4


# ---------------------------------------------------------------- loading

def load_sales():
    """Raw daily sales, exactly as in the CSV (only the date is parsed)."""
    return pd.read_csv(DATA / "gull_grind_daily_sales.csv", parse_dates=["date"])


def load_stores():
    """One row per store, with the opening date parsed."""
    return pd.read_csv(DATA / "gull_grind_stores.csv", parse_dates=["opened"])


def add_calendar_columns(df):
    """Add the date and holiday/event columns shared by history and the 2026 calendar."""
    df = df.copy()
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["weekday"] = df["date"].dt.day_of_week                     # 0 = Monday
    df["weekday_name"] = df["weekday"].map(lambda i: WEEKDAY_NAMES[i])
    # Monday of the week the day falls in
    df["week_start"] = df["date"] - pd.to_timedelta(df["weekday"], unit="D")
    df["is_holiday"] = df["holiday"].notna() & (df["holiday"] != "")
    df["has_event"] = df["event"].notna() & (df["event"] != "")
    df["holiday_name"] = df["holiday"].where(df["is_holiday"], "No holiday")
    df["event_name"] = df["event"].where(df["has_event"], "No event")
    return df


def load_calendar():
    """2026 plan (open days, promos, holidays, events) with the same calendar columns as clean_sales."""
    cal = pd.read_csv(DATA / "gull_grind_calendar_2026.csv", parse_dates=["date"])
    return add_calendar_columns(cal)


# ---------------------------------------------------------------- cleaning

def clean_sales(raw):
    """Tidy daily frame: all raw columns plus derived ones. Keeps every row (6,438)."""
    df = add_calendar_columns(raw)

    # Missing sales on an open day stay NaN (never 0). We just flag them.
    df["sales_missing"] = (df["open"] == 1) & df["total_sales"].isna()

    # Temperature is one regional series (same for all stores on a date), so we
    # interpolate it on the list of dates, then copy it back to every store.
    df["temp_filled"] = df["temp_high_c"].isna()
    daily_temp = df.groupby("date")["temp_high_c"].first().sort_index()
    daily_temp = daily_temp.interpolate(method="linear", limit_direction="both")
    df["temp_high_c"] = df["date"].map(daily_temp)

    # Rainy day = weather recorded as rain or snow. (In this data that is the
    # same set of days as precip_mm > 0; we use the weather column.)
    df["is_rainy"] = df["weather"].isin(["rain", "snow"])

    # Ratios only make sense on open days with sales and a non-zero denominator.
    has_sales = (df["open"] == 1) & df["total_sales"].notna()
    ok_cust = has_sales & (df["customers"] > 0)
    ok_staff = has_sales & (df["staff_hours"] > 0)
    df["sales_per_customer"] = np.where(ok_cust, df["total_sales"] / df["customers"].where(ok_cust), np.nan)
    df["customers_per_staff_hour"] = np.where(ok_staff, df["customers"] / df["staff_hours"].where(ok_staff), np.nan)
    return df


# ---------------------------------------------------------------- filters and averages

def filter_df(df, stores, start, end):
    """Rows for the chosen stores between start and end (both included)."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    keep = df["store_id"].isin(stores) & (df["date"] >= start) & (df["date"] <= end)
    return df[keep]


def open_days(df):
    """Open days with sales present. THE only source of averages."""
    return df[(df["open"] == 1) & df["total_sales"].notna()]


def avg_by(df, group_cols, measure):
    """Average of `measure` per group, over open days only."""
    days = open_days(df)
    return days.groupby(group_cols, as_index=False, observed=True)[measure].mean()


def ratio_by(df, group_cols, num, den):
    """sum(num) / sum(den) per group over open days, in a column called 'ratio'."""
    sums = open_days(df).groupby(group_cols, as_index=False, observed=True)[[num, den]].sum()
    sums["ratio"] = sums[num] / sums[den].where(sums[den] > 0)
    return sums[group_cols + ["ratio"]]


def promo_vs_ordinary(df, measure):
    """Per store: average promo day vs average ordinary day on the same weekdays.

    Ordinary day = open, no promo, no holiday. To compare like with like, the
    ordinary average is weighted by how many promo days fell on each weekday.
    """
    days = open_days(df)
    rows = []
    for store_id, store_days in days.groupby("store_id"):
        promo = store_days[store_days["promo"] == 1]
        ordinary = store_days[(store_days["promo"] == 0) & ~store_days["is_holiday"]]
        if promo.empty or ordinary.empty:
            continue
        promo_count = promo.groupby("weekday").size()                 # promo days per weekday
        ordinary_mean = ordinary.groupby("weekday")[measure].mean()   # ordinary avg per weekday
        common = promo_count.index.intersection(ordinary_mean.index)
        if len(common) == 0:
            continue
        weights = promo_count[common] / promo_count[common].sum()
        ordinary_avg = float((ordinary_mean[common] * weights).sum())
        promo_avg = float(promo[promo["weekday"].isin(common)][measure].mean())
        rows.append({
            "store_id": store_id,
            "promo_avg": promo_avg,
            "ordinary_avg": ordinary_avg,
            "pct_diff": 100 * (promo_avg - ordinary_avg) / ordinary_avg,
        })
    return pd.DataFrame(rows, columns=["store_id", "promo_avg", "ordinary_avg", "pct_diff"])


# ---------------------------------------------------------------- price levels

def monthly_price_effects(df):
    """One number per month: the log price level of coffee + food per customer.

    Daily regression on open days:
        log((coffee + food) / customers) = month-of-data effect + store effect
            + store x month-of-year effect + weekday effect + promo effect
    The month-of-data effects (one per calendar month 2022-01 .. 2025-12) are returned.
    Ice cream is left out because its share swings with the weather.
    """
    days = open_days(df)
    days = days[days["customers"] > 0].sort_values("date")
    y = np.log((days["coffee_sales"] + days["food_sales"]) / days["customers"])

    period = days["date"].dt.to_period("M").astype(str)
    X = pd.get_dummies(period, prefix="ym", dtype=float)            # one dummy per month, no constant
    X = X.join(pd.get_dummies(days["store_id"], prefix="store", drop_first=True, dtype=float))

    # Store x month-of-year: each store's own seasonal pattern, measured against
    # S01 and against that store's first open month (otherwise the model cannot be solved).
    store_month = days["store_id"] + "_m" + days["month"].astype(str)
    sxm = pd.get_dummies(store_month, dtype=float)
    first_month = days.groupby("store_id")["month"].min()
    drop = [f"S01_m{m}" for m in range(1, 13)] + [f"{s}_m{m}" for s, m in first_month.items()]
    sxm = sxm.drop(columns=[c for c in drop if c in sxm.columns])
    X = X.join(sxm)

    X = X.join(pd.get_dummies(days["weekday"], prefix="wd", drop_first=True, dtype=float))
    X["promo"] = days["promo"].astype(float)

    fit = sm.OLS(y, X).fit()
    month_cols = [c for c in X.columns if c.startswith("ym_")]
    effects = fit.params[month_cols]
    effects.index = pd.to_datetime([c[3:] for c in month_cols])     # 1st of each month
    return effects.sort_index()


def fit_steps(effects, step_dates):
    """Fit monthly effects = month-of-year pattern + one jump per step date.

    Returns (sum of squared misfit, list of step sizes in log points).
    The month-of-year dummies soak up the regular seasonal swing (e.g. Jan/Feb),
    so only lasting level changes show up as steps.
    """
    X = pd.get_dummies(effects.index.month, dtype=float)
    X.index = effects.index
    for d in step_dates:
        X[str(d.date())] = (effects.index >= d).astype(float)
    if np.linalg.matrix_rank(X.values) < X.shape[1]:
        # these steps cannot be told apart from the seasonal pattern (short history): skip them
        return np.inf, [np.nan] * len(step_dates)
    fit = sm.OLS(effects.values, X.values).fit()
    return fit.ssr, list(fit.params[12:])


def detect_price_shifts(df):
    """Find the menu price steps: [{"date": 1st of month, "pct": size as a fraction}].

    Greedy search: try every month as a new step, keep the one that cuts the
    misfit most, repeat. Stop when the best new step removes less than 30% of
    the remaining misfit or is smaller than 2%. A step that shrinks below 2% once
    later steps are added is dropped again (with a short history, the start of a
    year can look like a step until the real one is found).
    """
    effects = monthly_price_effects(df)
    candidates = list(effects.index[1:])
    chosen = []
    misfit, _ = fit_steps(effects, [])
    while len(chosen) < MAX_STEPS:
        trials = [(fit_steps(effects, sorted(chosen + [d]))[0], d) for d in candidates if d not in chosen]
        best_misfit, best_date = min(trials)
        _, sizes = fit_steps(effects, sorted(chosen + [best_date]))
        new_size = sizes[sorted(chosen + [best_date]).index(best_date)]
        if (misfit - best_misfit) / misfit < MIN_SSE_DROP or np.exp(new_size) - 1 < MIN_STEP_PCT:
            break
        chosen.append(best_date)
        misfit = best_misfit

    chosen = sorted(chosen)
    _, sizes = fit_steps(effects, chosen)
    while chosen and min(np.exp(sizes) - 1) < MIN_STEP_PCT:
        chosen.pop(int(np.argmin(sizes)))
        _, sizes = fit_steps(effects, chosen)
    return [{"date": pd.Timestamp(d), "pct": float(np.exp(s) - 1)} for d, s in zip(chosen, sizes)]


def price_index(df):
    """Daily price level 2022-01-01..2025-12-31, = 1.0 at the latest level found in `df`.

    Before each step the level is divided by (1 + pct), so dividing sales by this
    index expresses every day in the prices of the end of `df` (late 2025 for the full
    history). Steps are found from `df` only, so passing only the years up to 2024
    gives an index that knows nothing about later price changes (used by the backtest).
    """
    dates = pd.date_range("2022-01-01", "2025-12-31", freq="D")
    index = pd.Series(1.0, index=dates)
    for step in detect_price_shifts(df):
        index[dates < step["date"]] /= 1 + step["pct"]
    return pd.DataFrame({"date": dates, "price_index": index.values})


# ---------------------------------------------------------------- data quality

def data_quality_report(raw):
    """Counts and plain sentences for the About page. Takes the raw frame."""
    clean = clean_sales(raw)
    closed = raw[raw["open"] == 0]
    missing_sales = raw[(raw["open"] == 1) & raw["total_sales"].isna()].sort_values("date")
    missing_temp = raw[raw["temp_high_c"].isna()]
    closed_by_store = closed.groupby("store_id").size()
    return {
        "n_rows": int(len(raw)),
        "n_closed_days": int(len(closed)),
        "closed_by_store": {s: int(closed_by_store.get(s, 0)) for s in STORE_IDS},
        "n_missing_sales": int(len(missing_sales)),
        "missing_sales_rows": [
            {"date": row.date, "store_name": row.store_name} for row in missing_sales.itertuples()
        ],
        "n_missing_temp": int(len(missing_temp)),
        "n_missing_temp_dates": int(missing_temp["date"].nunique()),
        "price_shifts": detect_price_shifts(clean),
        "fixes": {
            "sales": "Days with missing sales are kept as missing: they are left out of every "
                     "average and of the forecast model, and never counted as zero.",
            "temp": "Missing daily highs are filled with a straight line between the day before "
                    "and the day after, because weather changes smoothly from day to day.",
        },
    }
