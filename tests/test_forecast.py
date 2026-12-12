"""Forecast tests: SPEC criteria 13, 14, 15 and the function part of 16."""
import re
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import forecast as F  # noqa: E402
from data_prep import clean_sales, load_sales  # noqa: E402

CSV = ROOT / "forecast_2026.csv"
CALENDAR = ROOT / "data" / "gull_grind_calendar_2026.csv"
COLUMNS = ["date", "store_id", "forecast_total_sales"]


# ---------------------------------------------------------------- shared fixtures

@pytest.fixture(scope="module")
def history():
    return clean_sales(load_sales())


@pytest.fixture(scope="module")
def models(history):
    """Fit the 2026 models once and reuse them in every test."""
    return F.fit_store_models(history, last_year=2025)


@pytest.fixture(scope="module")
def default_fc(models, history):
    return F.forecast_2026(models=models, history=history)


@pytest.fixture(scope="module")
def committed():
    return pd.read_csv(CSV, dtype={"forecast_total_sales": str})


@pytest.fixture(scope="module")
def calendar():
    return pd.read_csv(CALENDAR)


def july_total(fc, store):
    rows = fc[(fc["store_id"] == store) & (fc["date"].dt.month == 7)]
    return rows["forecast_total_sales"].sum()


# ---------------------------------------------------------------- C14: the CSV

def test_csv_shape_and_columns(committed):
    assert len(committed) == 1825
    assert list(committed.columns) == COLUMNS
    assert committed.isna().sum().sum() == 0


def test_csv_keys_match_calendar(committed, calendar):
    # same rows in the same order as the 2026 calendar
    assert committed["date"].tolist() == calendar["date"].tolist()
    assert committed["store_id"].tolist() == calendar["store_id"].tolist()
    dates = pd.to_datetime(committed["date"])
    assert dates.min() == pd.Timestamp("2026-01-01")
    assert dates.max() == pd.Timestamp("2026-12-31")
    assert committed.groupby("store_id").size().to_dict() == {s: 365 for s in ["S01", "S02", "S03", "S04", "S05"]}


def test_csv_two_decimals(committed):
    pattern = re.compile(r"^\d+\.\d{2}$")
    bad = [v for v in committed["forecast_total_sales"] if not pattern.match(v)]
    assert bad == []


def test_csv_closed_zero_open_positive(committed, calendar):
    values = committed["forecast_total_sales"].astype(float)
    is_open = calendar["open"] == 1
    assert (values[~is_open] == 0.0).all()
    assert (committed.loc[~is_open, "forecast_total_sales"] == "0.00").all()
    assert (values[is_open] > 0).all()


def test_csv_equals_fresh_forecast(committed, default_fc):
    """The committed file is exactly what forecast_2026() produces today (reproducible)."""
    fresh = default_fc.copy()
    fresh["date"] = fresh["date"].dt.strftime("%Y-%m-%d")
    fresh["forecast_total_sales"] = fresh["forecast_total_sales"].map("{:.2f}".format)
    assert list(default_fc.columns) == COLUMNS
    pd.testing.assert_frame_equal(committed.reset_index(drop=True), fresh.reset_index(drop=True),
                                  check_dtype=False)


# ---------------------------------------------------------------- C15: +3% applied once

def test_price_step_applied_once(models, history, default_fc, calendar):
    no_step = F.forecast_2026(price_step=False, models=models, history=history)
    open_mask = (calendar["open"] == 1).values
    for store in F.STORE_CHOICES:
        mask = (default_fc["store_id"] == store).values & open_mask
        after = mask & (default_fc["date"].between("2026-04-01", "2026-04-14")).values
        before = mask & (default_fc["date"] < "2026-04-01").values
        assert after.any(), store
        ratio_after = (default_fc.loc[after, "forecast_total_sales"].mean()
                       / no_step.loc[after, "forecast_total_sales"].mean())
        assert abs(ratio_after - 1.03) <= 0.001, (store, ratio_after)
        if before.any():
            ratio_before = (default_fc.loc[before, "forecast_total_sales"].mean()
                            / no_step.loc[before, "forecast_total_sales"].mean())
            assert abs(ratio_before - 1.000) <= 0.0005, (store, ratio_before)
        # every day before the step date is identical with or without the step
        early = (default_fc["store_id"] == store).values & (default_fc["date"] < "2026-04-01").values
        assert (default_fc.loc[early, "forecast_total_sales"].values
                == no_step.loc[early, "forecast_total_sales"].values).all(), store


# ---------------------------------------------------------------- C16: weather what-if

def test_warmer_july_raises_s02(models, history, default_fc):
    warm = F.forecast_2026(temp_shift=3, models=models, history=history)
    change = july_total(warm, "S02") / july_total(default_fc, "S02") - 1
    print(f"S02 July +3C change: {100 * change:+.1f}%")
    assert change >= 0.02


def test_rain_lowers_chain_total(models, history):
    wet = F.forecast_2026(rain=1.0, models=models, history=history)
    dry = F.forecast_2026(rain=0.0, models=models, history=history)
    change = wet["forecast_total_sales"].sum() / dry["forecast_total_sales"].sum() - 1
    print(f"chain total rain=1 vs rain=0: {100 * change:+.1f}%")
    assert change <= -0.01


def test_rain_pct_is_monotonic_and_returns_to_default(models, history, default_fc):
    totals = [F.forecast_2026(rain_pct=p, months=F.SUMMER_MONTHS, models=models, history=history)
              ["forecast_total_sales"].sum() for p in range(-50, 51, 10)]
    assert all(a > b for a, b in zip(totals, totals[1:])), totals     # more rain, less sales
    again = F.forecast_2026(rain_pct=0, months=F.SUMMER_MONTHS, models=models, history=history)
    assert (again["forecast_total_sales"].values == default_fc["forecast_total_sales"].values).all()


def test_summer_what_if_leaves_other_months_alone(models, history, default_fc):
    hot_wet = F.forecast_2026(temp_shift=3, rain_pct=50, months=F.SUMMER_MONTHS, models=models, history=history)
    summer = default_fc["date"].dt.month.isin(F.SUMMER_MONTHS).values
    same = hot_wet["forecast_total_sales"].values == default_fc["forecast_total_sales"].values
    assert same[~summer].all()
    assert not same[summer & (default_fc["forecast_total_sales"] > 0).values].all()
    whole = F.forecast_2026(temp_shift=3, models=models, history=history)
    assert (whole["forecast_total_sales"].values != default_fc["forecast_total_sales"].values)[~summer].any()


def test_typical_rainy_pct(history):
    years = [2022, 2023, 2024, 2025]
    summer, year = F.typical_rainy_pct(history, years, F.SUMMER_MONTHS), F.typical_rainy_pct(history, years)
    assert 0 < summer < 100 and 0 < year < 100


# ---------------------------------------------------------------- C13: backtest

def test_backtest_has_no_price_lookahead(monkeypatch, history):
    """The backtest finds price steps from the fit years only, so no 2025 step is used."""
    seen = []
    real = F.price_index

    def spy(df):
        seen.append(int(df["year"].max()))
        return real(df)

    monkeypatch.setattr(F, "price_index", spy)
    F.backtest(2025)
    assert seen == [2024]
    index = real(history[history["year"] <= 2024]).set_index("date")["price_index"]
    assert (index["2025-01-01":"2025-12-31"] == 1.0).all()
    assert len(index["2024-01-01":"2024-12-31"].unique()) <= 2



def test_backtest_weekly_mape():
    result = F.backtest_2025()
    print(f"backtest 2025 weekly MAPE overall={result['overall']:.2f} (goal <= 8, floor <= 10)")
    for store, mape in result["by_store"].items():
        print(f"  {store} mape={mape:.2f}")
    assert set(result["by_store"]) == set(F.STORE_CHOICES)
    assert result["overall"] <= 10.0


def test_weekly_mape_matches_grader_formula():
    """weekly_mape sums Monday-Sunday weeks per store, then averages |a-f|/a over store-weeks."""
    dates = pd.to_datetime(["2025-06-02", "2025-06-03", "2025-06-09", "2025-06-10"])  # two Mon-start weeks
    actual = pd.DataFrame({"date": dates, "store_id": "S01", "total_sales": [100.0, 100.0, 50.0, 50.0]})
    fc = pd.DataFrame({"date": dates, "store_id": "S01", "forecast_total_sales": [110.0, 110.0, 50.0, 40.0]})
    # week 1: |200-220|/200 = 10%, week 2: |100-90|/100 = 10%
    assert F.weekly_mape(actual, fc) == pytest.approx(10.0)
