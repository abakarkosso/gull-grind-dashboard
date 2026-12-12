"""Data layer tests: cleaning (C9), open-days rule (C10), data quality report (C11),
price steps (C12) and code-quality greps (C20)."""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import data_prep

ROOT = Path(__file__).resolve().parent.parent
PROJECT_PY = [p for p in ROOT.glob("*.py")] + list((ROOT / "views").glob("*.py"))


@pytest.fixture(scope="module")
def raw():
    return data_prep.load_sales()


@pytest.fixture(scope="module")
def clean(raw):
    return data_prep.clean_sales(raw)


# ---------------------------------------------------------------- C9 cleaning

def test_clean_keeps_all_rows(clean):
    assert len(clean) == 6438


def test_missing_sales_stay_nan(raw, clean):
    missing = clean[(clean["open"] == 1) & clean["total_sales"].isna()]
    assert len(missing) == 8
    assert int(clean["sales_missing"].sum()) == 8
    # Same rows as in the raw file, never filled.
    raw_missing = raw[(raw["open"] == 1) & raw["total_sales"].isna()]
    assert set(zip(missing.date, missing.store_id)) == set(zip(raw_missing.date, raw_missing.store_id))


def test_closed_rows_stay_zero(clean):
    closed = clean[clean["open"] == 0]
    assert len(closed) == 1111
    for col in ["total_sales", "customers", "coffee_sales", "ice_cream_sales", "food_sales"]:
        assert (closed[col] == 0).all(), col


def test_temperature_filled(raw, clean):
    assert clean["temp_high_c"].isna().sum() == 0
    assert int(clean["temp_filled"].sum()) == int(raw["temp_high_c"].isna().sum()) == 30


def test_temperature_fill_is_interpolation(raw, clean):
    # A filled day lies between (or on) the neighbouring days' highs.
    daily = clean.groupby("date")["temp_high_c"].first().sort_index()
    filled_dates = sorted(clean.loc[clean["temp_filled"], "date"].unique())
    for d in filled_dates:
        i = daily.index.get_loc(d)
        lo, hi = sorted([daily.iloc[i - 1], daily.iloc[i + 1]])
        assert lo - 1e-9 <= daily.iloc[i] <= hi + 1e-9


def test_ratios_nan_on_closed_days(clean):
    closed = clean[clean["open"] == 0]
    assert closed["sales_per_customer"].isna().all()
    assert closed["customers_per_staff_hour"].isna().all()


# ---------------------------------------------------------------- C10 open-days rule

def test_avg_by_ignores_closed_days():
    days = pd.date_range("2025-01-01", periods=10)
    df = pd.DataFrame({
        "date": days,
        "store_id": "SX",
        "open": [1, 1, 1, 0, 0, 1, 0, 1, 1, 0],
        "total_sales": [100.0, 100, 100, 0, 0, 100, 0, 100, 100, 0],
    })
    out = data_prep.avg_by(df, ["store_id"], "total_sales")
    assert out.loc[out.store_id == "SX", "total_sales"].iloc[0] == pytest.approx(100.0)


def test_avg_by_ignores_missing_sales():
    df = pd.DataFrame({
        "store_id": ["SX"] * 4,
        "open": [1, 1, 1, 0],
        "total_sales": [100.0, np.nan, 100.0, 0.0],
    })
    out = data_prep.avg_by(df, ["store_id"], "total_sales")
    assert out["total_sales"].iloc[0] == pytest.approx(100.0)


def test_avg_by_matches_open_mean(clean):
    out = data_prep.avg_by(clean, ["store_id"], "total_sales").set_index("store_id")["total_sales"]
    expected = clean[clean["open"] == 1].groupby("store_id")["total_sales"].mean()
    pd.testing.assert_series_equal(out.sort_index(), expected.sort_index(), check_names=False)


def test_avg_by_with_inserted_store(clean):
    # A fake store whose open days are all 100 and closed days 0 must average 100.
    fake = clean[clean["store_id"] == "S02"].copy()
    fake["store_id"] = "SFAKE"
    fake.loc[fake["open"] == 1, "total_sales"] = 100.0
    both = pd.concat([clean, fake], ignore_index=True)
    out = data_prep.avg_by(both, ["store_id"], "total_sales").set_index("store_id")["total_sales"]
    assert out["SFAKE"] == pytest.approx(100.0)


def test_ratio_by_uses_sums():
    df = pd.DataFrame({
        "store_id": ["SX"] * 3,
        "open": [1, 1, 0],
        "total_sales": [100.0, 300.0, 0.0],
        "customers": [10.0, 10.0, 0.0],
    })
    out = data_prep.ratio_by(df, ["store_id"], "total_sales", "customers")
    assert out["ratio"].iloc[0] == pytest.approx(20.0)


def test_views_have_no_mean_calls():
    offenders = []
    for path in (ROOT / "views").glob("*.py"):
        for n, line in enumerate(path.read_text().splitlines(), 1):
            if ".mean(" in line:
                offenders.append(f"{path.name}:{n}")
    assert offenders == []


# ---------------------------------------------------------------- C11 data quality report

def test_data_quality_report(raw):
    r = data_prep.data_quality_report(raw)
    assert r["n_rows"] == 6438
    assert r["n_closed_days"] == 1111
    assert r["closed_by_store"] == {"S01": 22, "S02": 605, "S03": 4, "S04": 478, "S05": 2}
    assert r["n_missing_sales"] == 8
    assert len(r["missing_sales_rows"]) == 8
    assert r["n_missing_temp"] == 30
    assert r["n_missing_temp_dates"] == 7
    assert r["fixes"]["sales"] and r["fixes"]["temp"]


def test_missing_sales_rows_match_spec(raw):
    r = data_prep.data_quality_report(raw)
    got = {pd.Timestamp(row["date"]).strftime("%Y-%m-%d") for row in r["missing_sales_rows"]}
    assert got == {"2022-05-14", "2023-03-26", "2023-10-23", "2024-01-08",
                   "2024-11-28", "2025-02-03", "2025-08-19", "2025-11-30"}


# ---------------------------------------------------------------- C12 price steps

def test_price_shifts(clean):
    shifts = data_prep.detect_price_shifts(clean)
    assert 2 <= len(shifts) <= 4
    for s in shifts:
        assert 0.02 <= s["pct"] <= 0.08, s
    dates = [pd.Timestamp(s["date"]) for s in shifts]
    for target in ["2022-06-01", "2023-03-01", "2024-04-01"]:
        t = pd.Timestamp(target)
        assert any(abs((d - t).days) <= 45 for d in dates), target


def test_price_index(clean):
    p = data_prep.price_index(clean)
    assert p["price_index"].isna().sum() == 0
    assert p.loc[p["date"] == pd.Timestamp("2025-12-31"), "price_index"].iloc[0] == pytest.approx(1.0)
    assert p["date"].min() == pd.Timestamp("2022-01-01")
    assert p["date"].max() == pd.Timestamp("2025-12-31")
    # Piecewise constant and rising over time (older prices were lower).
    assert p.sort_values("date")["price_index"].is_monotonic_increasing
    assert p["price_index"].nunique() == len(data_prep.detect_price_shifts(clean)) + 1


# ---------------------------------------------------------------- C20 code-quality greps

def test_no_classes_in_project_code():
    offenders = [f"{p.name}:{n}" for p in PROJECT_PY
                 for n, line in enumerate(p.read_text().splitlines(), 1)
                 if re.match(r"\s*class\s+\w+", line)]
    assert offenders == []


def test_nothing_reads_generator_script():
    offenders = [p.name for p in PROJECT_PY if "generate_gull_grind" in p.read_text()]
    assert offenders == []


def test_data_paths_built_from_file():
    # Every module that reads or writes data files anchors paths on Path(__file__).parent.
    for p in PROJECT_PY:
        text = p.read_text()
        if re.search(r"read_csv|to_csv", text):
            assert "Path(__file__).parent" in text, p.name
            # No read_csv/to_csv with a bare string path.
            assert not re.search(r"(read_csv|to_csv)\(\s*[\"']", text), p.name
