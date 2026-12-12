"""App and view tests with Streamlit AppTest (SPEC C3-C8, C11 About numbers, C16 slider, C17, C18).

Views are drawn through tests/harness.py, which reads st.session_state["view"] and
["controls"] and calls that view's render(df, controls).
"""
import json
import re
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import charts

ROOT = Path(__file__).resolve().parent.parent
HARNESS = str(ROOT / "tests" / "harness.py")
APP = str(ROOT / "app.py")
TIMEOUT = 180

ALL_STORES = ["S01", "S02", "S03", "S04", "S05"]
VIEWS = ["overview", "trends", "patterns", "weather", "efficiency", "forecast_view", "about"]
HISTORY_VIEWS = ["overview", "trends", "patterns", "weather", "efficiency"]
HAS_FORECAST_VIEW = (ROOT / "views" / "forecast_view.py").exists()
needs_forecast_view = pytest.mark.skipif(not HAS_FORECAST_VIEW, reason="views/forecast_view.py not built yet")

RAW_COLUMNS = ["total_sales", "coffee_sales", "ice_cream_sales", "food_sales", "staff_hours",
               "temp_high_c", "store_id", "brock_session", "precip_mm", "sales_per_customer",
               "customers_per_staff_hour"]
RAW_RE = re.compile(r"\b(" + "|".join(RAW_COLUMNS) + r")\b")
MONEY_FIELDS = {"total_sales", "coffee_sales", "ice_cream_sales", "food_sales",
                "sales_per_customer", "forecast_total_sales"}


def controls(stores=None, start="2025-01-01", end="2025-12-31", measure="total_sales"):
    info = charts.MEASURES[measure]
    return {"stores": list(ALL_STORES if stores is None else stores),
            "start": pd.Timestamp(start), "end": pd.Timestamp(end),
            "measure": measure, "measure_label": info["label"], "unit": info["unit"]}


# The four control sets of C4.
CASES = {
    "defaults": controls(),
    "one_store_two_weeks": controls(["S03"], "2025-07-01", "2025-07-14"),
    "falls_before_opening": controls(["S05"], "2023-01-01", "2023-03-31"),
    "no_stores": controls([]),
}


def view_params(views):
    return [pytest.param(v, marks=needs_forecast_view) if v == "forecast_view" else v for v in views]


def run_view(view, ctrl, widgets=None):
    """Run one view in the harness. `widgets` = {key: value} set before a second run."""
    at = AppTest.from_file(HARNESS, default_timeout=TIMEOUT)
    at.session_state["view"] = view
    at.session_state["controls"] = ctrl
    at.run()
    if widgets:
        for key, value in widgets.items():
            set_widget(at, key, value)
        at.run()
    return at


def set_widget(at, key, value):
    for kind in ["radio", "slider", "selectbox", "segmented_control", "select_slider", "toggle"]:
        for w in getattr(at, kind, []):
            if w.key == key:
                w.set_value(value)
                return
    raise AssertionError(f"no widget with key {key}")


def charts_of(at):
    return list(at.get("vega_lite_chart")) + list(at.get("deck_gl_json_chart"))


def vega_specs(at):
    return [json.loads(el.proto.spec) for el in at.get("vega_lite_chart")]


def chart_data(el):
    """A fingerprint of a chart's data (dataset names are content hashes)."""
    p = el.proto
    if el.type == "deck_gl_json_chart" or hasattr(p, "json") and not hasattr(p, "spec"):
        layers = json.loads(p.json).get("layers", [])
        return json.dumps([layer.get("data") for layer in layers], sort_keys=True, default=str)
    if len(p.datasets):
        return tuple(sorted((d.name, d.data.data) for d in p.datasets))
    return p.data.data


def encodings(spec):
    """Top-level encoding, or the first layer's for layered charts."""
    if "encoding" in spec:
        return spec["encoding"]
    for layer in spec.get("layer", []):
        if "encoding" in layer:
            return layer["encoding"]
    return {}


def chart_title(spec):
    t = spec.get("title")
    return t.get("text") if isinstance(t, dict) else t


def all_titles(obj):
    """Every 'title' string anywhere in a chart spec (chart, axes, legends, tooltips)."""
    out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "title" and isinstance(v, str):
                out.append(v)
            elif k == "title" and isinstance(v, dict) and isinstance(v.get("text"), str):
                out.append(v["text"])
            else:
                out += all_titles(v)
    elif isinstance(obj, list):
        for v in obj:
            out += all_titles(v)
    return out


def visible_text(at):
    """Titles, headers, text, captions, info, metric labels and table headers."""
    texts = []
    for kind in ["title", "header", "subheader", "markdown", "caption", "info", "warning",
                 "success", "error", "text"]:
        texts += [str(el.value) for el in getattr(at, kind)]
    for m in at.metric:
        texts += [str(m.label), str(m.value), str(m.delta or "")]
    for d in at.dataframe:
        texts += [str(c) for c in d.value.columns]
    for t in at.table:
        texts += [str(c) for c in t.value.columns]
    for kind in ["radio", "slider", "selectbox", "multiselect", "toggle", "checkbox"]:
        texts += [str(w.label) for w in getattr(at, kind, [])]
    return texts


def text_blob(at):
    return "\n".join(visible_text(at))


# ---------------------------------------------------------------- C3 app shell

@pytest.fixture(scope="module")
def app_run():
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run()
    return at


def test_app_runs_with_defaults(app_run):
    assert not app_run.exception, [e.value for e in app_run.exception]


def test_sidebar_widgets_and_defaults(app_run):
    sb = app_run.sidebar
    stores = [w for w in sb.multiselect if w.key == "stores"]
    dates = [w for w in sb.date_input if w.key == "date_range"]
    measure = [w for w in sb.radio if w.key == "measure"]
    assert stores and dates and measure
    assert list(stores[0].value) == ALL_STORES
    start, end = dates[0].value
    assert (str(start), str(end)) == ("2025-01-01", "2025-12-31")
    assert measure[0].value == "Total sales"
    assert set(measure[0].options) == {m["label"] for m in charts.MEASURES.values()}


def test_app_page_list():
    text = (ROOT / "app.py").read_text()
    titles = re.findall(r'\("(\w+)", "([^"]+)", "[^"]+"\)', text)
    assert [t for _, t in titles] == ["Overview", "Trends", "Patterns", "Weather",
                                      "Efficiency", "Forecast", "About"]


def test_streamlit_config_hides_errors():
    cfg = (ROOT / ".streamlit" / "config.toml").read_text()
    assert re.search(r"^\s*showErrorDetails\s*=\s*false", cfg, re.M)


# ---------------------------------------------------------------- C4, C6, C7, C8 per view and case

@pytest.fixture(scope="module")
def runs():
    """Cache: (view, case) -> AppTest after run."""
    return {}


def get_run(runs, view, case):
    if (view, case) not in runs:
        runs[(view, case)] = run_view(view, CASES[case])
    return runs[(view, case)]


@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("view", view_params(VIEWS))
def test_view_renders(runs, view, case):
    at = get_run(runs, view, case)
    assert not at.exception, [e.value for e in at.exception]


@pytest.mark.parametrize("case", ["falls_before_opening", "no_stores"])
@pytest.mark.parametrize("view", view_params(HISTORY_VIEWS))
def test_empty_selection_shows_info_and_no_chart(runs, view, case):
    at = get_run(runs, view, case)
    assert len(at.info) >= 1
    assert charts_of(at) == []
    if case == "falls_before_opening":
        assert "Niagara Falls had not opened yet" in text_blob(at)


@needs_forecast_view
def test_forecast_no_stores_shows_info(runs):
    at = get_run(runs, "forecast_view", "no_stores")
    assert len(at.info) >= 1
    assert charts_of(at) == []


@pytest.mark.parametrize("case", ["defaults", "one_store_two_weeks"])
@pytest.mark.parametrize("view", view_params(VIEWS))
def test_captions_after_charts(runs, view, case):
    at = get_run(runs, view, case)
    assert len(at.caption) >= len(charts_of(at))


@pytest.mark.parametrize("case", ["defaults", "one_store_two_weeks"])
@pytest.mark.parametrize("view", view_params(VIEWS))
def test_chart_titles_and_units(runs, view, case):
    at = get_run(runs, view, case)
    for spec in vega_specs(at):
        title = chart_title(spec)
        assert title and title.strip(), spec.get("title")
        enc = encodings(spec)
        for axis in ["x", "y"]:
            assert axis in enc, f"{title}: no {axis} encoding"
            check_axis(enc[axis], title, axis)


def check_axis(enc, chart, axis="y"):
    t = enc.get("title")
    assert isinstance(t, str) and t.strip(), f"{chart}: axis {enc.get('field')} has no title"
    field = enc.get("field")
    if field in MONEY_FIELDS:
        assert "$" in t, f"{chart}: money axis '{t}' lacks $"
    if field == "customers":
        assert "customers" in t.lower(), f"{chart}: count axis '{t}'"
    if field == "customers_per_staff_hour":
        assert "per staff hour" in t.lower(), f"{chart}: axis '{t}'"
    if field == "temp_high_c":
        assert "°C" in t, f"{chart}: temperature axis '{t}' lacks °C"
    if axis == "y" and enc.get("type") == "quantitative" and field != "temp_high_c":
        low = t.lower()
        assert ("$" in t or "customers" in low or "per staff hour" in low or "%" in t
                or "°c" in low), f"{chart}: axis '{t}' has no unit"


@pytest.mark.parametrize("case", ["defaults", "one_store_two_weeks"])
@pytest.mark.parametrize("view", view_params(VIEWS))
def test_no_raw_column_names(runs, view, case):
    at = get_run(runs, view, case)
    hits = [t for t in visible_text(at) if RAW_RE.search(t)]
    for spec in vega_specs(at):
        hits += [t for t in all_titles(spec) if RAW_RE.search(t)]
    assert hits == []


@pytest.mark.parametrize("view", view_params(HISTORY_VIEWS))
def test_no_raw_column_names_customers_measure(view):
    at = run_view(view, controls(measure="customers"))
    assert not at.exception
    hits = [t for t in visible_text(at) if RAW_RE.search(t)]
    for spec in vega_specs(at):
        hits += [t for t in all_titles(spec) if RAW_RE.search(t)]
        enc = encodings(spec)
        for axis in ["x", "y"]:
            if axis in enc:
                check_axis(enc[axis], chart_title(spec), axis)
    assert hits == []


# ---------------------------------------------------------------- C5 charts react to the sidebar

def fingerprints(at):
    return [(el.type, chart_data(el)) for el in charts_of(at)]


@pytest.mark.parametrize("view", HISTORY_VIEWS)
def test_charts_react_to_stores(runs, view):
    base = fingerprints(get_run(runs, view, "defaults"))
    other = fingerprints(run_view(view, controls(["S01", "S03"])))
    assert base and len(base) == len(other)
    same = [i for i, (a, b) in enumerate(zip(base, other)) if a == b]
    assert same == [], f"charts {same} did not change with stores"


@pytest.mark.parametrize("view", HISTORY_VIEWS)
def test_charts_react_to_dates(runs, view):
    base = fingerprints(get_run(runs, view, "defaults"))
    other = fingerprints(run_view(view, controls(start="2024-01-01", end="2024-12-31")))
    assert base and len(base) == len(other)
    # The store map only depends on which stores are chosen.
    same = [i for i, (a, b) in enumerate(zip(base, other)) if a == b and a[0] != "deck_gl_json_chart"]
    assert same == [], f"charts {same} did not change with dates"


# Charts that by design do not depend on the measure: the store map, customers per staff
# hour (Efficiency) and the coffee / ice-cream / food split (Weather).
MEASURE_FREE = {"overview": {"deck_gl_json_chart"}}


@pytest.mark.parametrize("view", HISTORY_VIEWS)
def test_charts_react_to_measure(runs, view):
    at_base = get_run(runs, view, "defaults")
    at_other = run_view(view, controls(measure="coffee_sales"))
    base, other = fingerprints(at_base), fingerprints(at_other)
    assert base and len(base) == len(other)
    titles = [chart_title(s) for s in vega_specs(at_base)]
    unchanged = []
    for i, (a, b) in enumerate(zip(base, other)):
        if a != b or a[0] == "deck_gl_json_chart":
            continue
        title = titles[i] if i < len(titles) else ""
        if "staff hour" in title.lower() or "coffee, ice-cream and food" in title.lower():
            continue
        unchanged.append(title)
    assert unchanged == [], f"charts did not change with measure: {unchanged}"


def test_trends_period_toggle_changes_chart(runs):
    weekly = fingerprints(get_run(runs, "trends", "defaults"))
    daily = fingerprints(run_view("trends", CASES["defaults"], {"trend_period": "Daily"}))
    monthly = fingerprints(run_view("trends", CASES["defaults"], {"trend_period": "Monthly"}))
    assert weekly != daily and weekly != monthly and daily != monthly


def test_trends_daily_leaves_out_closed_days():
    at = run_view("trends", controls(["S02"]), {"trend_period": "Daily"})
    assert not at.exception
    # Port Dalhousie is open Apr-Oct only. Every day of 2025 has a row, so the line can break:
    # closed days are empty (NaN), never zero, and open days carry the sales.
    import pyarrow as pa
    p = at.get("vega_lite_chart")[0].proto
    raw = p.datasets[0].data.data if len(p.datasets) else p.data.data
    table = pa.ipc.open_stream(raw).read_all().to_pandas()
    values = table["total_sales"]
    assert len(table) == 365
    assert 150 < values.notna().sum() < 300
    assert values.isna().sum() > 60
    assert (values.dropna() > 0).all()


def test_trends_weekly_breaks_over_closed_weeks():
    at = run_view("trends", controls(["S02"]))
    import pyarrow as pa
    p = at.get("vega_lite_chart")[0].proto
    raw = p.datasets[0].data.data if len(p.datasets) else p.data.data
    table = pa.ipc.open_stream(raw).read_all().to_pandas()
    # Winter weeks are empty rows, not zeros and not missing from the data.
    assert table["total_sales"].isna().sum() > 10
    assert (table["total_sales"].dropna() > 0).all()


# ---------------------------------------------------------------- unit test on charts.py (C6)

def sample():
    return pd.DataFrame({"date": pd.date_range("2025-01-06", periods=6),
                         "temp_high_c": [1.0, 5, 9, 12, 18, 24],
                         "total_sales": [100.0, 120, 130, 150, 170, 200],
                         "store_name": ["Downtown St. Catharines"] * 3 + ["Niagara-on-the-Lake"] * 3})


HELPERS = [
    ("line_chart", ("date", "total_sales", "store_name", "Sales by day", "Date", "Total sales ($)")),
    ("bar_chart", ("store_name", "total_sales", "store_name", "Sales by store", "Store", "Total sales ($)")),
    ("stacked_bar_chart", ("store_name", "total_sales", "store_name", "Sales by store", "Store",
                           "Total sales ($)")),
    ("scatter_chart", ("temp_high_c", "total_sales", "store_name", "Sales vs heat", "Daily high (°C)",
                       "Total sales ($)")),
]


@pytest.mark.parametrize("name,args", HELPERS)
def test_chart_helpers_have_titles(name, args):
    spec = getattr(charts, name)(sample(), *args).to_dict()
    assert chart_title(spec) == args[3]
    enc = encodings(spec)
    assert enc["x"]["title"] == args[4]
    assert enc["y"]["title"] == args[5]
    check_axis(enc["x"], args[3], "x")
    check_axis(enc["y"], args[3])


@pytest.mark.parametrize("name,args", HELPERS)
@pytest.mark.parametrize("blank", [3, 4, 5])
def test_chart_helpers_refuse_blank_text(name, args, blank):
    bad = list(args)
    bad[blank] = " "
    with pytest.raises(ValueError):
        getattr(charts, name)(sample(), *bad)


def test_axis_title():
    assert charts.axis_title("Total sales", "$") == "Total sales ($)"
    assert charts.axis_title("Customers", "customers") == "Customers"


def test_line_chart_breaks_on_missing_values():
    df = sample()
    df.loc[2, "total_sales"] = float("nan")
    spec = charts.line_chart(df, "date", "total_sales", "store_name", "T", "Date", "Total sales ($)").to_dict()
    assert spec["mark"].get("invalid") not in (None, "filter")


def test_labels_cover_raw_columns():
    for col in RAW_COLUMNS:
        assert col in charts.LABELS and not RAW_RE.search(charts.LABELS[col])


# ---------------------------------------------------------------- C11 About page numbers

def test_about_page_numbers(runs):
    import data_prep
    at = get_run(runs, "about", "defaults")
    blob = text_blob(at)
    r = data_prep.data_quality_report(data_prep.load_sales())
    assert "1,111" in blob
    assert re.search(r"\b8\b", blob) and re.search(r"\b30\b", blob)
    assert str(r["n_missing_temp_dates"]) in blob
    # Closed days by store and the 8 missing rows are shown in tables.
    tables = [d.value for d in at.dataframe]
    assert any(len(t) == 5 and sorted(t.iloc[:, -1].tolist()) == sorted(r["closed_by_store"].values())
               for t in tables)
    assert any(len(t) == 8 for t in tables)
    assert "open days" in blob.lower()


# ---------------------------------------------------------------- Forecast page (C5, C16, C17, C18)

def metric_value(at, word="2026"):
    tiles = [m for m in at.metric if word in str(m.label)] or list(at.metric)
    assert tiles, "no metric on the Forecast page"
    return str(tiles[0].value)


@needs_forecast_view
def test_forecast_has_sliders_and_caption(runs):
    at = get_run(runs, "forecast_view", "defaults")
    labels = [s.label for s in at.slider]
    temp = [s for s in at.slider if "Temperature vs a typical year" in s.label]
    rain = [s for s in at.slider if "Rainy days vs typical" in s.label]
    assert temp and rain, labels
    assert temp[0].value == 0 and temp[0].min == -5 and temp[0].max == 5
    assert rain[0].value == 0 and rain[0].min == -50 and rain[0].max == 50
    assert re.search(r"\d+% of days", rain[0].label), "rain slider label should show the typical share"
    scope = [r for r in at.radio if r.key == "fc_scope"]
    assert scope and scope[0].value.startswith("Summer"), [r.label for r in at.radio]
    assert scope[0].options == ["Summer (Jun–Aug)", "Whole year"]
    assert "date" in " ".join(c.value for c in at.caption).lower()


@needs_forecast_view
def test_forecast_temperature_slider_changes_total(runs):
    at = get_run(runs, "forecast_view", "defaults")
    before = metric_value(at)
    temp = [s for s in at.slider if "Temperature vs a typical year" in s.label][0]
    temp.set_value(3).run()
    assert not at.exception
    assert metric_value(at) != before
    runs.pop(("forecast_view", "defaults"))  # widget state changed; do not reuse


@needs_forecast_view
def test_forecast_rain_slider_and_scope_change_total():
    at = run_view("forecast_view", controls())
    base, base_color = metric_value(at), at.metric[0].proto.color   # no change: grey delta
    rain = at.slider(key="fc_rain")
    rain.set_value(50).run()
    assert not at.exception and metric_value(at) != base
    assert at.metric[0].proto.color != base_color                    # a real change is coloured
    rain.set_value(0).run()
    assert metric_value(at) == base and at.metric[0].proto.color == base_color
    at.slider(key="fc_temp").set_value(3).run()
    summer = metric_value(at)
    at.radio(key="fc_scope").set_value("Whole year").run()
    assert not at.exception and metric_value(at) != summer


@needs_forecast_view
def test_forecast_reacts_to_stores(runs):
    base = fingerprints(get_run(runs, "forecast_view", "defaults"))
    other = fingerprints(run_view("forecast_view", controls(["S02"])))
    assert base and len(base) == len(other)
    assert all(a != b for a, b in zip(base, other))
    tables_a = [d.value for d in get_run(runs, "forecast_view", "defaults").dataframe]
    tables_b = [d.value for d in run_view("forecast_view", controls(["S02"])).dataframe]
    assert tables_a and tables_b and not tables_a[0].equals(tables_b[0])


@needs_forecast_view
def test_forecast_ignores_history_dates(runs):
    base = fingerprints(get_run(runs, "forecast_view", "defaults"))
    other = fingerprints(run_view("forecast_view", controls(start="2023-01-01", end="2023-03-31")))
    assert base == other


@needs_forecast_view
def test_forecast_fit_sentences(runs):
    import forecast
    import data_prep
    at = get_run(runs, "forecast_view", "defaults")
    blob = text_blob(at)
    models = forecast.fit_store_models(data_prep.clean_sales(data_prep.load_sales()))
    back = forecast.backtest_2025()
    for store_id in ALL_STORES:
        name = charts.STORE_NAMES[store_id]
        r2 = models[store_id]["r2"]
        mape = back["by_store"][store_id]
        lines = [line for line in blob.splitlines() if name in line and "R²" in line]
        assert lines, f"no fit sentence for {name}"
        line = lines[0]
        assert f"{100 * r2:.0f}%" in line, (line, r2)
        assert f"{r2:.2f}" in line, (line, r2)
        assert f"{mape:.1f}%" in line, (line, mape)


@needs_forecast_view
def test_forecast_fit_sentence_only_for_chosen_stores():
    at = run_view("forecast_view", controls(["S03"]))
    blob = text_blob(at)
    assert charts.STORE_NAMES["S03"] in blob
    assert not [line for line in blob.splitlines() if charts.STORE_NAMES["S01"] in line and "R²" in line]


@needs_forecast_view
def test_forecast_price_paragraph(runs):
    blob = text_blob(get_run(runs, "forecast_view", "defaults"))
    paras = [p for p in blob.split("\n") if "+3%" in p]
    assert paras, "no price paragraph with +3%"
    assert any("2026-04-01" in p and "once" in p for p in paras)


# ---------------------------------------------------------------- round 3 wording

NO_STORE_TEXT = "Choose at least one store in the sidebar to see this page."


@pytest.mark.parametrize("view", view_params(HISTORY_VIEWS + ["forecast_view"]))
def test_same_no_store_message_everywhere(runs, view):
    at = get_run(runs, view, "no_stores")
    assert NO_STORE_TEXT in [i.value for i in at.info]


@needs_forecast_view
def test_forecast_method_block(runs):
    import data_prep
    blob = text_blob(get_run(runs, "forecast_view", "defaults"))
    assert "How the forecast is made" in blob
    last = data_prep.detect_price_shifts(data_prep.clean_sales(data_prep.load_sales()))[-1]
    assert f"{100 * last['pct']:+.1f}% from {last['date']:%B %Y}" in blob
    assert "borrowed month, holiday and Brock calendar patterns from Niagara-on-the-Lake" in blob
    # the block comes before the per-store fit sentences
    assert blob.index("How the forecast is made") < blob.index("R²")


def test_overview_tiles_tagged_part_year():
    at = run_view("overview", controls(["S05"], "2025-01-01", "2025-12-31"))
    deltas = [m.delta for m in at.metric]
    assert deltas and all(d.endswith("(part year)") for d in deltas), deltas
    at = run_view("overview", controls(["S03"], "2025-01-01", "2025-12-31"))
    assert not any("(part year)" in m.delta for m in at.metric)


def test_baseline_sentence_quieter_when_below_ordinary():
    from views.patterns import vs_baseline_sentence
    overall = pd.Series({"No holiday": 100.0, "Canada Day": 80.0, "Labour Day": 70.0})
    text = vs_baseline_sentence(overall, "No holiday", "$", "holiday", "At X")
    assert "busiest" not in text
    assert "holidays are quieter" in text and "Canada Day" in text and "20% below an ordinary day" in text
    overall = pd.Series({"No holiday": 100.0, "Canada Day": 130.0, "Labour Day": 70.0})
    text = vs_baseline_sentence(overall, "No holiday", "$", "holiday", "At X")
    assert "busiest" in text and "30% above an ordinary day" in text
