"""README checks (SPEC C19): headings, no AI mention in the four sections, length, pages, and fit
numbers that match the code. One extra final section `## AI-use statement` (the student's own
addition) is allowed but not required; it is left out of the other checks."""
import re
import subprocess
import sys
from pathlib import Path

import pytest

import data_prep

ROOT = Path(__file__).parent.parent
FULL = (ROOT / "README.md").read_text(encoding="utf-8")
AI_SECTION = "## AI-use statement"
# everything before the optional AI-use statement: title, run line and the four sections
README = FULL.split("\n" + AI_SECTION)[0]

HEADINGS = [
    "## What the app does",
    "## How to use each page",
    "## Forecast method and model fit",
    "## Closed days and missing values",
]
PAGES = ["Overview", "Trends", "Patterns", "Weather", "Efficiency", "Forecast", "About"]


@pytest.fixture(scope="module")
def backtest_output():
    """Live output of `python forecast.py --backtest`, parsed into {"overall": x, "S01": (r2, mape), ...}."""
    out = subprocess.run([sys.executable, "forecast.py", "--backtest"], cwd=ROOT,
                         capture_output=True, text=True, check=True).stdout
    result = {"overall": float(re.search(r"overall mape=([\d.]+)", out).group(1))}
    for store, r2, mape in re.findall(r"(S0\d) r2=([\d.]+) mape=([\d.]+)", out):
        result[store] = (float(r2), float(mape))
    return result


def test_title_and_run_line_at_top():
    lines = README.splitlines()
    assert lines[0] == "# Gull & Grind Sales Dashboard"
    top = README.split("\n## ")[0]
    assert "pip install -r requirements.txt" in top
    assert "streamlit run app.py" in top


def test_four_sections_in_spec_order_plus_optional_ai_statement():
    found = [line.strip() for line in FULL.splitlines() if line.startswith("## ")]
    assert found in (HEADINGS, HEADINGS + [AI_SECTION])


def test_no_ai_mention_in_the_four_sections():
    assert not re.search(r"^#+ .*\bAI\b", README, flags=re.M)
    for word in ["AI-use", "Claude", "ChatGPT", "Copilot", "artificial intelligence"]:
        assert word.lower() not in README.lower()


def test_at_most_700_words():
    assert len(README.split()) <= 700


def test_every_page_described():
    section = README.split("## How to use each page")[1].split("\n## ")[0]
    for page in PAGES:
        assert f"**{page}**" in section, page


def test_fit_numbers_match_backtest(backtest_output):
    rows = re.findall(r"\|[^|\n]*\((S0\d)\)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)%\s*\|", README)
    assert sorted(s for s, _, _ in rows) == data_prep.STORE_IDS
    for store, r2, mape in rows:
        assert (float(r2), float(mape)) == backtest_output[store], store
    overall = re.search(r"off by \*\*([\d.]+)%\*\* per week", README)
    assert overall and float(overall.group(1)) == backtest_output["overall"]


def test_price_increase_explained_once():
    assert "+3%" in README and "2026-04-01" in README and "once" in README
    assert "late-2025" in README


def test_closed_and_missing_numbers_match_data():
    report = data_prep.data_quality_report(data_prep.load_sales())
    section = README.split("## Closed days and missing values")[1]
    assert f"{report['n_closed_days']:,} store-days" in section
    for count in report["closed_by_store"].values():
        assert re.search(rf"\b{count}\b", section)
    assert f"{report['n_missing_sales']} open days" in section
    assert f"{report['n_missing_temp']} rows on {report['n_missing_temp_dates']} dates" in section
