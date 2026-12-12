# Gull & Grind Sales Dashboard

**How to run:** `pip install -r requirements.txt`, then `streamlit run app.py`.

## What the app does

The dashboard shows daily sales for 2022 to 2025 for the five Gull & Grind stores and a forecast for every store and day of 2026. No code needed.

The sidebar is shared by every page:

- **Stores**: one or more stores (all five by default).
- **Dates**: the history to look at (2025 by default).
- **Measure**: customers, total, coffee, ice-cream or food sales (total sales by default).

If nothing can be shown, the page says so.

## How to use each page

- **Overview**: total sales, customers, sales per customer and customers per staff hour against a year earlier, a store map and a table.
- **Trends**: the measure over time, one line per store, daily, weekly or monthly.
- **Patterns**: the average open day by weekday, month, holiday, festival and part of the Brock year.
- **Weather**: sales against the daily high (°C), rainy against dry days, products by temperature band.
- **Efficiency**: sales per customer, customers per staff hour, and promotion days against ordinary days.
- **Forecast**: 2025 actual and 2026 forecast sales, chart and table (ignores Dates). For "what if we get a hot or rainy summer?", pick **Summer (Jun–Aug)** or **Whole year**, then move "Temperature vs a typical year" (-5 to +5 °C) or "Rainy days vs typical" (-50% to +50%); the total shows the change. It also shows how far to trust each store's forecast.
- **About**: closed days, missing values and what was done about them, and the estimated past price increases.

## Forecast method and model fit

**Method.** Each store has its own formula that predicts a day's sales from the weekday, month, holidays, festivals, promotions, the Brock calendar, the daily high and rain.

- **Downtown St. Catharines** dipped in late 2024, so it continues its latest level with no growth.
- **Port Dalhousie** (open April-October) is fitted on those months; it, **Niagara-on-the-Lake** and **Brock University Campus** keep their steady growth.
- **Niagara Falls** (opened 2024-05-17) uses its own history minus its slow first three months. In the 2025 test it borrowed month, holiday and Brock patterns from Niagara-on-the-Lake.

Each 2026 day gets the usual high and rain share for its date (2022-2025). Days closed in the 2026 calendar are forecast at $0.

**Price increase.** With no price list, past price steps are estimated from jumps in sales per customer (see About). History is converted to late-2025 prices. The planned +3% is then applied once, only from 2026-04-01, so no increase is counted twice.

**Model fit.** R² shows how well the model explains the day-to-day percentage ups and downs in a store's sales: 0.90 means 90% of them. To test accuracy, the model was built from 2022-2024 only and forecast 2025 with typical weather. It did not know about the price rise estimated for May 2025, which counts as error. Weekly error = average % gap between forecast and actual weekly sales.

| Store | R² | 2025 test weekly error |
|---|---|---|
| Downtown St. Catharines (S01) | 0.79 | 6.2% |
| Port Dalhousie Waterfront (S02) | 0.93 | 10.4% |
| Niagara-on-the-Lake (S03) | 0.94 | 6.2% |
| Brock University Campus (S04) | 0.96 | 5.8% |
| Niagara Falls Clifton Hill (S05) | 0.95 | 10.2% |

Across all stores the 2025 test was off by **7.5%** per week on average, against about 11% for copying each store's same weekday a year earlier (weeks where last year had sales). Port Dalhousie (weather) and Niagara Falls (short history) are hardest.

## Closed days and missing values

- **Closed days**: 1,111 store-days were closed: Downtown St. Catharines 22, Port Dalhousie 605 (open April to October only), Niagara-on-the-Lake 4, Brock University Campus 478, Niagara Falls 2. A closed day is not a slow day, so these are left out of averages and the model.
- **Missing sales**: 8 open days have no sales or customer numbers. They stay missing (never zero) and are left out.
- **Missing temperatures**: 30 rows on 7 dates have no daily high. Gaps are filled by straight lines between neighbouring days.
