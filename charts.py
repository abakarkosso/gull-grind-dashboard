"""Altair chart helpers for the Gull & Grind dashboard.

Every chart in the app is built here so they all look the same:
same fonts, same colour for each store, tooltips with plain names.
Each helper needs a title and both axis labels (with units) or it refuses.
"""

import altair as alt
import pandas as pd

# Plain names for every column a user might see (titles, legends, tooltips, tables).
LABELS = {
    "date": "Date",
    "store_id": "Store ID",
    "store_name": "Store",
    "store": "Store",
    "open": "Open",
    "holiday": "Holiday",
    "holiday_name": "Holiday",
    "event": "Festival or event",
    "event_name": "Festival or event",
    "brock_session": "Brock session",
    "promo": "Promotion day",
    "temp_high_c": "Daily high",
    "precip_mm": "Rain and snow",
    "weather": "Weather",
    "is_rainy": "Rainy day",
    "customers": "Customers",
    "coffee_sales": "Coffee sales",
    "ice_cream_sales": "Ice-cream sales",
    "food_sales": "Food sales",
    "total_sales": "Total sales",
    "staff_hours": "Staff hours",
    "sales_per_customer": "Sales per customer",
    "customers_per_staff_hour": "Customers per staff hour",
    "year": "Year",
    "month": "Month",
    "month_name": "Month",
    "weekday": "Weekday",
    "weekday_name": "Weekday",
    "week_start": "Week starting",
    "week": "Week",
    "forecast_total_sales": "Forecast total sales",
    "product": "Product",
    "temp_band": "Temperature band",
    "day_type": "Type of day",
    "series": "Series",
    "ratio": "Ratio",
    "pct_diff": "Difference (%)",
    "promo_avg": "Average promotion day",
    "ordinary_avg": "Average ordinary day",
}

# The five measures the sidebar offers, with the unit shown on axes.
MEASURES = {
    "customers": {"label": "Customers", "unit": "customers"},
    "total_sales": {"label": "Total sales", "unit": "$"},
    "coffee_sales": {"label": "Coffee sales", "unit": "$"},
    "ice_cream_sales": {"label": "Ice-cream sales", "unit": "$"},
    "food_sales": {"label": "Food sales", "unit": "$"},
}

# One fixed colour per store, so a store looks the same on every page.
STORE_COLORS = {
    "S01": "#1f4e79",  # Downtown St. Catharines: navy
    "S02": "#2a9d8f",  # Port Dalhousie Waterfront: teal
    "S03": "#8e5ea2",  # Niagara-on-the-Lake: plum
    "S04": "#e76f51",  # Brock University Campus: coral
    "S05": "#e9a23b",  # Niagara Falls Clifton Hill: amber
}
STORE_NAMES = {
    "S01": "Downtown St. Catharines",
    "S02": "Port Dalhousie Waterfront",
    "S03": "Niagara-on-the-Lake",
    "S04": "Brock University Campus",
    "S05": "Niagara Falls Clifton Hill",
}

# Fixed colours for product splits and other common groupings.
OTHER_COLORS = {
    "Coffee sales": "#6f4e37",
    "Ice-cream sales": "#f28fad",
    "Food sales": "#7aa95c",
    "Coffee": "#6f4e37",
    "Ice cream": "#f28fad",
    "Ice-cream": "#f28fad",
    "Food": "#7aa95c",
    "Rainy": "#4a7fb5",
    "Dry": "#e9a23b",
    "2025 actual": "#5c6770",
    "2026 forecast": "#e76f51",
}

# Colours for anything else (a calm, colour-blind-friendly set).
FALLBACK_PALETTE = ["#1f4e79", "#e76f51", "#2a9d8f", "#e9a23b", "#8e5ea2",
                    "#5c6770", "#7aa95c", "#f28fad"]

FONT = "Helvetica Neue, Helvetica, Arial, sans-serif"
CHART_HEIGHT = 360


def axis_title(label, unit):
    """Build an axis title like "Total sales ($)". Skip the unit if it repeats the label."""
    if not unit or unit.lower() == label.lower():
        return label
    return f"{label} ({unit})"


def _check_text(title, x_label, y_label):
    """Refuse to build a chart without a title and both axis labels."""
    for name, value in [("title", title), ("x_label", x_label), ("y_label", y_label)]:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Chart {name} must be a non-empty string.")


def _field_type(series):
    """Pick the Altair data type: T for dates, Q for numbers, N for text."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return "T"
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        return "Q"
    return "N"


def _number_format(label):
    """Money gets a $ and 2 decimals; other numbers get commas and up to 2 decimals."""
    if "$" in label:
        return "$,.2f"
    return ",.2~f"


def _color_scale(df, color):
    """Fixed colours: stores always get their own colour, products theirs, others a set palette."""
    values = list(pd.unique(df[color].dropna()))
    if color == "store_id":
        domain = [s for s in STORE_COLORS if s in values]
        colors = [STORE_COLORS[s] for s in domain]
    elif color in ("store_name", "store"):
        name_to_color = {STORE_NAMES[s]: STORE_COLORS[s] for s in STORE_COLORS}
        domain = [n for n in name_to_color if n in values]
        # Any unknown store name goes at the end with a fallback colour.
        domain += [v for v in values if v not in name_to_color]
        colors = [name_to_color.get(n, FALLBACK_PALETTE[i % len(FALLBACK_PALETTE)])
                  for i, n in enumerate(domain)]
    else:
        domain = values
        colors = [OTHER_COLORS.get(str(v), FALLBACK_PALETTE[i % len(FALLBACK_PALETTE)])
                  for i, v in enumerate(domain)]
    return alt.Scale(domain=domain, range=colors)


def _color_encoding(df, color):
    """Colour channel with plain legend title and fixed colours."""
    title = LABELS.get(color, color.replace("_", " ").capitalize())
    return alt.Color(f"{color}:N", title=title, scale=_color_scale(df, color),
                     sort=None, legend=alt.Legend(orient="bottom", columns=3))


def _tooltips(df, x, y, color, x_label, y_label):
    """Tooltips use the same plain names as the axes."""
    tips = []
    x_type = _field_type(df[x])
    if x_type == "T":
        tips.append(alt.Tooltip(f"{x}:T", title=x_label, format="%b %d, %Y"))
    elif x_type == "Q":
        tips.append(alt.Tooltip(f"{x}:Q", title=x_label, format=_number_format(x_label)))
    else:
        tips.append(alt.Tooltip(f"{x}:N", title=x_label))
    tips.append(alt.Tooltip(f"{y}:Q", title=y_label, format=_number_format(y_label)))
    if color:
        tips.append(alt.Tooltip(f"{color}:N", title=LABELS.get(color, color.replace("_", " ").capitalize())))
    return tips


def _y_axis(y, y_label):
    """Quantitative y axis with readable number labels."""
    fmt = "$,.0f" if "$" in y_label else ",.2~f"
    return alt.Y(f"{y}:Q", title=y_label, axis=alt.Axis(format=fmt))


def _style(chart, title):
    """Shared look: title, height, fonts, light grid."""
    return (
        chart.properties(title=title, height=CHART_HEIGHT)
        .configure(font=FONT)
        .configure_title(fontSize=16, fontWeight="bold", anchor="start", color="#222222")
        .configure_axis(labelFontSize=12, titleFontSize=13, titleFontWeight="normal",
                        gridColor="#e6e6e6", domainColor="#888888", tickColor="#888888")
        .configure_legend(labelFontSize=12, titleFontSize=13, symbolSize=120)
        .configure_view(strokeWidth=0)
    )


def line_chart(df, x, y, color, title, x_label, y_label):
    """One line per colour group (usually one per store)."""
    _check_text(title, x_label, y_label)
    x_type = _field_type(df[x])
    # Show dots only when there are few points per line, so daily lines stay clean.
    groups = df[color].nunique() if color else 1
    show_points = len(df) / max(groups, 1) <= 60
    # Missing values (NaN) break the line instead of joining straight across the gap.
    mark = alt.Chart(df).mark_line(strokeWidth=2.2, point=show_points,
                                   invalid="break-paths-filter-domains")
    encoding = {
        "x": alt.X(f"{x}:{x_type}", title=x_label, sort=None),
        "y": _y_axis(y, y_label),
        "tooltip": _tooltips(df, x, y, color, x_label, y_label),
    }
    if color:
        encoding["color"] = _color_encoding(df, color)
    return _style(mark.encode(**encoding), title)


def bar_chart(df, x, y, color, title, x_label, y_label, sort=None):
    """Bars side by side: one bar per colour group within each x category."""
    _check_text(title, x_label, y_label)
    x_type = "T" if _field_type(df[x]) == "T" else "O"
    mark = alt.Chart(df).mark_bar(cornerRadiusTopLeft=2, cornerRadiusTopRight=2)
    encoding = {
        "x": alt.X(f"{x}:{x_type}", title=x_label, sort=sort, axis=alt.Axis(labelAngle=0, labelLimit=140)),
        "y": _y_axis(y, y_label),
        "tooltip": _tooltips(df, x, y, color, x_label, y_label),
    }
    if color:
        encoding["color"] = _color_encoding(df, color)
        encoding["xOffset"] = alt.XOffset(f"{color}:N", sort=_color_scale(df, color).domain)
    return _style(mark.encode(**encoding), title)


def stacked_bar_chart(df, x, y, color, title, x_label, y_label, sort=None):
    """Bars stacked by colour group (e.g. coffee / ice cream / food)."""
    _check_text(title, x_label, y_label)
    x_type = "T" if _field_type(df[x]) == "T" else "O"
    domain = _color_scale(df, color).domain
    # Stack in the same order as the legend.
    order_values = {v: i for i, v in enumerate(domain)}
    data = df.assign(_stack_order=df[color].map(order_values))
    mark = alt.Chart(data).mark_bar()
    encoding = {
        "x": alt.X(f"{x}:{x_type}", title=x_label, sort=sort, axis=alt.Axis(labelAngle=0, labelLimit=140)),
        "y": _y_axis(y, y_label),
        "color": _color_encoding(df, color),
        "order": alt.Order("_stack_order:Q", sort="ascending"),
        "tooltip": _tooltips(df, x, y, color, x_label, y_label),
    }
    return _style(mark.encode(**encoding), title)


def scatter_chart(df, x, y, color, title, x_label, y_label, trend=True):
    """Dots coloured by group, with a straight trend line per group."""
    _check_text(title, x_label, y_label)
    base = alt.Chart(df)
    x_enc = alt.X(f"{x}:Q", title=x_label, scale=alt.Scale(zero=False))
    y_enc = _y_axis(y, y_label)
    encoding = {"x": x_enc, "y": y_enc, "tooltip": _tooltips(df, x, y, color, x_label, y_label)}
    if color:
        encoding["color"] = _color_encoding(df, color)
    points = base.mark_circle(size=28, opacity=0.45).encode(**encoding)
    if not trend:
        return _style(points, title)
    # Straight-line (least squares) fit for each group.
    groupby = [color] if color else []
    line_enc = {"x": x_enc, "y": y_enc}
    if color:
        line_enc["color"] = _color_encoding(df, color)
    lines = (base.transform_regression(x, y, groupby=groupby)
             .mark_line(strokeWidth=3).encode(**line_enc))
    return _style(alt.layer(points, lines), title)
