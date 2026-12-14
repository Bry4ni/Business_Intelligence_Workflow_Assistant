"""Chart helpers for the BI Assistant.

Everything is drawn on matplotlib ``Figure`` objects (never ``pyplot``), so it is
safe on a multi-user web server: no shared global state and nothing to leak.

* ``plot_*`` functions return a ``Figure`` (still usable from notebooks).
* ``standard_charts`` and ``render_chart`` return ``(png_bytes, title)`` ready
  for Streamlit or the PDF report.
"""

import logging
import math
import warnings
from io import BytesIO

import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure

from module.data_utils import normalize_column_name

logger = logging.getLogger("bi_assistant.charts")
sns.set_theme(style="whitegrid")

_MONTH_ABBR = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
MAX_BARS = 15
MAX_PIE_SLICES = 8


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _numeric(series: pd.Series) -> pd.Series:
    """Return numbers even if the column holds text like '$1,200'."""
    if pd.api.types.is_numeric_dtype(series):
        return series
    cleaned = series.astype(str).str.replace(r"[^0-9.\-]", "", regex=True)
    return pd.to_numeric(cleaned, errors="coerce")


def _to_png(fig: Figure) -> bytes:
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=150)
    return buf.getvalue()


def _monthly_totals(df: pd.DataFrame, month_col: str, revenue_col: str) -> pd.Series:
    """Sum revenue per month in chronological order (not alphabetical)."""
    revenue = _numeric(df[revenue_col])
    month = df[month_col]

    if pd.api.types.is_numeric_dtype(month):
        return revenue.groupby(month).sum().sort_index().rename(index=str)

    if not pd.api.types.is_datetime64_any_dtype(month):
        names = month.astype(str).str.strip().str.lower().str[:3]
        if names.isin(_MONTH_ABBR).all():  # Jan, February, ...
            totals = revenue.groupby(names.map(_MONTH_ABBR.index)).sum().sort_index()
            totals.index = [_MONTH_ABBR[i].title() for i in totals.index]
            return totals
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            parsed = pd.to_datetime(month, errors="coerce")
        if parsed.notna().mean() >= 0.8:
            month = parsed

    if pd.api.types.is_datetime64_any_dtype(month):
        totals = revenue.groupby(month.dt.to_period("M")).sum().sort_index()
        totals.index = totals.index.astype(str)
        return totals

    return revenue.groupby(month.astype(str)).sum()


# --------------------------------------------------------------------------- #
# Standard BI charts (column names default to the old hardcoded ones)
# --------------------------------------------------------------------------- #
def plot_revenue_by_product(df, product="Product", revenue="Revenue") -> Figure:
    values = _numeric(df[revenue])
    if values.notna().sum() == 0:
        raise ValueError(f"Column '{revenue}' has no numeric values.")
    totals = values.groupby(df[product]).sum().sort_values(ascending=False)
    truncated = len(totals) > MAX_BARS
    totals = totals.head(MAX_BARS)

    fig = Figure(figsize=(8, 5))
    ax = fig.subplots()
    sns.barplot(x=totals.index.astype(str), y=totals.values, ax=ax)
    ax.set_title("Total Revenue per Product" + (f" (top {MAX_BARS})" if truncated else ""))
    ax.set_xlabel(product)
    ax.set_ylabel(revenue)
    if ax.containers:
        ax.bar_label(ax.containers[0], fmt="%.0f", label_type="edge", padding=3)
    ax.tick_params(axis="x", labelrotation=45)
    fig.tight_layout()
    return fig


def plot_monthly_revenue(df, month="Month", revenue="Revenue") -> Figure:
    totals = _monthly_totals(df, month, revenue)
    if totals.empty:
        raise ValueError("No monthly data to plot.")

    n = len(totals)
    step = max(1, math.ceil(n / 20))  # keep x labels readable on long series
    fig = Figure(figsize=(10, 5))
    ax = fig.subplots()
    ax.plot(range(n), totals.values, marker="o")
    ax.set_xticks(range(0, n, step))
    ax.set_xticklabels([str(totals.index[i]) for i in range(0, n, step)], rotation=45, ha="right")
    ax.set_title("Monthly Revenue Trend")
    ax.set_xlabel(month)
    ax.set_ylabel(revenue)
    fig.tight_layout()
    return fig


def plot_revenue_by_region(df, region="Region", revenue="Revenue") -> Figure:
    totals = _numeric(df[revenue]).groupby(df[region]).sum().sort_values(ascending=False)
    totals = totals[totals > 0]  # pie charts can't show zero/negative slices
    if totals.empty:
        raise ValueError("No positive revenue values to plot.")
    if len(totals) > MAX_PIE_SLICES:
        other = totals.iloc[MAX_PIE_SLICES - 1:].sum()
        totals = pd.concat([totals.head(MAX_PIE_SLICES - 1), pd.Series({"Other": other})])

    fig = Figure(figsize=(6, 6))
    ax = fig.subplots()
    ax.pie(totals.values, labels=[str(i) for i in totals.index], autopct="%1.1f%%", startangle=90)
    ax.set_title("Revenue by Region")
    fig.tight_layout()
    return fig


def standard_charts(df: pd.DataFrame, roles: dict) -> list:
    """Build the standard charts that the inferred column roles allow.

    A chart that can't be drawn is skipped (and logged) without affecting the rest.
    """
    roles = roles or {}

    def available(*names):
        return all(roles.get(n) in df.columns for n in names)

    plans = [
        (("Revenue", "Product"), lambda: plot_revenue_by_product(df, roles["Product"], roles["Revenue"])),
        (("Revenue", "Month"), lambda: plot_monthly_revenue(df, roles["Month"], roles["Revenue"])),
        (("Revenue", "Region"), lambda: plot_revenue_by_region(df, roles["Region"], roles["Revenue"])),
    ]
    results = []
    for needed, build in plans:
        if not available(*needed):
            continue
        try:
            fig = build()
            results.append((_to_png(fig), fig.axes[0].get_title()))
        except Exception as exc:
            logger.warning("Standard chart %s skipped: %s", needed, exc)
    return results


# --------------------------------------------------------------------------- #
# AI-suggested charts
# --------------------------------------------------------------------------- #
def render_chart(df: pd.DataFrame, spec: dict, index: int):
    """Draw one Gemini-suggested chart and return ``(png_bytes, title)``."""
    chart_type = str(spec.get("chart_type", "")).lower()
    if chart_type not in ("bar", "line", "pie"):
        raise ValueError(f"Unsupported chart type: {chart_type!r}")

    title = spec.get("title") or f"Chart {index + 1}"
    x = normalize_column_name(spec.get("x"), df.columns)
    y = normalize_column_name(spec.get("y"), df.columns)
    hue = normalize_column_name(spec["hue"], df.columns) if spec.get("hue") else None
    if x not in df.columns or y not in df.columns:
        raise ValueError(f"Column not found in your data: {spec.get('x')!r} / {spec.get('y')!r}")
    if hue not in df.columns:
        hue = None

    data = df
    if not pd.api.types.is_numeric_dtype(df[y]):
        data = df.copy()
        data[y] = _numeric(df[y])

    fig = Figure(figsize=(10, 6))
    ax = fig.subplots()

    if chart_type == "bar":
        sns.barplot(data=data, x=x, y=y, hue=hue, estimator="sum", errorbar=None, ax=ax)
    elif chart_type == "line":
        sns.lineplot(data=data, x=x, y=y, hue=hue, estimator="sum", errorbar=None, ax=ax)
    else:  # pie
        pie_data = data.groupby(x)[y].sum()
        pie_data = pie_data[pie_data > 0]
        if pie_data.empty:
            raise ValueError("No positive values to plot.")
        ax.pie(pie_data, labels=pie_data.index, autopct="%1.1f%%")

    ax.set_title(title)
    if chart_type != "pie":
        ax.tick_params(axis="x", labelrotation=45)
    fig.tight_layout()
    return _to_png(fig), title
