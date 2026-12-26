"""Automated Baseline EDA Engine (Page 1).

Generates insight-ranked, volume-controlled exploratory visuals organized into
three analytical tiers:

  * **Tier 1 – Univariate**: KPI summary cards + top-ranked continuous
    distributions (histograms) + top-ranked categorical frequencies (bars).
  * **Tier 2 – Bivariate**: Top time-series trends, strongest category-vs-metric
    separations (scored by ANOVA eta-squared), and strongest numeric correlations
    (scored by Pearson |r|).
  * **Tier 3 – Multivariate**: High-signal 3-metric bubble plot, low-cardinality
    pivot matrix, and multi-dimensional stacked breakdown.

Design guarantees:
  * Strict per-tier visual caps prevent chart overload on wide datasets.
  * Continuous chart payloads (histograms, scatter, bubble) are capped to
    representative samples on large datasets (> 2,500 rows) while exact
    summary statistics (correlation r, KPI totals, ANOVA scores) use 100% of
    the data.
  * Additive metrics (Revenue, Profit, Units, Cost...) aggregate with SUM;
    intensive / attribute metrics (Age, Height, Weight, Temp, Rate...)
    aggregate with MEAN so grouped bars and trends remain meaningful.
"""

from __future__ import annotations

import logging
import math
import re
from itertools import combinations
from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from app.schemas.visual_payload import ChartPayload, ChartType, FieldPlacement

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Tier volume caps & sampling limits
# ---------------------------------------------------------------------------

_MAX_KPI_CARDS: int = 4
_MAX_UNI_HISTOGRAMS: int = 3
_MAX_UNI_BARS: int = 3
_MAX_UNI_TOTAL_CHARTS: int = 6       # Max visible Tier 1 charts (excl. CARD)

_MAX_BI_TRENDS: int = 2
_MAX_BI_CAT_BARS: int = 2
_MAX_BI_SCATTERS: int = 2
_MAX_BI_TOTAL_CHARTS: int = 5        # Max Tier 2 visuals

_MAX_MULTI_BUBBLES: int = 1
_MAX_MULTI_MATRICES: int = 1
_MAX_MULTI_STACKED: int = 1          # Max Tier 3 visuals = 3

_MAX_BAR_CATEGORIES: int = 12
_MAX_HIST_SAMPLE: int = 2500
_MAX_SCATTER_SAMPLE: int = 1500
_MAX_BUBBLE_SAMPLE: int = 1200

_GEO_KEYWORDS: frozenset[str] = frozenset({
    "lat", "latitude", "lon", "lng", "longitude", "city", "state",
    "country", "zip", "zipcode", "zip_code", "postal", "region",
    "location", "address", "county", "province", "district", "geo",
    "origin", "destination",
})
_DATE_KEYWORDS: frozenset[str] = frozenset({
    "date", "datetime", "timestamp", "time", "day", "month", "year", "period",
})
_NON_ADDITIVE_TOKENS: frozenset[str] = frozenset({
    "age", "height", "weight", "temp", "rate", "ratio", "pct", "percent",
    "percentage", "yield", "score", "index", "avg", "average", "mean",
    "median", "duration", "days", "day", "stay", "transit", "year",
    "lat", "lon", "rating", "margin",
})
_NON_ADDITIVE_PHRASES: Tuple[str, ...] = ("per_capita", "per capita")


# ---------------------------------------------------------------------------
# Column metadata model
# ---------------------------------------------------------------------------


class ColumnMeta(BaseModel):
    """Schema / metadata descriptor for a single DataFrame column."""

    name: str
    dtype_class: Literal["TEXT", "NUMERIC", "DATE", "GEO"]
    sample_values: List[Any] = Field(default_factory=list)
    null_count: int = 0
    unique_count: int = 0


# ---------------------------------------------------------------------------
# Column classification & statistical scoring helpers
# ---------------------------------------------------------------------------


def _is_geo_column(col_name: str) -> bool:
    """Return True if the column name matches a geographic keyword."""
    lower = col_name.lower()
    tokens = set(lower.replace("-", "_").split("_"))
    return any(kw == lower or kw in tokens for kw in _GEO_KEYWORDS)


def _try_parse_datetime(series: pd.Series) -> bool:
    """Return True if the series can be parsed reliably as datetime."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    try:
        sample = series.dropna().head(50).astype(str)
        if sample.empty:
            return False
        col_name_lower = str(series.name).lower() if series.name else ""
        has_date_keyword = any(kw in col_name_lower for kw in _DATE_KEYWORDS)
        has_date_pattern = sample.str.contains(
            r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}|^\d{1,2}[-/]\d{1,2}[-/]\d{2,4}", regex=True
        ).mean() > 0.5

        if not has_date_keyword and not has_date_pattern:
            return False
        if not has_date_pattern and sample.str.contains(r"\d", regex=True).mean() <= 0.5:
            return False

        pd.to_datetime(sample, errors="raise", format="mixed")
        return True
    except (ValueError, TypeError, OverflowError):
        return False


def classify_columns(df: pd.DataFrame) -> List[ColumnMeta]:
    """Classify every column in *df* into TEXT, NUMERIC, DATE, or GEO."""
    metas: List[ColumnMeta] = []

    for col in df.columns:
        series = df[col]
        null_count = int(series.isna().sum())
        unique_count = int(series.nunique())
        raw_samples = series.dropna().head(5).tolist()
        sample_values = [
            v if not (isinstance(v, float) and (math.isnan(v) or math.isinf(v))) else None
            for v in raw_samples
        ]

        if pd.api.types.is_numeric_dtype(series):
            dtype_class: Literal["TEXT", "NUMERIC", "DATE", "GEO"] = "NUMERIC"
        elif _try_parse_datetime(series):
            dtype_class = "DATE"
        elif _is_geo_column(col):
            dtype_class = "GEO"
        else:
            dtype_class = "TEXT"

        metas.append(ColumnMeta(
            name=col,
            dtype_class=dtype_class,
            sample_values=sample_values,
            null_count=null_count,
            unique_count=unique_count,
        ))

    return metas


def _safe_float(v: Any) -> Optional[float]:
    try:
        f = float(v)
        return None if (math.isnan(f) or math.isinf(f)) else round(f, 4)
    except (ValueError, TypeError):
        return None


def _fmt(val: Any) -> str:
    if val is None:
        return "N/A"
    try:
        n = float(val)
    except (TypeError, ValueError):
        return str(val)
    if abs(n) >= 1e9:
        return f"{n / 1e9:.2f}B"
    if abs(n) >= 1e6:
        return f"{n / 1e6:.2f}M"
    if abs(n) >= 1e3:
        return f"{n / 1e3:.1f}K"
    if isinstance(val, int) or n == int(n):
        return f"{int(n):,}"
    return f"{n:,.2f}"


def _is_year_numeric(meta: ColumnMeta, df: pd.DataFrame) -> bool:
    """Detect integer year columns like Year (1960..2016) stored as NUMERIC."""
    lower = meta.name.lower()
    if not any(tok in lower.replace("-", "_").split("_") for tok in ("year", "yr", "fiscal_year")):
        return False
    s = df[meta.name].dropna()
    if s.empty:
        return False
    return float(s.min()) >= 1800 and float(s.max()) <= 2150


def _is_identifier_like(meta: ColumnMeta, row_count: int) -> bool:
    """Detect row identifiers or free-text names with near-unique cardinality."""
    lower = meta.name.lower()
    if any(tok in lower.split("_") for tok in ("id", "uuid", "key")) or lower.endswith("_id"):
        return True
    if row_count > 100 and (meta.unique_count / row_count) > 0.3 and meta.unique_count > 100:
        return True
    return False


def _is_additive_metric(col_name: str) -> bool:
    """Return True if summing the column makes domain sense (Revenue, Units, Cost).

    Uses delimiter and camelCase boundary tokens so hints like ``rating`` or
    ``rate`` match ``Customer_Rating`` and ``Conversion_Rate`` cleanly without
    misclassifying unrelated words like ``Operating_Cost`` or ``Cumulative_Sales``.
    """
    lower = col_name.lower()
    if any(p in lower for p in _NON_ADDITIVE_PHRASES):
        return False
    snake = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", col_name).lower()
    tokens = [t for t in re.split(r"[\s_\-]+", snake) if t]
    return not any(t in _NON_ADDITIVE_TOKENS or t.startswith("percent") for t in tokens)


def _clean_finite_df(df: pd.DataFrame) -> pd.DataFrame:
    """Replace ±inf with NaN on float columns while avoiding copies on clean data."""
    out = df
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_float_dtype(s):
            arr = s.to_numpy(copy=False)
            if np.isinf(arr).any():
                if out is df:
                    out = df.copy()
                out[col] = s.replace([np.inf, -np.inf], np.nan)
    return out


def _score_numeric_interestingness(df: pd.DataFrame, meta: ColumnMeta) -> float:
    """Rank numeric columns for univariate insights (continuous spread + completeness)."""
    n_rows = max(len(df), 1)
    if _is_year_numeric(meta, df) or _is_identifier_like(meta, n_rows):
        return -1.0
    if meta.unique_count <= 2:
        return 0.05  # Binary flags belong in Bar frequency, not continuous histograms

    s = pd.to_numeric(df[meta.name], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if len(s) < 2:
        return 0.0

    completeness = 1.0 - (meta.null_count / n_rows)
    mean_abs = abs(float(s.mean()))
    std_val = float(s.std(ddof=0))
    if std_val == 0:
        return 0.0

    # Robust spread ratio (IQR / (max-min)) avoids outlier-dominated scores
    q75, q25 = np.percentile(s.values, [75, 25])
    span = float(s.max() - s.min())
    iqr_ratio = float(q75 - q25) / span if span > 0 else 0.0
    cv = min(std_val / (mean_abs + 1e-9), 3.0)
    card_bonus = min(math.log10(max(meta.unique_count, 2)), 2.5) / 2.5

    # Prefer natural primary metrics over noisy macro indicators when completeness ties
    short_name_bonus = 1.15 if len(meta.name) <= 18 else 0.85
    return completeness * (0.4 + 0.6 * iqr_ratio + 0.25 * cv) * (0.5 + 0.5 * card_bonus) * short_name_bonus


def _score_categorical_interestingness(df: pd.DataFrame, meta: ColumnMeta) -> float:
    """Rank categorical/geo columns by normalized Shannon entropy + sweet-spot cardinality."""
    n_rows = max(len(df), 1)
    if _is_identifier_like(meta, n_rows) or meta.unique_count < 2 or meta.unique_count > 100:
        return -1.0

    vc = df[meta.name].dropna().value_counts()
    if len(vc) < 2:
        return -1.0

    probs = (vc.values / vc.sum()).astype(float)
    entropy = float(-np.sum(probs * np.log2(probs + 1e-12)))
    max_entropy = math.log2(len(vc))
    norm_entropy = entropy / max_entropy if max_entropy > 0 else 0.0

    # Sweet spot: 2..20 categories most legible; slightly boost 3..15 over pure binary
    k = len(vc)
    if 3 <= k <= 15:
        card_factor = 1.2
    elif k == 2:
        card_factor = 0.95
    else:
        card_factor = max(0.4, 1.0 - (k - 15) / 100.0)

    completeness = 1.0 - (meta.null_count / n_rows)
    return completeness * norm_entropy * card_factor


def _anova_eta_squared(df: pd.DataFrame, cat_col: str, num_col: str) -> float:
    """Compute unbiased ANOVA effect size (SS_between / SS_total) across all categories.

    Tail categories beyond top ``_MAX_BAR_CATEGORIES`` are pooled into an
    internal ``__tail_other__`` bucket rather than discarded, preserving the full
    dataset variance denominator and avoiding selection bias.
    """
    sub = df[[cat_col, num_col]].copy()
    sub[num_col] = pd.to_numeric(sub[num_col], errors="coerce").replace([np.inf, -np.inf], np.nan)
    sub = sub.dropna()
    if len(sub) < 6:
        return 0.0

    vc = sub[cat_col].value_counts()
    if len(vc) < 2:
        return 0.0

    if len(vc) > _MAX_BAR_CATEGORIES:
        top_cats = set(vc.head(_MAX_BAR_CATEGORIES).index)
        cat_groups = sub[cat_col].where(sub[cat_col].isin(top_cats), other="__tail_other__")
    else:
        cat_groups = sub[cat_col]

    total_var = float(sub[num_col].var(ddof=0))
    if not math.isfinite(total_var) or total_var <= 1e-12:
        return 0.0

    grand_mean = float(sub[num_col].mean())
    grp = sub.assign(_grp=cat_groups).groupby("_grp", sort=False)[num_col].agg(["count", "mean"])
    ss_between = float(((grp["count"] * (grp["mean"] - grand_mean) ** 2)).sum())
    ss_total = total_var * len(sub)
    return min(max(ss_between / max(ss_total, 1e-12), 0.0), 1.0)


def _sample_series(series: pd.Series, max_n: int) -> pd.Series:
    if len(series) <= max_n:
        return series
    return series.sample(n=max_n, random_state=42)


def _sample_df(df: pd.DataFrame, max_n: int) -> pd.DataFrame:
    if len(df) <= max_n:
        return df
    return df.sample(n=max_n, random_state=42)


# ---------------------------------------------------------------------------
# Tier 1 – Univariate Analysis (Capped & Insight-Ranked)
# ---------------------------------------------------------------------------


def generate_univariate(
    df: pd.DataFrame,
    columns: List[ColumnMeta],
) -> List[ChartPayload]:
    """Generate top-ranked Tier-1 univariate payloads (KPI cards, histograms, frequency bars)."""
    if df.empty or not columns:
        return []
    df = _clean_finite_df(df)

    payloads: List[ChartPayload] = []

    # Score continuous numerics & meaningful categoricals/geos
    num_scored: List[Tuple[float, ColumnMeta]] = []
    for meta in columns:
        if meta.dtype_class == "NUMERIC":
            score = _score_numeric_interestingness(df, meta)
            num_scored.append((score, meta))
    num_scored.sort(key=lambda x: x[0], reverse=True)

    cat_scored: List[Tuple[float, ColumnMeta]] = []
    for meta in columns:
        if meta.dtype_class in ("TEXT", "GEO"):
            score = _score_categorical_interestingness(df, meta)
            if score > 0:
                cat_scored.append((score, meta))
        elif meta.dtype_class == "NUMERIC" and meta.unique_count <= 4 and not _is_year_numeric(meta, df):
            score = _score_categorical_interestingness(df, meta)
            if score > 0:
                cat_scored.append((score, meta))
    cat_scored.sort(key=lambda x: x[0], reverse=True)

    # 1. KPI Summary Cards (top _MAX_KPI_CARDS measures — used for KPI tiles & contract)
    kpi_targets = [m for _, m in num_scored[:_MAX_KPI_CARDS]]
    for meta in kpi_targets:
        series = df[meta.name].dropna()
        if series.empty:
            continue
        kpi_stats = {
            "count": len(df),
            "sum": _safe_float(series.sum()),
            "mean": _safe_float(series.mean()),
            "min": _safe_float(series.min()),
            "max": _safe_float(series.max()),
            "std": _safe_float(series.std(ddof=0)),
            "distinct_count": int(series.nunique()),
        }
        payloads.append(ChartPayload(
            chart_type=ChartType.CARD,
            title=f"KPI Summary – {meta.name}",
            field_placement=FieldPlacement(values=meta.name),
            data=[kpi_stats],
            summary_text=(
                f"{meta.name}: mean={_fmt(kpi_stats['mean'])}, "
                f"min={_fmt(kpi_stats['min'])}, max={_fmt(kpi_stats['max'])}."
            ),
        ))

    # Allocate visible chart slots across histograms and category bars (total <= _MAX_UNI_TOTAL_CHARTS)
    visual_charts: List[ChartPayload] = []

    hist_candidates = [(sc, m) for sc, m in num_scored if sc > 0]
    n_hists = min(len(hist_candidates), _MAX_UNI_HISTOGRAMS)
    n_bars = min(len(cat_scored), _MAX_UNI_TOTAL_CHARTS - n_hists)
    # If few categoricals, give spare slots to histograms (up to _MAX_UNI_TOTAL_CHARTS)
    if n_bars < _MAX_UNI_BARS:
        n_hists = min(len(hist_candidates), _MAX_UNI_TOTAL_CHARTS - n_bars)

    for _, meta in hist_candidates[:n_hists]:
        full_series = df[meta.name].dropna()
        if full_series.empty:
            continue
        sampled = _sample_series(full_series, _MAX_HIST_SAMPLE)
        mean_v, std_v = _safe_float(full_series.mean()), _safe_float(full_series.std(ddof=0))
        payloads_hist = ChartPayload(
            chart_type=ChartType.HISTOGRAM,
            title=f"Distribution – {meta.name}",
            field_placement=FieldPlacement(axis_x=meta.name),
            data=[{meta.name: float(v)} for v in sampled.tolist()],
            summary_text=(
                f"Mean = {_fmt(mean_v)}, Std = {_fmt(std_v)}, "
                f"Range [{_fmt(full_series.min())} – {_fmt(full_series.max())}] "
                f"(n = {len(full_series):,})."
            ),
        )
        visual_charts.append(payloads_hist)

    for _, meta in cat_scored[:n_bars]:
        vc = df[meta.name].dropna().value_counts().head(_MAX_BAR_CATEGORIES)
        if vc.empty:
            continue
        bar_data = [
            {meta.name: str(label), "Count": int(count)}
            for label, count in zip(vc.index, vc.values)
        ]
        top_pct = (vc.values[0] / max(len(df), 1)) * 100
        visual_charts.append(ChartPayload(
            chart_type=ChartType.BAR,
            title=f"Breakdown – {meta.name}" + (f" (Top {len(vc)})" if meta.unique_count > _MAX_BAR_CATEGORIES else ""),
            field_placement=FieldPlacement(axis_y=meta.name, axis_x="Count"),
            data=bar_data,
            summary_text=(
                f"Top value: {vc.index[0]} ({int(vc.values[0]):,}, {top_pct:.1f}% of rows; "
                f"{meta.unique_count} distinct values)."
            ),
        ))

    return payloads + visual_charts


# ---------------------------------------------------------------------------
# Tier 2 – Bivariate Analysis (Statistically Ranked & Capped)
# ---------------------------------------------------------------------------


def generate_bivariate(
    df: pd.DataFrame,
    columns: List[ColumnMeta],
) -> List[ChartPayload]:
    """Generate top-ranked Tier-2 bivariate insights (trends, category comparisons, scatters)."""
    if df.empty or not columns:
        return []
    df = _clean_finite_df(df)

    n_rows = len(df)
    date_cols = [c for c in columns if c.dtype_class == "DATE"]
    year_cols = [c for c in columns if c.dtype_class == "NUMERIC" and _is_year_numeric(c, df)]
    time_axes: List[Tuple[ColumnMeta, bool]] = [(c, False) for c in date_cols] + [(c, True) for c in year_cols]

    cont_num_cols = [
        c for c in columns
        if c.dtype_class == "NUMERIC"
        and c.unique_count > 5
        and not _is_year_numeric(c, df)
        and not _is_identifier_like(c, n_rows)
    ]
    # Include low-cardinality fallback numerics only if dataset has no continuous ones
    if not cont_num_cols:
        cont_num_cols = [c for c in columns if c.dtype_class == "NUMERIC" and not _is_year_numeric(c, df)]

    cat_cols = [
        c for c in columns
        if c.dtype_class in ("TEXT", "GEO")
        and 2 <= c.unique_count <= 60
        and not _is_identifier_like(c, n_rows)
    ]

    ranked_candidates: List[Tuple[float, str, ChartPayload]] = []

    # ── 1. Time Trends (DATE or Year × NUMERIC) ───────────────────────────
    for t_meta, is_year_axis in time_axes[:1]:  # Use primary time axis
        t_series = df[t_meta.name] if is_year_axis else pd.to_datetime(df[t_meta.name], errors="coerce")
        for n_meta in cont_num_cols:
            temp = pd.DataFrame({"t": t_series, "val": df[n_meta.name]}).dropna()
            if len(temp) < 4 or temp["t"].nunique() < 2:
                continue
            use_mean = is_year_axis or not _is_additive_metric(n_meta.name)
            agg_fn = "mean" if use_mean else "sum"
            agg = temp.groupby("t")["val"].agg(agg_fn).reset_index().sort_values("t")
            if len(agg) < 2:
                continue

            vals = agg["val"].values.astype(float)
            # Trend insight score: absolute Spearman/Pearson correlation with time order
            x_idx = np.arange(len(vals), dtype=float)
            std_v = float(np.std(vals))
            if std_v <= 1e-12:
                continue
            corr_t = abs(float(np.corrcoef(x_idx, vals)[0, 1]))
            if math.isnan(corr_t):
                corr_t = 0.0
            score = 0.35 + 0.65 * corr_t

            line_data = [
                {t_meta.name: int(row["t"]) if is_year_axis else str(row["t"]), n_meta.name: round(float(row["val"]), 3)}
                for _, row in agg.iterrows()
            ]
            verb = "Average" if use_mean else "Total"
            first_v, last_v = vals[0], vals[-1]
            pct = ((last_v - first_v) / abs(first_v) * 100) if abs(first_v) > 1e-9 else 0.0
            ranked_candidates.append((
                score,
                "trend",
                ChartPayload(
                    chart_type=ChartType.LINE,
                    title=f"Trend – {verb} {n_meta.name} over {t_meta.name}",
                    field_placement=FieldPlacement(axis_x=t_meta.name, axis_y=n_meta.name),
                    data=line_data,
                    summary_text=(
                        f"{verb} {n_meta.name} moved from {_fmt(first_v)} to {_fmt(last_v)} "
                        f"({pct:+.1f}%) across {len(agg)} periods."
                    ),
                ),
            ))

    # ── 2. Category × Numeric (Scored by ANOVA eta-squared) ──────────────
    for t_meta in cat_cols:
        for n_meta in cont_num_cols:
            eta2 = _anova_eta_squared(df, t_meta.name, n_meta.name)
            if eta2 <= 0.002 and len(cont_num_cols) > 2:
                continue
            use_mean = not _is_additive_metric(n_meta.name)
            agg_fn = "mean" if use_mean else "sum"
            grouped = (
                df.groupby(t_meta.name, sort=False)[n_meta.name]
                .agg(agg_fn)
                .dropna()
                .reset_index()
                .sort_values(n_meta.name, ascending=False)
                .head(_MAX_BAR_CATEGORIES)
            )
            if grouped.empty or len(grouped) < 2:
                continue

            bar_data = [
                {t_meta.name: str(row[t_meta.name]), n_meta.name: round(float(row[n_meta.name]), 3)}
                for _, row in grouped.iterrows()
            ]
            verb = "Average" if use_mean else "Total"
            ranked_candidates.append((
                max(eta2, 0.05),
                "cat_bar",
                ChartPayload(
                    chart_type=ChartType.CLUSTERED_BAR,
                    title=f"{verb} {n_meta.name} by {t_meta.name}",
                    field_placement=FieldPlacement(axis_y=t_meta.name, axis_x=n_meta.name),
                    data=bar_data,
                    summary_text=(
                        f"Highest {t_meta.name}: {grouped.iloc[0][t_meta.name]} ({_fmt(grouped.iloc[0][n_meta.name])}); "
                        f"variance explained eta² = {eta2:.3f}."
                    ),
                ),
            ))

    # ── 3. Numeric × Numeric Correlations (Fast Vectorized Matrix) ───────
    if len(cont_num_cols) >= 2:
        num_names = [c.name for c in cont_num_cols[:12]]
        corr_matrix = df[num_names].corr().abs()
        scatter_scored: List[Tuple[float, str, str, float]] = []
        for c1, c2 in combinations(num_names, 2):
            r_val = float(df[c1].corr(df[c2]))
            if math.isnan(r_val) or math.isinf(r_val):
                continue
            scatter_scored.append((abs(r_val), c1, c2, r_val))
        scatter_scored.sort(key=lambda x: x[0], reverse=True)

        seen_scatter_cols: set = set()
        kept_scatters = 0
        for abs_r, c1, c2, r_val in scatter_scored:
            if kept_scatters >= _MAX_BI_SCATTERS:
                break
            # Prefer diverse pairs once first scatter is chosen
            if kept_scatters >= 1 and (c1 in seen_scatter_cols and c2 in seen_scatter_cols) and len(scatter_scored) > 2:
                continue
            pair_df = df[[c1, c2]].dropna()
            if len(pair_df) < 3:
                continue
            sampled_pair = _sample_df(pair_df, _MAX_SCATTER_SAMPLE)
            scatter_data = [
                {c1: float(a), c2: float(b)}
                for a, b in zip(sampled_pair[c1].tolist(), sampled_pair[c2].tolist())
            ]
            strength = "strong" if abs_r >= 0.7 else "moderate" if abs_r >= 0.4 else "weak"
            ranked_candidates.append((
                0.25 + abs_r,
                "scatter",
                ChartPayload(
                    chart_type=ChartType.SCATTER,
                    title=f"Correlation – {c1} vs {c2} (r = {r_val:.3f})",
                    field_placement=FieldPlacement(axis_x=c1, axis_y=c2),
                    data=scatter_data,
                    summary_text=f"Pearson r = {r_val:.3f} ({strength} relationship across {len(pair_df):,} pairs).",
                ),
            ))
            seen_scatter_cols.update([c1, c2])
            kept_scatters += 1

    # Select balanced, non-redundant top _MAX_BI_TOTAL_CHARTS across sub-families
    trends = sorted([x for x in ranked_candidates if x[1] == "trend"], key=lambda x: x[0], reverse=True)
    cats = sorted([x for x in ranked_candidates if x[1] == "cat_bar"], key=lambda x: x[0], reverse=True)
    scatters = sorted([x for x in ranked_candidates if x[1] == "scatter"], key=lambda x: x[0], reverse=True)

    # Interleave round-robin across non-empty families so every applicable
    # bivariate pattern (trends, category comparisons, correlations) is represented
    # within the _MAX_BI_TOTAL_CHARTS cap.
    cats_dedup: List[ChartPayload] = []
    used_cat_dims: set = set()
    for _, _, p in cats:
        dim = p.field_placement.axis_y if isinstance(p.field_placement.axis_y, str) else ""
        if dim in used_cat_dims and len(cats) > 2:
            continue
        cats_dedup.append(p)
        used_cat_dims.add(dim)
        if len(cats_dedup) >= _MAX_BI_CAT_BARS:
            break

    buckets = [
        [p for _, _, p in trends[:_MAX_BI_TRENDS]],
        cats_dedup,
        [p for _, _, p in scatters[:_MAX_BI_SCATTERS]],
    ]
    selected: List[ChartPayload] = []
    idx = 0
    while len(selected) < _MAX_BI_TOTAL_CHARTS:
        added_this_round = False
        for bucket in buckets:
            if idx < len(bucket) and len(selected) < _MAX_BI_TOTAL_CHARTS:
                selected.append(bucket[idx])
                added_this_round = True
        if not added_this_round:
            break
        idx += 1

    return selected


# ---------------------------------------------------------------------------
# Tier 3 – Multivariate Analysis (3+ Variables, Insight-Selected)
# ---------------------------------------------------------------------------


def generate_multivariate(
    df: pd.DataFrame,
    columns: List[ColumnMeta],
) -> List[ChartPayload]:
    """Generate Tier-3 multivariate payloads (3D+ bubble, clean cross-tab matrix, stacked trend)."""
    if df.empty or not columns:
        return []
    df = _clean_finite_df(df)

    n_rows = len(df)
    payloads: List[ChartPayload] = []

    date_cols = [c for c in columns if c.dtype_class == "DATE"]
    year_cols = [c for c in columns if c.dtype_class == "NUMERIC" and _is_year_numeric(c, df)]
    cont_num_cols = [
        c for c in columns
        if c.dtype_class == "NUMERIC"
        and c.unique_count > 5
        and not _is_year_numeric(c, df)
        and not _is_identifier_like(c, n_rows)
    ]
    if len(cont_num_cols) < 3:
        cont_num_cols = [c for c in columns if c.dtype_class == "NUMERIC" and not _is_year_numeric(c, df)]

    # Prefer low-cardinality readable categories (2..25 uniques), sorted by cardinality ascending
    cat_cols = sorted(
        [
            c for c in columns
            if c.dtype_class in ("TEXT", "GEO")
            and 2 <= c.unique_count <= 60
            and not _is_identifier_like(c, n_rows)
        ],
        key=lambda c: c.unique_count,
    )

    # ── 1. Bubble Chart (3 Numeric + optional low-card Color) ─────────────
    if len(cont_num_cols) >= 3:
        # Pick top 3 numerics by univariate interestingness
        ranked_nums = sorted(
            cont_num_cols,
            key=lambda m: _score_numeric_interestingness(df, m),
            reverse=True,
        )
        x_col, y_col, size_col = ranked_nums[0], ranked_nums[1], ranked_nums[2]
        color_col = next((c for c in cat_cols if c.unique_count <= 10), cat_cols[0] if cat_cols else None)

        cols_needed = [x_col.name, y_col.name, size_col.name] + ([color_col.name] if color_col else [])
        bubble_df = _sample_df(df[cols_needed].dropna(), _MAX_BUBBLE_SAMPLE)
        if not bubble_df.empty:
            bubble_data = []
            for idx, row in bubble_df.iterrows():
                d: Dict[str, Any] = {
                    x_col.name: float(row[x_col.name]),
                    y_col.name: float(row[y_col.name]),
                    size_col.name: float(row[size_col.name]),
                }
                if color_col is not None:
                    d[color_col.name] = str(row[color_col.name])
                bubble_data.append(d)

            payloads.append(ChartPayload(
                chart_type=ChartType.BUBBLE,
                title=f"Multi-Metric Bubble – {x_col.name} × {y_col.name} (size: {size_col.name})",
                field_placement=FieldPlacement(
                    axis_x=x_col.name,
                    axis_y=y_col.name,
                    size=size_col.name,
                    color=color_col.name if color_col else None,
                ),
                data=bubble_data,
                summary_text=(
                    f"3D numeric view across {x_col.name}, {y_col.name}, size={size_col.name}"
                    + (f", segmented by {color_col.name}" if color_col else "")
                    + f" (n = {len(df):,})."
                ),
            ))

    # ── 2. Pivot / Matrix Table (2 readable categories × 1 numeric) ───────
    matrix_cats = [c for c in cat_cols if c.unique_count <= 25]
    if len(matrix_cats) < 2 and len(cat_cols) >= 2:
        matrix_cats = cat_cols[:2]
    # Ensure TestMultivariate fallback if schema only had wider text columns
    if len(matrix_cats) < 2:
        fallback_cats = [c for c in columns if c.dtype_class in ("TEXT", "GEO")]
        matrix_cats = fallback_cats[:2]

    if len(matrix_cats) >= 2 and cont_num_cols:
        # Put larger-cardinality cat as rows (max 12), smaller-cardinality cat as columns (max 6)
        c_pair = sorted(matrix_cats[:4], key=lambda c: c.unique_count)
        col_col = c_pair[0]
        row_col = c_pair[1]
        val_col = max(cont_num_cols, key=lambda m: _anova_eta_squared(df, row_col.name, m.name))

        top_rows = df[row_col.name].value_counts().head(12).index
        top_cols = df[col_col.name].value_counts().head(8).index
        sub = df[df[row_col.name].isin(top_rows) & df[col_col.name].isin(top_cols)]

        use_mean = not _is_additive_metric(val_col.name)
        agg_fn = "mean" if use_mean else "sum"
        try:
            pivot = pd.pivot_table(
                sub, index=row_col.name, columns=col_col.name,
                values=val_col.name, aggfunc=agg_fn, fill_value=0,
            )
            matrix_data = []
            for idx_val in pivot.index:
                row_dict: Dict[str, Any] = {row_col.name: str(idx_val)}
                for c in pivot.columns:
                    row_dict[str(c)] = round(float(pivot.at[idx_val, c]), 2)
                matrix_data.append(row_dict)

            verb = "Average" if use_mean else "Total"
            payloads.append(ChartPayload(
                chart_type=ChartType.MATRIX,
                title=f"Cross-Tab – {verb} {val_col.name} by {row_col.name} × {col_col.name}",
                field_placement=FieldPlacement(rows=row_col.name, columns=col_col.name, values=val_col.name),
                data=matrix_data,
                summary_text=f"{verb} {val_col.name} cross-tabulated across {row_col.name} ({len(matrix_data)}) × {col_col.name} ({len(pivot.columns)}).",
            ))
        except Exception:
            logger.warning("Pivot table generation failed; skipping.", exc_info=True)

    # ── 3. Stacked Time/Category Breakdown (Time × Category × Numeric) ─────
    time_col_meta = date_cols[0] if date_cols else (year_cols[0] if year_cols else None)
    if time_col_meta and cont_num_cols and cat_cols:
        is_yr = time_col_meta in year_cols
        n_meta = cont_num_cols[0]
        t_meta = next((c for c in cat_cols if 2 <= c.unique_count <= 8), cat_cols[0])
        temp = df[[time_col_meta.name, n_meta.name, t_meta.name]].copy()
        if not is_yr:
            temp[time_col_meta.name] = pd.to_datetime(temp[time_col_meta.name], errors="coerce")
        temp = temp.dropna()
        if not temp.empty:
            top_cats = temp[t_meta.name].value_counts().head(6).index.tolist()
            temp = temp[temp[t_meta.name].isin(top_cats)]
            # Group high-frequency daily timestamps into monthly buckets so stacked bars stay legible
            if not is_yr and temp[time_col_meta.name].nunique() > 60:
                temp[time_col_meta.name] = temp[time_col_meta.name].dt.to_period("M").dt.to_timestamp()
            use_mean = is_yr or not _is_additive_metric(n_meta.name)
            agg_fn = "mean" if use_mean else "sum"
            stacked = (
                temp.groupby([time_col_meta.name, t_meta.name])[n_meta.name]
                .agg(agg_fn).reset_index()
            ).sort_values(time_col_meta.name)

            stacked_data = [
                {
                    time_col_meta.name: int(row[time_col_meta.name]) if is_yr else row[time_col_meta.name].strftime("%Y-%m-%d"),
                    n_meta.name: round(float(row[n_meta.name]), 2),
                    t_meta.name: str(row[t_meta.name]),
                }
                for _, row in stacked.iterrows()
            ]
            verb = "Average" if use_mean else "Total"
            payloads.append(ChartPayload(
                chart_type=ChartType.STACKED_BAR,
                title=f"Segmented Trend – {verb} {n_meta.name} over {time_col_meta.name} by {t_meta.name}",
                field_placement=FieldPlacement(
                    axis_x=time_col_meta.name, axis_y=n_meta.name, legend=t_meta.name,
                ),
                data=stacked_data,
                summary_text=f"{verb} {n_meta.name} over {time_col_meta.name} segmented by {t_meta.name}.",
            ))

    return payloads[:3]


# ---------------------------------------------------------------------------
# Result model & master entry point
# ---------------------------------------------------------------------------


class BaselineEDAResult(BaseModel):
    """Complete result from the automated baseline EDA pipeline."""

    univariate: List[ChartPayload] = Field(default_factory=list)
    bivariate: List[ChartPayload] = Field(default_factory=list)
    multivariate: List[ChartPayload] = Field(default_factory=list)
    schema_info: Dict[str, Any] = Field(default_factory=dict)
    row_count: int = Field(default=0)
    column_count: int = Field(default=0)


def run_baseline_eda(df: pd.DataFrame) -> BaselineEDAResult:
    """Run the complete automated baseline EDA across Univariate, Bivariate, and Multivariate tiers."""
    logger.info("Starting baseline EDA: %d rows x %d columns.", len(df), len(df.columns))

    df = _clean_finite_df(df)
    col_metas = classify_columns(df)
    tier1 = generate_univariate(df, col_metas)
    tier2 = generate_bivariate(df, col_metas)
    tier3 = generate_multivariate(df, col_metas)

    schema_info: Dict[str, Any] = {
        "columns": [m.model_dump() for m in col_metas],
        "dtype_summary": {
            dtype: sum(1 for m in col_metas if m.dtype_class == dtype)
            for dtype in ("NUMERIC", "TEXT", "DATE", "GEO")
        },
    }

    return BaselineEDAResult(
        univariate=tier1,
        bivariate=tier2,
        multivariate=tier3,
        schema_info=schema_info,
        row_count=len(df),
        column_count=len(df.columns),
    )
