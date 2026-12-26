"""Grounded Summary Engine.

Generates concise, factual natural-language summaries strictly derived from
computed Pandas execution results with zero hallucinated statistics.
"""

from __future__ import annotations

import math
from typing import Any, List, Union

import pandas as pd

from app.schemas.json_plan_schema import AggFn, OperationType, QueryPlan
from app.schemas.visual_payload import ChartType


# ---------------------------------------------------------------------------
# Number & filter formatting utilities
# ---------------------------------------------------------------------------


def _format_number(value: Any, is_currency: bool = False, is_count: bool = False) -> str:
    """Format numeric outputs clearly for executive & analyst readability."""
    if value is None or (isinstance(value, float) and (math.isnan(value) or math.isinf(value))):
        return "N/A"

    try:
        num = float(value)
    except (TypeError, ValueError):
        return str(value)

    if is_count and num == int(num):
        return f"{int(num):,}"

    prefix = "$" if is_currency else ""
    abs_num = abs(num)

    if abs_num >= 1_000_000_000:
        return f"{prefix}{num / 1_000_000_000:,.2f}B"
    if abs_num >= 1_000_000:
        return f"{prefix}{num / 1_000_000:,.2f}M"
    if abs_num >= 1_000:
        return f"{prefix}{num:,.0f}" if num == int(num) else f"{prefix}{num:,.2f}"
    if abs_num == 0:
        return f"{prefix}0"
    if abs_num < 1 and not is_count:
        return f"{num:,.3f}".rstrip("0").rstrip(".")

    if num == int(num):
        return f"{prefix}{int(num):,}"
    return f"{prefix}{num:,.2f}"


def _detect_currency(col_name: str) -> bool:
    currency_keywords = {
        "revenue", "sales", "price", "cost", "profit", "amount",
        "income", "expense", "budget", "spend", "fee", "salary",
        "wage", "payment", "freight",
    }
    return any(kw in col_name.lower() for kw in currency_keywords)


def _agg_fn_verb(fn: AggFn) -> str:
    return {
        AggFn.SUM: "total",
        AggFn.MEAN: "average",
        AggFn.COUNT: "count",
        AggFn.DISTINCT_COUNT: "distinct count",
        AggFn.MIN: "minimum",
        AggFn.MAX: "maximum",
        AggFn.STD: "standard deviation",
    }.get(fn, str(fn.value))


def _format_filter_clause(f: Any) -> str:
    """Format a FilterCondition cleanly, including list values for FilterOp.IN."""
    if getattr(f.op, "value", f.op) == "in" and isinstance(f.value, (list, tuple)):
        vals = ", ".join(str(v) for v in f.value)
        return f"{f.col} in ({vals})"
    return f"{f.col} {getattr(f.op, 'value', f.op)} {f.value}"


def _filter_suffix(query_plan: QueryPlan) -> str:
    if not query_plan.filter:
        return ""
    parts = [_format_filter_clause(f) for f in query_plan.filter]
    return f" (filtered by {', '.join(parts)})"


# ---------------------------------------------------------------------------
# Core summarization helpers
# ---------------------------------------------------------------------------


def _summarise_scalar(
    result_data: Any,
    query_plan: QueryPlan,
    columns: List[str],
) -> str:
    agg = query_plan.agg
    if agg is None:
        return f"The computed result is {_format_number(result_data)}."

    is_count = agg.fn in (AggFn.COUNT, AggFn.DISTINCT_COUNT)
    is_curr = False if is_count else _detect_currency(agg.col)
    verb = _agg_fn_verb(agg.fn)
    formatted = _format_number(result_data, is_currency=is_curr, is_count=is_count)
    return f"The {verb} of {agg.col} is {formatted}{_filter_suffix(query_plan)}."


def _summarise_grouped(
    df: pd.DataFrame,
    query_plan: QueryPlan,
    columns: List[str],
) -> str:
    agg = query_plan.agg
    if agg is None or df.empty:
        return f"The query returned {len(df)} rows."

    is_count = agg.fn in (AggFn.COUNT, AggFn.DISTINCT_COUNT)
    is_curr = False if is_count else _detect_currency(agg.col)
    verb = _agg_fn_verb(agg.fn)
    measure_col = agg.col

    agg_col_name: str | None = None
    if is_count and "Count" in df.columns:
        agg_col_name = "Count"
    else:
        for c in df.columns:
            if (c == measure_col or measure_col in c) and c not in (query_plan.group_by or []):
                if df[c].dtype.kind in ("i", "u", "f"):
                    agg_col_name = c
                    break
        if agg_col_name is None:
            for c in df.columns:
                if c not in (query_plan.group_by or []) and df[c].dtype.kind in ("i", "u", "f"):
                    agg_col_name = c
                    break

    if agg_col_name is None:
        return f"The query returned {len(df)} grouped results."

    group_col = query_plan.group_by[0] if query_plan.group_by else None
    filt_note = _filter_suffix(query_plan)

    # Sort copy descending for clean ranking summary without mutating result order
    ordered = df.sort_values(agg_col_name, ascending=False).reset_index(drop=True)

    # Compact breakdown for <= 6 groups (e.g., M: 135,131 | F: 67,485)
    if len(ordered) <= 6 and group_col and len(query_plan.group_by) == 1:
        items = [
            f"{ordered.at[i, group_col]}: {_format_number(ordered.at[i, agg_col_name], is_currency=is_curr, is_count=is_count)}"
            for i in range(len(ordered))
        ]
        if is_count:
            total = int(ordered[agg_col_name].sum())
            return (
                f"{group_col} {verb}{filt_note}: {' | '.join(items)} "
                f"(total {total:,} across {len(ordered)} groups)."
            )
        return f"{verb.title()} {measure_col} by {group_col}{filt_note}: {' | '.join(items)}."

    # Ranked overview for larger group counts
    top_val = ordered.at[0, agg_col_name]
    top_label = ordered.at[0, group_col] if group_col and group_col in ordered.columns else None
    if group_col and len(query_plan.group_by) > 1:
        top_label = " / ".join(str(ordered.at[0, g]) for g in query_plan.group_by if g in ordered.columns)

    formatted_top = _format_number(top_val, is_currency=is_curr, is_count=is_count)
    label_dim = " × ".join(query_plan.group_by) if query_plan.group_by else "group"

    parts: list[str] = []
    if top_label is not None:
        parts.append(f"Top {label_dim} for {verb} of {measure_col}{filt_note}: {top_label} ({formatted_top}).")
    else:
        parts.append(f"Highest {verb} of {measure_col}{filt_note}: {formatted_top}.")

    if len(ordered) > 1:
        second_val = _format_number(ordered.at[1, agg_col_name], is_currency=is_curr, is_count=is_count)
        second_lbl = (
            " / ".join(str(ordered.at[1, g]) for g in query_plan.group_by if g in ordered.columns)
            if query_plan.group_by else "2nd"
        )
        bottom_val = _format_number(ordered.at[len(ordered) - 1, agg_col_name], is_currency=is_curr, is_count=is_count)
        bottom_lbl = (
            " / ".join(str(ordered.at[len(ordered) - 1, g]) for g in query_plan.group_by if g in ordered.columns)
            if query_plan.group_by else "lowest"
        )
        parts.append(
            f"Runner-up: {second_lbl} ({second_val}); lowest shown: {bottom_lbl} ({bottom_val}) across {len(ordered)} groups."
        )

    return " ".join(parts)


def _summarise_filtered(
    df: pd.DataFrame,
    query_plan: QueryPlan,
    columns: List[str],
) -> str:
    filter_parts = [_format_filter_clause(f) for f in query_plan.filter]
    filter_desc = " and ".join(filter_parts) if filter_parts else "the requested criteria"
    return f"Found {len(df):,} matching records where {filter_desc}."


def _summarise_time_series(
    df: pd.DataFrame,
    query_plan: QueryPlan,
    columns: List[str],
) -> str:
    agg = query_plan.agg
    if agg is None or df.empty:
        return f"Time series contains {len(df)} periods."

    is_count = agg.fn in (AggFn.COUNT, AggFn.DISTINCT_COUNT)
    is_curr = False if is_count else _detect_currency(agg.col)
    verb = _agg_fn_verb(agg.fn)

    agg_col_name: str | None = "Count" if (is_count and "Count" in df.columns) else None
    if agg_col_name is None:
        for c in df.columns:
            if (c == agg.col or agg.col in c) and c not in (query_plan.group_by or []):
                if df[c].dtype.kind in ("i", "u", "f"):
                    agg_col_name = c
                    break

    if agg_col_name is None:
        return f"Time trend shows {len(df)} data points for {agg.col}."

    time_col = query_plan.group_by[0] if query_plan.group_by else None
    ordered = df.sort_values(time_col) if (time_col and time_col in df.columns) else df

    first_val = ordered[agg_col_name].iloc[0]
    last_val = ordered[agg_col_name].iloc[-1]
    peak_idx = ordered[agg_col_name].idxmax()
    peak_val = ordered.at[peak_idx, agg_col_name]
    peak_lbl = ordered.at[peak_idx, time_col] if (time_col and time_col in ordered.columns) else ""

    formatted_first = _format_number(first_val, is_currency=is_curr, is_count=is_count)
    formatted_last = _format_number(last_val, is_currency=is_curr, is_count=is_count)
    formatted_peak = _format_number(peak_val, is_currency=is_curr, is_count=is_count)

    peak_note = f" Peak was {formatted_peak}" + (f" in {peak_lbl}." if peak_lbl != "" else ".")
    if first_val != 0:
        change_pct = ((last_val - first_val) / abs(first_val)) * 100
        direction = "increased" if change_pct > 0 else "decreased"
        return (
            f"The {verb} of {agg.col}{_filter_suffix(query_plan)} {direction} from {formatted_first} "
            f"to {formatted_last} ({abs(change_pct):.1f}% overall) across {len(ordered)} periods.{peak_note}"
        )

    return (
        f"The {verb} of {agg.col}{_filter_suffix(query_plan)} moved from {formatted_first} "
        f"to {formatted_last} across {len(ordered)} periods.{peak_note}"
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def generate_summary(
    result_data: Union[pd.DataFrame, Any],
    query_plan: QueryPlan,
    chart_type: ChartType,
    columns: List[str],
) -> str:
    """Generate a factual natural-language answer strictly grounded in result numbers."""
    if not isinstance(result_data, pd.DataFrame):
        return _summarise_scalar(result_data, query_plan, columns)

    df = result_data
    if df.empty:
        return f"No matching records found{_filter_suffix(query_plan)}."

    if len(df) == 1 and len(df.columns) == 1:
        return _summarise_scalar(df.iloc[0, 0], query_plan, columns)

    if chart_type in (ChartType.LINE, ChartType.AREA):
        return _summarise_time_series(df, query_plan, columns)

    if query_plan.operation == OperationType.AGGREGATION and query_plan.group_by:
        return _summarise_grouped(df, query_plan, columns)

    if query_plan.operation in (OperationType.FILTER, OperationType.SORT):
        return _summarise_filtered(df, query_plan, columns)

    if chart_type in (ChartType.CARD, ChartType.GAUGE):
        numeric_cols = [c for c in df.columns if df[c].dtype.kind in ("i", "u", "f")]
        if numeric_cols:
            val = df[numeric_cols[0]].iloc[0]
            formatted = _format_number(val, is_currency=_detect_currency(numeric_cols[0]))
            return f"{numeric_cols[0]}: {formatted}."

    return f"Showing {len(df):,} rows across {len(df.columns)} columns."
