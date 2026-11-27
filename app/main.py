"""
EDA Engine
==========
FastAPI application entrypoint.

Exposes endpoints for:
  - CSV ingestion & automated 3-tier baseline EDA (Univariate, Bivariate, Multivariate)
  - Natural-language interactive Q&A executed deterministically via whitelisted Pandas
  - Schema inspection & health telemetry
"""

from __future__ import annotations

import io
import math
import re
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.core.executor import ExecutionResult, execute_query_plan
from app.core.field_mapper import ColumnMeta as FieldColMeta, ColumnRole, DtypeClass, map_fields
from app.core.nlp_parser import NLQueryParser, try_gemini_query_plan
from app.core.page1_baseline_eda import BaselineEDAResult, classify_columns, run_baseline_eda
from app.core.schema_profiler import SchemaContext, SchemaProfiler, SemanticProfile
from app.core.summary_engine import generate_summary
from app.core.visual_selector import infer_intent, select_visual
from app.schemas.json_plan_schema import QueryPlan
from app.schemas.visual_payload import ChartPayload, ChartType, FieldPlacement

# ---------------------------------------------------------------------------
# App Initialization
# ---------------------------------------------------------------------------

app = FastAPI(
    title="EDA Engine",
    description="Domain-agnostic Exploratory Data Analysis & Interactive Natural-Language QA Engine.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# In-Memory Session State
# ---------------------------------------------------------------------------

_session: Dict[str, Any] = {
    "df": None,
    "schema_context": None,
    "semantic_profile": None,
    "parser": None,
    "baseline_eda": None,
    "columns_meta": None,
    "filename": None,
}

_STRICT_NUM_RE = re.compile(r"^[+-]?\d+(?:,\d{3})*(?:\.\d+)?(?:[eE][+-]?\d+)?$")


# ---------------------------------------------------------------------------
# Request / Response Models
# ---------------------------------------------------------------------------


class UploadResponse(BaseModel):
    filename: str
    rows: int
    columns: int
    column_names: List[str]
    message: str


class QueryRequest(BaseModel):
    question: str


class QueryResponse(BaseModel):
    query_plan: Dict[str, Any]
    chart_payload: Dict[str, Any]
    summary: str
    intent: str
    columns_used: List[str] = []
    filters_applied: List[Dict[str, Any]] = []
    total_rows_matched: int = 0


class HealthResponse(BaseModel):
    status: str
    dataset_loaded: bool
    dataset_name: Optional[str]
    row_count: Optional[int]
    column_count: Optional[int]


# ---------------------------------------------------------------------------
# DataFrame Cleaning Helpers
# ---------------------------------------------------------------------------


def _normalize_dataframe(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Clean column headers and normalize stringified numbers (e.g. Unicode minus '−5.10')."""
    df = raw_df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    for col in df.columns:
        s = df[col]
        if not (pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)):
            continue
        non_null = s.dropna()
        if non_null.empty:
            continue

        sample = non_null.head(200).astype(str).str.strip().str.replace("\u2212", "-", regex=False)
        num_ratio = sample.str.match(_STRICT_NUM_RE).mean()
        if num_ratio >= 0.90:
            cleaned = (
                s.astype(str)
                .str.strip()
                .str.replace("\u2212", "-", regex=False)
                .str.replace(",", "", regex=False)
            )
            converted = pd.to_numeric(cleaned, errors="coerce")
            if converted.notna().mean() >= 0.85 * (len(non_null) / max(len(s), 1)):
                df[col] = converted

    return df


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/", response_class=HTMLResponse)
async def root():
    return FileResponse("app/static/index.html")


@app.get("/health", response_model=HealthResponse)
async def health():
    df = _session.get("df")
    return HealthResponse(
        status="ok",
        dataset_loaded=df is not None,
        dataset_name=_session.get("filename"),
        row_count=len(df) if df is not None else None,
        column_count=len(df.columns) if df is not None else None,
    )


def _process_and_store_dataset(df: pd.DataFrame, filename: str) -> UploadResponse:
    """Profile schema once, initialize semantic NLP parser, run Baseline EDA, store in session."""
    if df.empty:
        raise HTTPException(status_code=400, detail="The dataset is empty.")

    df = _normalize_dataframe(df)

    profiler = SchemaProfiler()
    schema_ctx = profiler.analyze_schema(df)
    semantic_profile = profiler.build_semantic_profile(schema_ctx)
    parser = NLQueryParser(semantic_profile)

    columns_meta = classify_columns(df)
    baseline = run_baseline_eda(df)

    _session.update(
        {
            "df": df,
            "schema_context": schema_ctx,
            "semantic_profile": semantic_profile,
            "parser": parser,
            "baseline_eda": baseline,
            "columns_meta": columns_meta,
            "filename": filename,
        }
    )

    return UploadResponse(
        filename=filename,
        rows=len(df),
        columns=len(df.columns),
        column_names=list(df.columns),
        message="Dataset loaded successfully. Baseline EDA generated.",
    )


@app.post("/api/upload", response_model=UploadResponse)
async def upload_csv(file: UploadFile = File(...)):
    """Upload a cleaned CSV dataset for automated EDA and interactive QA."""
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are accepted.")

    try:
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents), low_memory=False)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse CSV: {exc}")

    return _process_and_store_dataset(df, file.filename)


@app.post("/api/sample/{sample_id}", response_model=UploadResponse)
async def load_sample_dataset(sample_id: str):
    """Load one of the built-in multi-domain sample datasets."""
    sample_files = {
        "retail": "sample_data.csv",
        "healthcare": "sample_healthcare.csv",
        "logistics": "sample_logistics.csv",
    }
    filename = sample_files.get(sample_id.lower())
    if not filename:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown sample '{sample_id}'. Available: {list(sample_files.keys())}",
        )

    try:
        df = pd.read_csv(filename, low_memory=False)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Could not load sample '{filename}': {exc}")

    return _process_and_store_dataset(df, filename)


@app.get("/api/baseline-eda")
async def get_baseline_eda():
    """Retrieve the automated Univariate, Bivariate, and Multivariate chart payloads."""
    if _session["baseline_eda"] is None:
        raise HTTPException(status_code=400, detail="No dataset uploaded. Please upload a CSV first.")

    baseline: BaselineEDAResult = _session["baseline_eda"]

    def _serialize_payloads(payloads: List[ChartPayload]) -> List[Dict[str, Any]]:
        return [p.model_dump(mode="json") if hasattr(p, "model_dump") else p.dict() for p in payloads]

    return {
        "schema_info": baseline.schema_info,
        "row_count": baseline.row_count,
        "column_count": baseline.column_count,
        "univariate": _serialize_payloads(baseline.univariate),
        "bivariate": _serialize_payloads(baseline.bivariate),
        "multivariate": _serialize_payloads(baseline.multivariate),
    }


@app.post("/api/query", response_model=QueryResponse)
async def query_dataset(request: QueryRequest):
    """Translate a natural-language question into a deterministic Pandas result + chart + summary."""
    if _session["df"] is None:
        raise HTTPException(status_code=400, detail="No dataset uploaded. Please upload a CSV first.")

    df: pd.DataFrame = _session["df"]
    parser: NLQueryParser = _session["parser"]
    schema_ctx: SchemaContext = _session["schema_context"]
    columns_meta = _session.get("columns_meta") or classify_columns(df)
    q_lower = request.question.lower()

    # Step 1: Parse NL -> QueryPlan (deterministic parser + optional Gemini fallback if key set)
    query_plan: Optional[QueryPlan] = None
    parse_err: Optional[Exception] = None
    try:
        query_plan = parser.parse(request.question, schema_ctx)
    except Exception as exc:
        parse_err = exc
        query_plan = try_gemini_query_plan(request.question, schema_ctx)

    if query_plan is None:
        raise HTTPException(status_code=422, detail=f"Could not parse the question: {parse_err}")

    # Step 2: Handle analytical Distribution / Correlation visuals cleanly before returning raw blobs
    resolved_cols = parser._resolve_columns(
        q_lower,
        schema_ctx,
        *parser._extract_value_mentions(request.question, q_lower, schema_ctx),
    )

    is_distribution_req = (
        any(w in q_lower for w in ("distribution", "histogram", "spread", "dispersion"))
        and not query_plan.group_by
        and query_plan.agg is not None
        and query_plan.agg.col in schema_ctx.numeric_columns
    )
    if is_distribution_req:
        target_col = query_plan.agg.col
        work = df
        if query_plan.filter:
            from app.core.executor import _apply_filters
            work = _apply_filters(work, query_plan.filter)
        series = work[target_col].dropna()
        sampled = series.sample(n=2500, random_state=42) if len(series) > 2500 else series
        if series.empty:
            summary = f"No non-null values for {target_col} matching the filters."
        else:
            summary = (
                f"Distribution of {target_col} across {len(series):,} records: "
                f"mean = {series.mean():,.2f}, median = {series.median():,.2f}, "
                f"std = {series.std(ddof=0):,.2f}, range [{series.min():,.2f} – {series.max():,.2f}]."
            )
        chart_payload = ChartPayload(
            chart_type=ChartType.HISTOGRAM,
            title=request.question,
            field_placement=FieldPlacement(axis_x=target_col),
            data=[{target_col: float(v)} for v in sampled.tolist()],
            summary_text=summary,
        )
        return QueryResponse(
            query_plan=query_plan.model_dump(mode="json"),
            chart_payload=chart_payload.model_dump(mode="json"),
            summary=summary,
            intent="distribution",
            columns_used=[target_col] + [f.col for f in query_plan.filter],
            filters_applied=[{"col": f.col, "op": f.op.value, "value": f.value} for f in query_plan.filter],
            total_rows_matched=len(series),
        )

    is_correlation_req = (
        any(w in q_lower for w in ("correlation", "correlated", "relationship", "scatter"))
        and query_plan.agg is None
    )
    if is_correlation_req:
        num_resolved = [c for c in resolved_cols if c in schema_ctx.numeric_columns]
        if len(num_resolved) >= 2:
            c1, c2 = num_resolved[0], num_resolved[1]
            work = df[[c1, c2]].dropna()
            r_val = float(work[c1].corr(work[c2])) if len(work) >= 2 else 0.0
            if math.isnan(r_val) or math.isinf(r_val):
                r_val = 0.0
            sampled_xy = work.sample(n=1500, random_state=42) if len(work) > 1500 else work
            strength = "strong" if abs(r_val) >= 0.7 else "moderate" if abs(r_val) >= 0.4 else "weak"
            direction = "positive" if r_val >= 0 else "negative"
            summary = (
                f"Pearson correlation between {c1} and {c2} is r = {r_val:.3f} "
                f"({strength} {direction} relationship across {len(work):,} records)."
            )
            chart_payload = ChartPayload(
                chart_type=ChartType.SCATTER,
                title=request.question,
                field_placement=FieldPlacement(axis_x=c1, axis_y=c2),
                data=[{c1: float(a), c2: float(b)} for a, b in zip(sampled_xy[c1].tolist(), sampled_xy[c2].tolist())],
                summary_text=summary,
            )
            return QueryResponse(
                query_plan=query_plan.model_dump(mode="json"),
                chart_payload=chart_payload.model_dump(mode="json"),
                summary=summary,
                intent="correlation",
                columns_used=[c1, c2],
                filters_applied=[],
                total_rows_matched=len(work),
            )

    # Step 3: Standard deterministic Pandas execution
    try:
        exec_result: ExecutionResult = execute_query_plan(df, query_plan)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Execution error: {exc}")

    # Step 4: Visual selection & field mapping
    involved_col_names = set(exec_result.columns_used)
    if query_plan.group_by:
        involved_col_names.update(query_plan.group_by)
    if query_plan.agg:
        involved_col_names.add(query_plan.agg.col)
    for f in query_plan.filter:
        involved_col_names.add(f.col)

    query_columns_meta = [c for c in columns_meta if c.name in involved_col_names] or columns_meta
    intent = infer_intent(query_plan, query_columns_meta)
    chart_type = select_visual(
        intent=intent,
        columns=query_columns_meta,
        has_date=any(c.dtype_class == "DATE" for c in query_columns_meta),
        has_geo=any(c.dtype_class == "GEO" for c in query_columns_meta),
        num_numeric=sum(1 for c in query_columns_meta if c.dtype_class == "NUMERIC"),
        num_categorical=sum(1 for c in query_columns_meta if c.dtype_class == "TEXT"),
    )

    # Override MAP -> BAR when plotting ranked country/city counts/totals unless choropleth lat/lon exists
    if chart_type == ChartType.MAP and query_plan.group_by:
        chart_type = ChartType.BAR

    # Avoid 20-slice pie/donut readability failures, keep single scalar -> Card,
    # render 2-dimension group-bys as Stacked Bar, and Year trends as Line
    if query_plan.agg is not None and not query_plan.group_by:
        chart_type = ChartType.CARD
    if intent == "time_trend" and query_plan.group_by and any(g.lower() in ("year", "yr", "fiscal_year") for g in query_plan.group_by):
        chart_type = ChartType.LINE
    if len(query_plan.group_by) >= 2 and query_plan.agg is not None:
        chart_type = ChartType.STACKED_BAR
    if query_plan.agg is not None and len(query_plan.group_by) == 1 and chart_type in (ChartType.CLUSTERED_BAR, ChartType.CLUSTERED_COLUMN):
        chart_type = ChartType.BAR
    if chart_type in (ChartType.PIE, ChartType.DONUT) and exec_result.row_count > 5:
        chart_type = ChartType.BAR

    try:
        field_meta = [
            FieldColMeta(
                name=c.name,
                dtype_class=DtypeClass(c.dtype_class),
                role=ColumnRole.MEASURE if c.dtype_class == "NUMERIC" else ColumnRole.DIMENSION,
            )
            for c in query_columns_meta
        ]
        field_placement = map_fields(field_meta, chart_type)
    except Exception:
        field_placement = FieldPlacement()

    # Align explicit axis placement with executor output column naming
    if query_plan.agg and query_plan.group_by:
        val_col = (
            "Count"
            if (query_plan.agg.fn.value == "count" and query_plan.agg.col in query_plan.group_by)
            else f"{query_plan.agg.col}_{query_plan.agg.fn.value}"
            if (query_plan.agg.col in query_plan.group_by and query_plan.agg.fn.value not in ("count", "distinct_count"))
            else query_plan.agg.col
        )
        g_col = query_plan.group_by[0]
        if chart_type == ChartType.STACKED_BAR and len(query_plan.group_by) >= 2:
            field_placement.axis_x = g_col
            field_placement.legend = query_plan.group_by[1]
            field_placement.axis_y = val_col
        elif chart_type == ChartType.LINE:
            field_placement.axis_x = g_col
            field_placement.axis_y = val_col
        elif chart_type in (ChartType.PIE, ChartType.DONUT):
            field_placement.legend = g_col
            field_placement.values = val_col
        elif chart_type == ChartType.BAR:
            field_placement.axis_y = g_col
            field_placement.axis_x = val_col
        else:
            field_placement.axis_x = g_col
            field_placement.axis_y = val_col

    result_df = pd.DataFrame(exec_result.result_data) if exec_result.result_data else pd.DataFrame()
    summary = generate_summary(
        result_data=result_df,
        query_plan=query_plan,
        chart_type=chart_type,
        columns=exec_result.columns_used,
    )

    # Sort time-series rows ascending by time axis so line charts never zig-zag
    display_rows = exec_result.result_data[:200] if len(exec_result.result_data) > 200 else exec_result.result_data
    if chart_type == ChartType.LINE and field_placement.axis_x and display_rows and field_placement.axis_x in display_rows[0]:
        display_rows = sorted(display_rows, key=lambda r: r.get(field_placement.axis_x) or 0)
    chart_payload = ChartPayload(
        chart_type=chart_type,
        title=request.question,
        field_placement=field_placement,
        data=display_rows,
        summary_text=summary,
    )

    return QueryResponse(
        query_plan=query_plan.model_dump(mode="json"),
        chart_payload=chart_payload.model_dump(mode="json"),
        summary=summary,
        intent=intent,
        columns_used=exec_result.columns_used,
        filters_applied=[{"col": f.col, "op": f.op.value, "value": f.value} for f in query_plan.filter],
        total_rows_matched=exec_result.row_count,
    )


@app.get("/api/schema")
async def get_schema():
    """Return the current dataset schema context."""
    if _session["schema_context"] is None:
        raise HTTPException(status_code=400, detail="No dataset uploaded.")
    ctx: SchemaContext = _session["schema_context"]
    return {
        "columns": [
            {
                "name": name,
                "dtype_class": ctx.column_types.get(name, "unknown"),
                "unique_count": ctx.cardinalities.get(name, 0),
                "null_count": round(ctx.null_fractions.get(name, 0) * ctx.row_count),
                "sample_values": ctx.sample_values.get(name, [])[:5],
            }
            for name in ctx.column_names
        ],
        "row_count": ctx.row_count,
        "column_count": len(ctx.column_names),
    }


try:
    app.mount("/static", StaticFiles(directory="app/static"), name="static")
except Exception:
    pass


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
