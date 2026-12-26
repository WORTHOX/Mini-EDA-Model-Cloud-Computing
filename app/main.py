"""
EDA Engine
==========
FastAPI application entrypoint.

Exposes endpoints for:
  - CSV ingestion & automated 3-tier baseline EDA (Univariate, Bivariate, Multivariate)
  - Natural-language interactive Q&A executed deterministically via whitelisted Pandas
  - Schema inspection & health telemetry

All session state is isolated per ``X-Session-ID`` header inside a thread-safe,
LRU + TTL-bounded store, and CPU-intensive Pandas work is offloaded to FastAPI's
threadpool so the async event loop remains responsive.
"""

from __future__ import annotations

import io
import math
import os
import re
import threading
import time
from collections import OrderedDict
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.core.executor import ExecutionResult, _apply_filters, execute_query_plan
from app.core.field_mapper import ColumnMeta as FieldColMeta, ColumnRole, DtypeClass, map_fields
from app.core.nlp_parser import NLQueryParser, try_gemini_query_plan
from app.core.page1_baseline_eda import BaselineEDAResult, classify_columns, run_baseline_eda
from app.core.schema_profiler import SchemaContext, SchemaProfiler, SemanticProfile
from app.core.summary_engine import _filter_suffix, generate_summary
from app.core.visual_selector import infer_intent, select_visual
from app.schemas.json_plan_schema import QueryPlan
from app.schemas.visual_payload import ChartPayload, ChartType, FieldPlacement

# ---------------------------------------------------------------------------
# App Initialization & Limits
# ---------------------------------------------------------------------------

_MAX_SESSIONS: int = 20
_SESSION_TTL_SECONDS: int = 30 * 60
_MAX_UPLOAD_BYTES: int = 25 * 1024 * 1024  # 25 MB
_UPLOAD_CHUNK_BYTES: int = 1024 * 1024     # 1 MB streaming chunks

@asynccontextmanager
async def _lifespan(_: FastAPI):
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    model = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite").strip() or "gemini-3.1-flash-lite"
    if api_key:
        print(f"[STARTUP] GEMINI_API_KEY detected (model={model})", flush=True)
    else:
        print("[STARTUP] No GEMINI_API_KEY set (local deterministic mode)", flush=True)
    yield


app = FastAPI(
    title="EDA Engine",
    description="Domain-agnostic Exploratory Data Analysis & Interactive Natural-Language QA Engine.",
    version="1.0.0",
    lifespan=_lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Thread-Safe Per-Session Store (LRU + Idle TTL)
# ---------------------------------------------------------------------------

_sessions: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
_sessions_lock = threading.Lock()

_STRICT_NUM_RE = re.compile(r"^[+-]?\d+(?:,\d{3})*(?:\.\d+)?(?:[eE][+-]?\d+)?$")


def _resolve_session_id(request: Request) -> str:
    """Extract sanitized X-Session-ID header or fall back to 'default'."""
    raw = request.headers.get("X-Session-ID", "").strip()
    return raw[:128] if raw else "default"


def _prune_expired_sessions_locked(now: float) -> None:
    """Evict expired idle sessions (caller must hold ``_sessions_lock``)."""
    expired = [
        sid
        for sid, entry in _sessions.items()
        if (now - entry.get("last_accessed", now)) > _SESSION_TTL_SECONDS
    ]
    for sid in expired:
        _sessions.pop(sid, None)


def _get_session(session_id: str) -> Optional[Dict[str, Any]]:
    """Fetch and touch a session atomically, or return None if missing/expired."""
    now = time.monotonic()
    with _sessions_lock:
        _prune_expired_sessions_locked(now)
        entry = _sessions.get(session_id)
        if entry is None:
            return None
        entry["last_accessed"] = now
        _sessions.move_to_end(session_id)
        return dict(entry)


def _set_session(session_id: str, session_data: Dict[str, Any]) -> None:
    """Insert or replace a session and enforce LRU cap."""
    now = time.monotonic()
    with _sessions_lock:
        _prune_expired_sessions_locked(now)
        _sessions[session_id] = {**session_data, "last_accessed": now}
        _sessions.move_to_end(session_id)
        while len(_sessions) > _MAX_SESSIONS:
            _sessions.popitem(last=False)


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
    query_plan: Optional[Dict[str, Any]] = None
    chart_payload: Dict[str, Any]
    summary: str
    intent: str
    columns_used: List[str] = []
    filters_applied: List[Dict[str, Any]] = []
    total_rows_matched: int = 0
    engine_used: str = "local"
    engine_note: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    dataset_loaded: bool
    dataset_name: Optional[str]
    row_count: Optional[int]
    column_count: Optional[int]


# ---------------------------------------------------------------------------
# DataFrame Cleaning & Serialization Helpers
# ---------------------------------------------------------------------------


def _normalize_dataframe(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Clean headers, strip ±inf floats, and normalize stringified numbers (e.g. '−5.10')."""
    df = raw_df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    for col in df.columns:
        s = df[col]
        if pd.api.types.is_numeric_dtype(s):
            if pd.api.types.is_float_dtype(s) and np.isinf(s.to_numpy(copy=False)).any():
                df[col] = s.replace([np.inf, -np.inf], np.nan)
            continue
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
            converted = pd.to_numeric(cleaned, errors="coerce").replace([np.inf, -np.inf], np.nan)
            if converted.notna().mean() >= 0.85 * (len(non_null) / max(len(s), 1)):
                df[col] = converted

    return df


def _sanitize_for_json(obj: Any) -> Any:
    """Recursively convert non-finite floats (NaN, ±inf) to None for strict JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, dict):
        return {k: _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_for_json(v) for v in obj]
    return obj


def _parse_csv_bytes(contents: bytes) -> pd.DataFrame:
    """Decode CSV bytes trying UTF-8 BOM first, then falling back cleanly to latin-1."""
    try:
        return pd.read_csv(io.BytesIO(contents), encoding="utf-8-sig", low_memory=False)
    except UnicodeDecodeError:
        return pd.read_csv(io.BytesIO(contents), encoding="latin-1", low_memory=False)


def _norm_filter_scalar(val: Any) -> Any:
    """Normalize filter literal values for order/case-insensitive plan comparison."""
    if isinstance(val, bool) or val is None:
        return val
    if isinstance(val, (int, float)):
        return float(val)
    text = str(val).strip()
    try:
        return float(text)
    except ValueError:
        return text.lower()


def _plan_signature(plan: QueryPlan) -> tuple:
    """Extract normalized analytical core (agg, group_by, filters, sort_desc) for agreement checks."""
    agg_sig = (plan.agg.fn.value, plan.agg.col) if plan.agg is not None else None
    gb_sig = frozenset(plan.group_by)
    filter_items = []
    for f in plan.filter:
        if f.op.value == "in" and isinstance(f.value, (list, tuple)):
            val_sig: Any = frozenset(_norm_filter_scalar(v) for v in f.value)
        else:
            val_sig = _norm_filter_scalar(f.value)
        filter_items.append((f.col, f.op.value, val_sig))
    sort_desc_sig = bool(plan.sort.desc) if plan.sort is not None else None
    return (agg_sig, gb_sig, frozenset(filter_items), sort_desc_sig)


def _plan_columns_valid(plan: QueryPlan, schema_ctx: SchemaContext) -> bool:
    """Verify every column referenced by an AI-generated QueryPlan exists in the schema."""
    valid_cols = set(schema_ctx.column_names)
    for f in plan.filter:
        if f.col not in valid_cols:
            return False
    for g in plan.group_by:
        if g not in valid_cols:
            return False
    if plan.agg and plan.agg.col not in valid_cols:
        return False
    if plan.sort and plan.sort.by not in valid_cols and plan.sort.by not in ("Count",):
        return False
    return True


def _serialize_filters(filters: List[Any]) -> List[Dict[str, Any]]:
    return [{"col": f.col, "op": f.op.value, "value": f.value} for f in filters]


def _sort_chronological_rows(rows: List[Dict[str, Any]], x_col: str) -> List[Dict[str, Any]]:
    """Sort chart rows ascending by *x_col* cleanly across numbers, ISO dates, or strings."""
    if not rows or x_col not in rows[0]:
        return rows
    all_numeric = all(isinstance(r.get(x_col), (int, float)) or r.get(x_col) is None for r in rows)
    if all_numeric:
        return sorted(
            rows,
            key=lambda r: (r.get(x_col) is None, float(r.get(x_col)) if r.get(x_col) is not None else 0.0),
        )
    return sorted(rows, key=lambda r: (r.get(x_col) is None, str(r.get(x_col) or "")))


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/", response_class=HTMLResponse)
async def root():
    return FileResponse("app/static/index.html")


@app.get("/health", response_model=HealthResponse)
async def health(request: Request):
    session = _get_session(_resolve_session_id(request))
    df = session.get("df") if session else None
    return HealthResponse(
        status="ok",
        dataset_loaded=df is not None,
        dataset_name=session.get("filename") if session else None,
        row_count=len(df) if df is not None else None,
        column_count=len(df.columns) if df is not None else None,
    )


def _process_and_store_dataset(
    df: pd.DataFrame, filename: str, session_id: str = "default"
) -> UploadResponse:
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

    _set_session(
        session_id,
        {
            "df": df,
            "schema_context": schema_ctx,
            "semantic_profile": semantic_profile,
            "parser": parser,
            "baseline_eda": baseline,
            "columns_meta": columns_meta,
            "filename": filename,
        },
    )

    return UploadResponse(
        filename=filename,
        rows=len(df),
        columns=len(df.columns),
        column_names=list(df.columns),
        message="Dataset loaded successfully. Baseline EDA generated.",
    )


@app.post("/api/upload", response_model=UploadResponse)
async def upload_csv(request: Request, file: UploadFile = File(...)):
    """Upload a cleaned CSV dataset (<= 25 MB, UTF-8-SIG or Latin-1) for EDA & QA."""
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are accepted.")

    session_id = _resolve_session_id(request)

    chunks: List[bytes] = []
    total_bytes = 0
    while True:
        chunk = await file.read(_UPLOAD_CHUNK_BYTES)
        if not chunk:
            break
        total_bytes += len(chunk)
        if total_bytes > _MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail="Uploaded CSV exceeds the 25 MB maximum size limit.",
            )
        chunks.append(chunk)
    contents = b"".join(chunks)

    try:
        df = await run_in_threadpool(_parse_csv_bytes, contents)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse CSV: {exc}")

    return await run_in_threadpool(_process_and_store_dataset, df, file.filename, session_id)


@app.post("/api/sample/{sample_id}", response_model=UploadResponse)
async def load_sample_dataset(sample_id: str, request: Request):
    """Load one of the built-in multi-domain sample datasets for the caller's session."""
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

    session_id = _resolve_session_id(request)
    try:
        df = await run_in_threadpool(lambda: pd.read_csv(filename, encoding="utf-8-sig", low_memory=False))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Could not load sample '{filename}': {exc}")

    return await run_in_threadpool(_process_and_store_dataset, df, filename, session_id)


@app.get("/api/baseline-eda")
async def get_baseline_eda(request: Request):
    """Retrieve the automated Univariate, Bivariate, and Multivariate chart payloads."""
    session = _get_session(_resolve_session_id(request))
    if not session or session.get("baseline_eda") is None:
        raise HTTPException(status_code=400, detail="No dataset uploaded. Please upload a CSV first.")

    baseline: BaselineEDAResult = session["baseline_eda"]

    def _serialize_payloads(payloads: List[ChartPayload]) -> List[Dict[str, Any]]:
        return [
            _sanitize_for_json(p.model_dump(mode="json") if hasattr(p, "model_dump") else p.dict())
            for p in payloads
        ]

    return {
        "schema_info": _sanitize_for_json(baseline.schema_info),
        "row_count": baseline.row_count,
        "column_count": baseline.column_count,
        "univariate": _serialize_payloads(baseline.univariate),
        "bivariate": _serialize_payloads(baseline.bivariate),
        "multivariate": _serialize_payloads(baseline.multivariate),
    }


def _compute_distribution_response(
    df: pd.DataFrame,
    query_plan: QueryPlan,
    question: str,
    debug: bool,
    engine_used: str = "local",
    engine_note: Optional[str] = None,
) -> QueryResponse:
    target_col = query_plan.agg.col  # type: ignore[union-attr]
    work = _apply_filters(df, query_plan.filter) if query_plan.filter else df
    series = pd.to_numeric(work[target_col], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    sampled = series.sample(n=2500, random_state=42) if len(series) > 2500 else series
    filt_note = _filter_suffix(query_plan)

    if series.empty:
        summary = f"No finite values found for {target_col}{filt_note}."
    else:
        summary = (
            f"Distribution of {target_col}{filt_note} across {len(series):,} records: "
            f"mean = {series.mean():,.2f}, median = {series.median():,.2f}, "
            f"std = {series.std(ddof=0):,.2f}, range [{series.min():,.2f} – {series.max():,.2f}]."
        )

    chart_payload = ChartPayload(
        chart_type=ChartType.HISTOGRAM,
        title=question,
        field_placement=FieldPlacement(axis_x=target_col),
        data=[{target_col: float(v)} for v in sampled.tolist() if math.isfinite(float(v))],
        summary_text=summary,
    )
    cols_used = list(dict.fromkeys([target_col] + [f.col for f in query_plan.filter]))
    return QueryResponse(
        query_plan=query_plan.model_dump(mode="json") if debug else None,
        chart_payload=_sanitize_for_json(chart_payload.model_dump(mode="json")),
        summary=summary,
        intent="distribution",
        columns_used=cols_used,
        filters_applied=_sanitize_for_json(_serialize_filters(query_plan.filter)),
        total_rows_matched=len(series),
        engine_used=engine_used,
        engine_note=engine_note,
    )


def _compute_correlation_response(
    df: pd.DataFrame,
    schema_ctx: SchemaContext,
    resolved_cols: List[str],
    query_plan: QueryPlan,
    question: str,
    debug: bool,
    engine_used: str = "local",
    engine_note: Optional[str] = None,
) -> Optional[QueryResponse]:
    filter_cols = {f.col for f in query_plan.filter}
    num_resolved = [
        c for c in resolved_cols
        if c in schema_ctx.numeric_columns and c not in schema_ctx.year_columns
    ]
    if len(num_resolved) < 2:
        num_resolved = [c for c in resolved_cols if c in schema_ctx.numeric_columns]
    if len(num_resolved) > 2:
        non_filter = [c for c in num_resolved if c not in filter_cols]
        if len(non_filter) >= 2:
            num_resolved = non_filter
    if len(num_resolved) < 2:
        return None

    c1, c2 = num_resolved[0], num_resolved[1]
    filtered_df = _apply_filters(df, query_plan.filter) if query_plan.filter else df
    work = filtered_df[[c1, c2]].replace([np.inf, -np.inf], np.nan).dropna()
    filt_note = _filter_suffix(query_plan)

    if len(work) < 2:
        r_val = 0.0
        summary = f"Insufficient valid pairs ({len(work)}) to compute correlation between {c1} and {c2}{filt_note}."
    else:
        r_val = float(work[c1].corr(work[c2]))
        if not math.isfinite(r_val):
            r_val = 0.0
        strength = "strong" if abs(r_val) >= 0.7 else "moderate" if abs(r_val) >= 0.4 else "weak"
        direction = "positive" if r_val >= 0 else "negative"
        summary = (
            f"Pearson correlation between {c1} and {c2}{filt_note} is r = {r_val:.3f} "
            f"({strength} {direction} relationship across {len(work):,} records)."
        )

    sampled_xy = work.sample(n=1500, random_state=42) if len(work) > 1500 else work
    chart_payload = ChartPayload(
        chart_type=ChartType.SCATTER,
        title=question,
        field_placement=FieldPlacement(axis_x=c1, axis_y=c2),
        data=[
            {c1: float(a), c2: float(b)}
            for a, b in zip(sampled_xy[c1].tolist(), sampled_xy[c2].tolist())
            if math.isfinite(float(a)) and math.isfinite(float(b))
        ],
        summary_text=summary,
    )
    cols_used = list(dict.fromkeys([c1, c2] + [f.col for f in query_plan.filter]))
    return QueryResponse(
        query_plan=query_plan.model_dump(mode="json") if debug else None,
        chart_payload=_sanitize_for_json(chart_payload.model_dump(mode="json")),
        summary=summary,
        intent="correlation",
        columns_used=cols_used,
        filters_applied=_sanitize_for_json(_serialize_filters(query_plan.filter)),
        total_rows_matched=len(work),
        engine_used=engine_used,
        engine_note=engine_note,
    )


def _execute_standard_query(
    df: pd.DataFrame,
    columns_meta: List[Any],
    query_plan: QueryPlan,
    question: str,
    debug: bool,
    engine_used: str = "local",
    engine_note: Optional[str] = None,
) -> QueryResponse:
    exec_result: ExecutionResult = execute_query_plan(df, query_plan)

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

    if chart_type == ChartType.MAP and query_plan.group_by:
        chart_type = ChartType.BAR
    if query_plan.agg is not None and not query_plan.group_by:
        chart_type = ChartType.CARD
    if intent == "time_trend" and query_plan.group_by and any(
        g.lower() in ("year", "yr", "fiscal_year") for g in query_plan.group_by
    ):
        chart_type = ChartType.LINE
    if len(query_plan.group_by) >= 2 and query_plan.agg is not None:
        chart_type = ChartType.STACKED_BAR
    if query_plan.agg is not None and len(query_plan.group_by) == 1 and chart_type in (
        ChartType.CLUSTERED_BAR,
        ChartType.CLUSTERED_COLUMN,
    ):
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
        if query_plan.agg.col in query_plan.group_by:
            if query_plan.agg.fn.value == "count":
                val_col = "Count"
            elif query_plan.agg.fn.value == "distinct_count":
                val_col = f"{query_plan.agg.col}_distinct"
            else:
                val_col = f"{query_plan.agg.col}_{query_plan.agg.fn.value}"
        else:
            val_col = query_plan.agg.col

        g_col = query_plan.group_by[0]
        if chart_type == ChartType.STACKED_BAR and len(query_plan.group_by) >= 2:
            field_placement.axis_x = g_col
            field_placement.legend = query_plan.group_by[1]
            field_placement.axis_y = val_col
        elif chart_type in (ChartType.LINE, ChartType.AREA):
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

    # Sort chronological time series BEFORE slicing to [:200]
    raw_rows = exec_result.result_data
    if chart_type in (ChartType.LINE, ChartType.AREA) and field_placement.axis_x:
        raw_rows = _sort_chronological_rows(raw_rows, field_placement.axis_x)
    display_rows = raw_rows[:200]

    chart_payload = ChartPayload(
        chart_type=chart_type,
        title=question,
        field_placement=field_placement,
        data=display_rows,
        summary_text=summary,
    )

    return QueryResponse(
        query_plan=query_plan.model_dump(mode="json") if debug else None,
        chart_payload=_sanitize_for_json(chart_payload.model_dump(mode="json")),
        summary=summary,
        intent=intent,
        columns_used=exec_result.columns_used,
        filters_applied=_sanitize_for_json(_serialize_filters(query_plan.filter)),
        total_rows_matched=exec_result.row_count,
        engine_used=engine_used,
        engine_note=engine_note,
    )


@app.post(
    "/api/query",
    response_model=QueryResponse,
    response_model_exclude_none=True,
)
async def query_dataset(request: Request, payload: QueryRequest, debug: bool = False):
    """Translate a natural-language question into a deterministic Pandas result + chart."""
    session = _get_session(_resolve_session_id(request))
    if not session or session.get("df") is None:
        raise HTTPException(status_code=400, detail="No dataset uploaded. Please upload a CSV first.")

    df: pd.DataFrame = session["df"]
    parser: NLQueryParser = session["parser"]
    schema_ctx: SchemaContext = session["schema_context"]
    columns_meta = session.get("columns_meta") or await run_in_threadpool(classify_columns, df)
    q_lower = payload.question.lower()

    # Step 1: Local-First parsing + optional Gemini verification & override
    local_plan: Optional[QueryPlan] = None
    local_err: Optional[Exception] = None
    try:
        local_plan = await run_in_threadpool(parser.parse, payload.question, schema_ctx)
    except Exception as exc:
        local_err = exc

    query_plan: Optional[QueryPlan] = None
    engine_used: str = "local"
    engine_note: Optional[str] = None

    if os.getenv("GEMINI_API_KEY", "").strip():
        ai_result = await try_gemini_query_plan(payload.question, schema_ctx)
        if isinstance(ai_result, tuple):
            gemini_plan, gemini_err = ai_result
        else:
            gemini_plan, gemini_err = ai_result, None

        gemini_valid = gemini_plan is not None and _plan_columns_valid(gemini_plan, schema_ctx)
        if gemini_valid and local_plan is not None:
            if _plan_signature(local_plan) == _plan_signature(gemini_plan):
                query_plan = local_plan
                engine_used = "local_verified"
            else:
                query_plan = gemini_plan
                engine_used = "gemini_override"
        elif gemini_valid:
            query_plan = gemini_plan
            engine_used = "gemini_override"
        else:
            reason = gemini_err or (
                "Gemini referenced unknown column(s)" if gemini_plan is not None else "Gemini returned no plan"
            )
            engine_note = f"Gemini fallback: {reason[:160]}"
            if local_plan is not None:
                query_plan = local_plan
                engine_used = "local"
    else:
        if local_plan is not None:
            query_plan = local_plan
            engine_used = "local"

    if query_plan is None:
        detail = f"Could not parse the question: {local_err}"
        if engine_note:
            detail = f"{engine_note} | Local parser: {local_err}"
        raise HTTPException(status_code=422, detail=detail)

    # Step 2: Distribution / Correlation analytical shortcuts (computed in threadpool)
    is_distribution_req = (
        any(w in q_lower for w in ("distribution", "histogram", "spread", "dispersion"))
        and not query_plan.group_by
        and query_plan.agg is not None
        and query_plan.agg.col in schema_ctx.numeric_columns
    )
    if is_distribution_req:
        return await run_in_threadpool(
            _compute_distribution_response,
            df,
            query_plan,
            payload.question,
            debug,
            engine_used,
            engine_note,
        )

    is_correlation_req = (
        any(w in q_lower for w in ("correlation", "correlated", "relationship", "scatter"))
        and query_plan.agg is None
        and not query_plan.group_by
    )
    if is_correlation_req:
        resolved_cols = await run_in_threadpool(parser.resolve_columns, payload.question, schema_ctx)
        corr_resp = await run_in_threadpool(
            _compute_correlation_response,
            df,
            schema_ctx,
            resolved_cols,
            query_plan,
            payload.question,
            debug,
            engine_used,
            engine_note,
        )
        if corr_resp is not None:
            return corr_resp

    # Step 3 & 4: Standard deterministic Pandas execution + chart selection
    try:
        return await run_in_threadpool(
            _execute_standard_query,
            df,
            columns_meta,
            query_plan,
            payload.question,
            debug,
            engine_used,
            engine_note,
        )
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Execution error: {exc}")


@app.get("/api/schema")
async def get_schema(request: Request):
    """Return the current session's dataset schema context."""
    session = _get_session(_resolve_session_id(request))
    if not session or session.get("schema_context") is None:
        raise HTTPException(status_code=400, detail="No dataset uploaded.")
    ctx: SchemaContext = session["schema_context"]
    return _sanitize_for_json({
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
    })


try:
    app.mount("/static", StaticFiles(directory="app/static"), name="static")
except Exception:
    pass


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
