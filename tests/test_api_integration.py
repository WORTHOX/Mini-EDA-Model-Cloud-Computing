"""FastAPI TestClient Integration Tests & Hardening Verification.

Covers:
  1. Per-session isolation (concurrent uploads & isolated queries via X-Session-ID)
  2. Upload safety (>25 MB HTTP 413 rejection, utf-8-sig & latin-1 fallback, ±inf safety)
  3. Filtered correlation, grouped distinct_count axis mapping, and >200-period LINE sorting
  4. Unbiased ANOVA eta-squared calculation with >12 categories
  5. FilterOp.IN membership execution & natural-language multi-value query compilation
  6. Default omission of raw query_plan unless ?debug=true, CORS check, and async Gemini fallback
"""

from __future__ import annotations

import io
import json
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import app.main as main_module
from app.core.executor import execute_query_plan
from app.core.page1_baseline_eda import _anova_eta_squared, run_baseline_eda
from app.main import _sessions, _sessions_lock, app
from app.schemas.json_plan_schema import FilterCondition, FilterOp, OperationType, QueryPlan


@pytest.fixture(autouse=True)
def clear_sessions():
    """Ensure session store starts clean for every integration test."""
    with _sessions_lock:
        _sessions.clear()
    yield
    with _sessions_lock:
        _sessions.clear()


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


# ---------------------------------------------------------------------------
# 1. Per-Session Isolation & Health Check
# ---------------------------------------------------------------------------


class TestSessionIsolation:
    def test_concurrent_two_session_isolation(self, client: TestClient):
        csv_a = (
            "OrderDate,Region,Category,Revenue,Profit\n"
            "2024-01-01,North,Electronics,1000,200\n"
            "2024-01-02,South,Food,500,100\n"
        ).encode("utf-8")
        csv_b = (
            "Patient_ID,Department,Age,Treatment_Cost\n"
            "P1,Cardiology,65,5500\n"
            "P2,Oncology,54,18000\n"
        ).encode("utf-8")

        def _upload(sid: str, name: str, payload: bytes):
            return client.post(
                "/api/upload",
                headers={"X-Session-ID": sid},
                files={"file": (name, io.BytesIO(payload), "text/csv")},
            )

        with ThreadPoolExecutor(max_workers=2) as pool:
            f_a = pool.submit(_upload, "tab-a", "retail_a.csv", csv_a)
            f_b = pool.submit(_upload, "tab-b", "health_b.csv", csv_b)
            assert f_a.result().status_code == 200
            assert f_b.result().status_code == 200

        schema_a = client.get("/api/schema", headers={"X-Session-ID": "tab-a"}).json()
        schema_b = client.get("/api/schema", headers={"X-Session-ID": "tab-b"}).json()
        assert {c["name"] for c in schema_a["columns"]} == {"OrderDate", "Region", "Category", "Revenue", "Profit"}
        assert {c["name"] for c in schema_b["columns"]} == {"Patient_ID", "Department", "Age", "Treatment_Cost"}

        qa_a = client.post(
            "/api/query",
            headers={"X-Session-ID": "tab-a"},
            json={"question": "total revenue by region"},
        )
        qa_b = client.post(
            "/api/query",
            headers={"X-Session-ID": "tab-b"},
            json={"question": "average treatment cost by department"},
        )
        assert qa_a.status_code == 200
        assert qa_b.status_code == 200
        assert "North" in qa_a.json()["summary"]
        assert "Cardiology" in qa_b.json()["summary"] or "Oncology" in qa_b.json()["summary"]

        health_a = client.get("/health", headers={"X-Session-ID": "tab-a"}).json()
        health_other = client.get("/health", headers={"X-Session-ID": "tab-unknown"}).json()
        assert health_a["dataset_loaded"] is True
        assert health_a["dataset_name"] == "retail_a.csv"
        assert health_other["dataset_loaded"] is False


# ---------------------------------------------------------------------------
# 2. Upload Safety, Encoding Fallbacks & ±inf Sanitization
# ---------------------------------------------------------------------------


class TestUploadHardening:
    def test_rejects_oversized_upload_with_413(self, client: TestClient):
        oversized = b"col1,col2\n" + (b"1,2\n" * (6_600_000))  # > 25 MB
        assert len(oversized) > main_module._MAX_UPLOAD_BYTES
        resp = client.post(
            "/api/upload",
            headers={"X-Session-ID": "s-413"},
            files={"file": ("huge.csv", io.BytesIO(oversized), "text/csv")},
        )
        assert resp.status_code == 413
        assert "25 MB" in resp.json()["detail"]

    def test_utf8_bom_csv_stripped_and_loaded(self, client: TestClient):
        raw = "\ufeffName,Region,Sales\nAlice,North,120.5\nBob,South,80.0\n".encode("utf-8-sig")
        resp = client.post(
            "/api/upload",
            headers={"X-Session-ID": "s-bom"},
            files={"file": ("bom.csv", io.BytesIO(raw), "text/csv")},
        )
        assert resp.status_code == 200
        assert resp.json()["column_names"][0] == "Name"

    def test_latin1_csv_fallback_loads_and_queries(self, client: TestClient):
        # Latin-1 accented bytes invalid under UTF-8
        csv_text = "City,Sales\nSão Paulo,300\nMünchen,200\n"
        raw = csv_text.encode("latin-1")
        with pytest.raises(UnicodeDecodeError):
            raw.decode("utf-8-sig")

        resp = client.post(
            "/api/upload",
            headers={"X-Session-ID": "s-latin1"},
            files={"file": ("latin1.csv", io.BytesIO(raw), "text/csv")},
        )
        assert resp.status_code == 200
        q = client.post(
            "/api/query",
            headers={"X-Session-ID": "s-latin1"},
            json={"question": "total sales by city"},
        )
        assert q.status_code == 200
        assert "São Paulo" in q.json()["summary"]

    def test_inf_values_sanitized_cleanly_in_eda_and_query(self, client: TestClient):
        raw = (
            "Group,ValA,ValB\n"
            "A,10,100\n"
            "A,inf,200\n"
            "B,-inf,300\n"
            "B,20,400\n"
            "A,15,150\n"
            "B,25,350\n"
        ).encode("utf-8")
        up = client.post(
            "/api/upload",
            headers={"X-Session-ID": "s-inf"},
            files={"file": ("inf.csv", io.BytesIO(raw), "text/csv")},
        )
        assert up.status_code == 200

        eda_resp = client.get("/api/baseline-eda", headers={"X-Session-ID": "s-inf"})
        assert eda_resp.status_code == 200
        json.dumps(eda_resp.json(), allow_nan=False)  # Strict RFC 8259 check

        dist_resp = client.post(
            "/api/query",
            headers={"X-Session-ID": "s-inf"},
            json={"question": "what is the distribution of ValA?"},
        )
        assert dist_resp.status_code == 200
        json.dumps(dist_resp.json(), allow_nan=False)

        avg_resp = client.post(
            "/api/query",
            headers={"X-Session-ID": "s-inf"},
            json={"question": "average ValA"},
        )
        assert avg_resp.status_code == 200
        json.dumps(avg_resp.json(), allow_nan=False)

        # Also check run_baseline_eda called directly with Python float ±inf
        df_inf = pd.DataFrame({
            "Cat": ["X", "X", "X", "Y", "Y", "Y"],
            "Num": [1.0, float("inf"), 3.0, 2.0, float("-inf"), 6.0],
        })
        eda_obj = run_baseline_eda(df_inf)
        assert len(eda_obj.univariate) > 0


# ---------------------------------------------------------------------------
# 3. Analytical Bug Fixes (Correlation Filters, Distinct Count, Line Sort, ANOVA)
# ---------------------------------------------------------------------------


class TestAnalyticalBugFixes:
    def test_filtered_correlation_applies_filter_and_reports_provenance(self, client: TestClient):
        # North has exact +1.0 correlation; South has exact -1.0 correlation.
        # Unfiltered pooled correlation would be ~0.0; filtered North must be r = +1.0.
        rows = ["Region,Sales,Profit"]
        for i in range(1, 11):
            rows.append(f"North,{i * 10},{i * 2}")
        for i in range(1, 11):
            rows.append(f"South,{i * 10},{22 - i * 2}")
        raw = ("\n".join(rows) + "\n").encode("utf-8")

        up = client.post(
            "/api/upload",
            headers={"X-Session-ID": "s-corr"},
            files={"file": ("corr.csv", io.BytesIO(raw), "text/csv")},
        )
        assert up.status_code == 200

        q = client.post(
            "/api/query",
            headers={"X-Session-ID": "s-corr"},
            json={"question": "correlation between Sales and Profit where Region is 'North'"},
        )
        assert q.status_code == 200
        data = q.json()
        assert data["intent"] == "correlation"
        assert data["total_rows_matched"] == 10
        assert data["filters_applied"] == [{"col": "Region", "op": "==", "value": "North"}]
        assert "Region" in data["columns_used"]
        assert "r = 1.000" in data["summary"]

    def test_grouped_distinct_count_axis_matches_executor_column(self, client: TestClient):
        raw = (
            "Category,Amount\n"
            "Books,10\n"
            "Books,20\n"
            "Games,30\n"
            "Music,40\n"
            "Art,50\n"
            "Sports,60\n"
        ).encode("utf-8")
        up = client.post(
            "/api/upload",
            headers={"X-Session-ID": "s-dist"},
            files={"file": ("dist.csv", io.BytesIO(raw), "text/csv")},
        )
        assert up.status_code == 200

        q = client.post(
            "/api/query",
            headers={"X-Session-ID": "s-dist"},
            json={"question": "distinct count of Category by Category"},
        )
        assert q.status_code == 200
        body = q.json()
        assert "query_plan" not in body  # Default omits IR
        payload = body["chart_payload"]
        assert "Category_distinct" in payload["data"][0]
        fp = payload["field_placement"]
        assert fp["axis_x"] == "Category_distinct" or fp["axis_y"] == "Category_distinct" or fp["values"] == "Category_distinct"

    def test_chronological_line_sorting_before_200_slice(self, client: TestClient):
        # 260 dates shuffled intentionally out of order
        dates = pd.date_range("2024-01-01", periods=260, freq="D").strftime("%Y-%m-%d").tolist()
        rng = random.Random(99)
        shuffled_dates = dates[:]
        rng.shuffle(shuffled_dates)

        lines = ["OrderDate,Revenue"]
        for d in shuffled_dates:
            day_idx = dates.index(d) + 1
            lines.append(f"{d},{day_idx * 10}")
        raw = ("\n".join(lines) + "\n").encode("utf-8")

        up = client.post(
            "/api/upload",
            headers={"X-Session-ID": "s-line"},
            files={"file": ("trend260.csv", io.BytesIO(raw), "text/csv")},
        )
        assert up.status_code == 200

        q = client.post(
            "/api/query",
            headers={"X-Session-ID": "s-line"},
            json={"question": "show revenue trend over OrderDate"},
        )
        assert q.status_code == 200
        payload = q.json()["chart_payload"]
        assert payload["chart_type"] == "LINE"
        returned_dates = [row["OrderDate"] for row in payload["data"]]
        assert len(returned_dates) == 200
        # Must strictly equal the earliest 200 chronological dates sorted ascending
        assert returned_dates == dates[:200]

    def test_anova_eta_squared_includes_tail_categories(self):
        # Top 12 categories have constant value 10.0; tail categories (13..15) hold all signal (value 100.0).
        # Old bug dropped tail categories before variance computation and returned 0.0!
        rows = []
        for i in range(12):
            for _ in range(5):
                rows.append({"Cat": f"Top_{i}", "Val": 10.0})
        for i in range(3):
            for _ in range(3):
                rows.append({"Cat": f"Tail_{i}", "Val": 100.0})
        df = pd.DataFrame(rows)
        eta2 = _anova_eta_squared(df, "Cat", "Val")
        assert eta2 > 0.9


# ---------------------------------------------------------------------------
# 4. IN Multi-Value Filter Support (Executor + NL Parser + API)
# ---------------------------------------------------------------------------


class TestINFilterSupport:
    def test_executor_in_operator_case_insensitive_and_numeric(self):
        df = pd.DataFrame({
            "Team": ["United States", "China", "India", "Germany"],
            "Year": [2008, 2012, 2016, 2020],
            "Score": [10, 20, 30, 40],
        })
        plan_str = QueryPlan(
            operation=OperationType.FILTER,
            filter=[FilterCondition(col="Team", op=FilterOp.IN, value=["united states", " CHINA "])],
        )
        res_str = execute_query_plan(df, plan_str)
        assert res_str.row_count == 2
        assert {r["Team"] for r in res_str.result_data} == {"United States", "China"}

        plan_num = QueryPlan(
            operation=OperationType.FILTER,
            filter=[FilterCondition(col="Year", op=FilterOp.IN, value=["2012", 2020])],
        )
        res_num = execute_query_plan(df, plan_num)
        assert res_num.row_count == 2
        assert {r["Year"] for r in res_num.result_data} == {2012, 2020}

    def test_nl_compare_usa_and_china_uses_in_filter(self, client: TestClient):
        raw = (
            "Name,Team,Sport,Age\n"
            "A,United States,Swimming,22\n"
            "B,United States,Athletics,24\n"
            "C,China,Swimming,21\n"
            "D,India,Athletics,25\n"
            "E,Germany,Cycling,26\n"
        ).encode("utf-8")
        assert client.post(
            "/api/upload",
            headers={"X-Session-ID": "s-in1"},
            files={"file": ("oly.csv", io.BytesIO(raw), "text/csv")},
        ).status_code == 200

        q = client.post(
            "/api/query?debug=true",
            headers={"X-Session-ID": "s-in1"},
            json={"question": "compare USA and China"},
        )
        assert q.status_code == 200
        body = q.json()
        assert "query_plan" in body  # debug=true reveals IR
        in_filters = [f for f in body["filters_applied"] if f["op"] == "in"]
        assert len(in_filters) == 1
        assert in_filters[0]["col"] == "Team"
        assert set(in_filters[0]["value"]) == {"United States", "China"}
        teams_returned = {row["Team"] for row in body["chart_payload"]["data"]}
        assert teams_returned == {"United States", "China"}

    def test_nl_athletes_in_swimming_or_athletics_uses_in_filter(self, client: TestClient):
        raw = (
            "Name,Team,Sport,Age\n"
            "A,United States,Swimming,22\n"
            "B,China,Athletics,24\n"
            "C,India,Athletics,21\n"
            "D,Germany,Cycling,26\n"
        ).encode("utf-8")
        assert client.post(
            "/api/upload",
            headers={"X-Session-ID": "s-in2"},
            files={"file": ("oly2.csv", io.BytesIO(raw), "text/csv")},
        ).status_code == 200

        q = client.post(
            "/api/query",
            headers={"X-Session-ID": "s-in2"},
            json={"question": "athletes in Swimming or Athletics"},
        )
        assert q.status_code == 200
        body = q.json()
        assert "query_plan" not in body
        assert body["total_rows_matched"] == 3
        assert body["filters_applied"] == [
            {"col": "Sport", "op": "in", "value": ["Athletics", "Swimming"]}
        ] or body["filters_applied"] == [
            {"col": "Sport", "op": "in", "value": ["Swimming", "Athletics"]}
        ]


# ---------------------------------------------------------------------------
# 5. CORS & Async Gemini Fallback Behavior
# ---------------------------------------------------------------------------


class TestSecurityAndAsyncGemini:
    def test_cors_does_not_allow_credentials_with_wildcard(self):
        cors_mw = [m for m in app.user_middleware if "CORSMiddleware" in repr(m.cls)]
        assert cors_mw
        assert cors_mw[0].kwargs.get("allow_credentials") is False

    def test_gemini_local_first_verification_modes_and_error_fallback(self, client: TestClient, monkeypatch, capsys):
        import asyncio
        import httpx
        import pandas as pd
        from app.core.nlp_parser import (
            _GEMINI_FEW_SHOT_EXAMPLES,
            _normalize_gemini_plan_payload,
            try_gemini_query_plan,
        )
        from app.core.schema_profiler import SchemaProfiler

        raw = "Department,Cost,Category\nCardiology,500,A\nOncology,900,B\n".encode("utf-8")
        assert client.post(
            "/api/upload",
            headers={"X-Session-ID": "s-gem"},
            files={"file": ("med.csv", io.BytesIO(raw), "text/csv")},
        ).status_code == 200

        calls = []
        plan_queue = {}

        async def fake_gemini(question, ctx):
            calls.append(question)
            return plan_queue[question], None

        monkeypatch.setattr(main_module, "try_gemini_query_plan", fake_gemini)

        # 1. local mode (no GEMINI_API_KEY): zero Gemini calls; unrecognized query -> 422
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        r_no_key = client.post(
            "/api/query",
            headers={"X-Session-ID": "s-gem"},
            json={"question": "xyzzy unmapped phrase"},
        )
        assert r_no_key.status_code == 422
        assert len(calls) == 0

        r_local = client.post(
            "/api/query",
            headers={"X-Session-ID": "s-gem"},
            json={"question": "total cost by department"},
        )
        assert r_local.status_code == 200
        assert r_local.json()["engine_used"] == "local"
        assert "engine_note" not in r_local.json()
        assert len(calls) == 0

        # 2. local_verified mode (local and Gemini agree on normalized analytical core)
        monkeypatch.setenv("GEMINI_API_KEY", "dummy-test-key")
        q_agree = "total cost by department"
        plan_queue[q_agree] = QueryPlan(
            operation=OperationType.AGGREGATION,
            group_by=["Department"],
            agg={"col": "Cost", "fn": "sum"},
        )
        r_verified = client.post(
            "/api/query",
            headers={"X-Session-ID": "s-gem"},
            json={"question": q_agree},
        )
        assert r_verified.status_code == 200
        assert calls[-1] == q_agree
        assert r_verified.json()["engine_used"] == "local_verified"
        assert "engine_note" not in r_verified.json()

        # 3a. gemini_override mode (local and Gemini disagree -> execute Gemini plan)
        q_disagree = "total cost by department"
        plan_queue[q_disagree] = QueryPlan(
            operation=OperationType.AGGREGATION,
            group_by=["Category"],
            agg={"col": "Cost", "fn": "mean"},
            sort={"by": "Cost", "desc": True},
        )
        r_override = client.post(
            "/api/query?debug=true",
            headers={"X-Session-ID": "s-gem"},
            json={"question": q_disagree},
        )
        assert r_override.status_code == 200
        assert r_override.json()["engine_used"] == "gemini_override"
        assert r_override.json()["query_plan"]["group_by"] == ["Category"]
        assert r_override.json()["query_plan"]["agg"]["fn"] == "mean"

        # 3b. gemini_override mode (local raises ValueError & Gemini succeeds)
        q_unmapped = "xyzzy unmapped phrase"
        plan_queue[q_unmapped] = QueryPlan(
            operation=OperationType.AGGREGATION,
            group_by=["Department"],
            agg={"col": "Cost", "fn": "sum"},
        )
        r_with_key = client.post(
            "/api/query",
            headers={"X-Session-ID": "s-gem"},
            json={"question": q_unmapped},
        )
        assert r_with_key.status_code == 200
        assert r_with_key.json()["engine_used"] == "gemini_override"
        assert "Oncology" in r_with_key.json()["summary"]

        # 4. Real try_gemini_query_plan tests with 7-value Department column (verifying ICU is NOT truncated)
        depts = ["Cardiology", "Oncology", "Neurology", "Pediatrics", "Orthopedics", "Radiology", "ICU"]
        df_prof = pd.DataFrame({
            "Department": depts * 2,
            "Cost": [100.0 + i for i in range(14)],
        })
        ctx = SchemaProfiler().analyze_schema(df_prof)

        captured_reqs = []
        mode = {"status": 200}

        class MockAsyncClient:
            def __init__(self, *args, **kwargs):
                self.timeout = kwargs.get("timeout")

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            async def post(self, url, headers=None, json=None):
                captured_reqs.append({"url": url, "headers": headers, "json": json, "timeout": self.timeout})
                if mode["status"] != 200:
                    return httpx.Response(mode["status"], text='{"error":{"message":"API key not valid"}}')
                fenced = (
                    "```json\n"
                    '{"operation": "AGGREGATION", "aggregations": [{"fn": "SUM", "column": "Cost"}], '
                    '"group_by": ["Department"], "filters": [{"col": "Department", "op": "IN", "val": ["Cardiology", "ICU"]}], '
                    '"sort_desc": true, "limit": 5}\n'
                    "```"
                )
                return httpx.Response(
                    200,
                    json={"candidates": [{"content": {"parts": [{"text": fenced}]}}]},
                )

        monkeypatch.setattr(httpx, "AsyncClient", MockAsyncClient)
        monkeypatch.delenv("GEMINI_MODEL", raising=False)

        plan_ok, err_ok = asyncio.run(try_gemini_query_plan("compare Cardiology and ICU total cost", ctx))
        assert err_ok is None
        assert plan_ok is not None
        assert plan_ok.agg.fn.value == "sum" and plan_ok.filter[0].op.value == "in"
        assert plan_ok.filter[0].value == ["Cardiology", "ICU"]
        assert plan_ok.sort is not None and plan_ok.sort.desc is True
        assert captured_reqs[0]["headers"]["x-goog-api-key"] == "dummy-test-key"
        assert "models/gemini-3.1-flash-lite:generateContent" in captured_reqs[0]["url"]
        assert captured_reqs[0]["timeout"] == 15.0
        gen_cfg = captured_reqs[0]["json"]["generationConfig"]
        assert gen_cfg == {
            "temperature": 0.0,
            "maxOutputTokens": 256,
            "responseMimeType": "application/json",
            "thinkingConfig": {"thinkingBudget": 0},
        }
        sent_prompt = captured_reqs[0]["json"]["contents"][0]["parts"][0]["text"]
        assert "$defs" not in sent_prompt
        # Confirm 7th unique Department ("ICU") is included in Columns line, not truncated at 5
        dept_line = next(ln for ln in sent_prompt.splitlines() if ln.startswith("Department ("))
        assert "ICU" in dept_line and "Radiology" in dept_line

        for _, ex_plan in _GEMINI_FEW_SHOT_EXAMPLES:
            QueryPlan.model_validate(ex_plan)

        avg_norm = _normalize_gemini_plan_payload({
            "operation": "AGGREGATION",
            "agg": {"col": "Cost", "fn": "AVG"},
            "groupBy": "Department",
            "filter": [{"col": "Department", "op": "IN", "value": ["Cardiology"]}],
            "sort": {"col": "Cost", "order": "desc"},
        })
        avg_plan = QueryPlan.model_validate(avg_norm)
        assert avg_plan.agg.fn.value == "mean" and avg_plan.group_by == ["Department"]
        assert avg_plan.sort is not None and avg_plan.sort.by == "Cost" and avg_plan.sort.desc is True

        # 5. Gemini HTTP 400 error logs [GEMINI ERROR] and falls back to local mode with engine_note
        mode["status"] = 400
        plan_err, err_msg = asyncio.run(try_gemini_query_plan("total cost by department", ctx))
        assert plan_err is None and err_msg is not None and "400" in err_msg
        out = capsys.readouterr().out
        assert "[GEMINI ERROR]" in out and "400" in out

        monkeypatch.setattr(main_module, "try_gemini_query_plan", try_gemini_query_plan)
        r_fallback = client.post(
            "/api/query",
            headers={"X-Session-ID": "s-gem"},
            json={"question": "total cost by department"},
        )
        assert r_fallback.status_code == 200
        fb_body = r_fallback.json()
        assert fb_body["engine_used"] == "local"
        assert "400" in (fb_body.get("engine_note") or "")

    def test_startup_log_reflects_gemini_env(self, monkeypatch, capsys):
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        with TestClient(app):
            pass
        assert "[STARTUP] No GEMINI_API_KEY set (local deterministic mode)" in capsys.readouterr().out

        monkeypatch.setenv("GEMINI_API_KEY", "dummy-key")
        monkeypatch.delenv("GEMINI_MODEL", raising=False)
        with TestClient(app):
            pass
        assert "[STARTUP] GEMINI_API_KEY detected (model=gemini-3.1-flash-lite)" in capsys.readouterr().out
