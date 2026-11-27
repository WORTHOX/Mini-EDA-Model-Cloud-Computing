# EDA Engine
### Automated Exploratory Data Analysis & Interactive Natural-Language QA Console

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![Docker](https://img.shields.io/badge/Docker-Cloud%20Run%20Ready-2496ED.svg)](Dockerfile)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A domain-agnostic **EDA Engine** for automated 3-tier visual profiling and deterministic natural-language question answering on cleaned CSV datasets.

---

## Core Capabilities

- **Schema Profiler & Semantic Column Indexer (`schema_profiler.py`)**: Profiles uploaded CSV schemas once at ingestion — computing dtypes, cardinalities, bounded value-to-column lookup indices, and NumPy concept-vector representations across arbitrary schemas.
- **Baseline EDA (Univariate / Bivariate / Multivariate)**:
  - **Univariate (One Variable)**: Statistically ranked KPI cards, sampled continuous histograms, and Shannon-entropy ranked category breakdowns (strictly capped to prevent chart overload on wide datasets).
  - **Bivariate (Two Variables)**: Time-series trends, ANOVA $\eta^2$-ranked category comparisons, and top Pearson $|r|$ scatter relationships.
  - **Multivariate (Three+ Variables)**: Multi-metric bubble plots, low-cardinality cross-tab pivot tables, and segmented trend charts.
- **Interactive Natural-Language QA (`nlp_parser.py`)**:
  - Converts plain-English questions into validated query plans using semantic concept matching, entity value extraction, year/numeric filters, and superlative disambiguation (with optional `GEMINI_API_KEY` fallback).
  - **Whitelisted Pandas Execution Engine**: Zero `eval()` or `exec()` calls; strictly deterministic Pandas operations.
  - **Responsive Telemetry Console**: Dark-mode Plotly dashboard presenting direct plain-English answers, column/filter provenance, interactive responsive visuals, and exact breakdowns.

---

## Architecture

```
                               CSV Upload
                                   │
                                   ▼
                   ┌───────────────────────────────┐
                   │   Schema Profiler & Indexer   │
                   │     (schema_profiler.py)      │
                   └───────────────┬───────────────┘
                                   │
            ┌──────────────────────┴──────────────────────┐
            ▼                                             ▼
┌───────────────────────────────┐         ┌───────────────────────────────┐
│      INTERACTIVE QA ENGINE    │         │     BASELINE EDA ENGINE       │
│                               │         │                               │
│  • Semantic NL Query Parser   │         │  • Univariate (1 variable)    │
│  • Whitelisted Pandas Engine  │         │  • Bivariate (2 variables)    │
│  • Visual Selection Engine    │         │  • Multivariate (3+ vars)     │
│  • Grounded Summary Engine    │         │  • Statistical Scoring & Caps │
└───────────────────────────────┘         └───────────────────────────────┘
```

---

## Directory Structure

```
├── app/
│   ├── main.py                     # FastAPI entrypoint
│   ├── core/
│   │   ├── schema_profiler.py      # Schema profiler & semantic concept indexer
│   │   ├── page1_baseline_eda.py   # Insight-ranked Univariate/Bivariate/Multivariate generator
│   │   ├── nlp_parser.py           # Natural-language -> QueryPlan parser
│   │   ├── executor.py             # Whitelisted Pandas/DAX execution engine
│   │   ├── visual_selector.py      # Chart type selection engine
│   │   ├── field_mapper.py         # Visual encoding slot placement rules
│   │   └── summary_engine.py       # Grounded natural-language answer summarizer
│   ├── schemas/
│   │   ├── json_plan_schema.py     # Pydantic QueryPlan contract
│   │   └── visual_payload.py       # Plotly-ready ChartPayload contract
│   └── static/
│       └── index.html              # Responsive telemetry cockpit UI
├── tests/
│   ├── test_baseline_eda.py
│   ├── test_dax_pandas.py
│   ├── test_nlp_parser_v2.py
│   └── test_visual_rules.py
├── Dockerfile
├── requirements.txt
└── LICENSE
```

---

## Quick Start

```bash
source .venv/bin/activate
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

- **Dashboard**: [http://localhost:8000](http://localhost:8000)
- **API Docs**: [http://localhost:8000/docs](http://localhost:8000/docs)
- **Health**: [http://localhost:8000/health](http://localhost:8000/health)

Optional Gemini semantic fallback: set `GEMINI_API_KEY` in the environment before launching Uvicorn.

## Testing

```bash
python -m pytest tests/ -v
```
