# EDA Engine: Technical Standard Operating Procedure

## 1. Executive Summary & Core Architectural Goal

This Standard Operating Procedure (SOP) defines the technical architecture, data flow, and implementation blueprint for **EDA Engine** — a domain-agnostic **Exploratory Data Analysis (EDA) and Interactive Question-Answering Engine**. The tool ingests a cleaned CSV dataset from any domain and exposes two main workflows:

1. **Automated Baseline EDA (Univariate, Bivariate & Multivariate Analysis)**
   - **Univariate (One Variable)**: KPI summary cards + top insight-ranked histograms and categorical breakdowns.
   - **Bivariate (Two Variables)**: Time-series trends, category comparisons ranked by ANOVA variance separation, and strongest numeric correlations.
   - **Multivariate (Three+ Variables)**: 3D+ bubble charts, readable cross-tabulation matrices, and segmented trends.
2. **Interactive Natural-Language QA**
   - Converts natural-language questions into validated query plans via semantic concept vectors, bounded value lookup indices, and optional Gemini fallback (`GEMINI_API_KEY`).
   - Executes all math deterministically in a whitelisted Pandas engine (`0 eval() / 0 exec()`).
   - Selects clean Plotly visualizations and emits grounded plain-English answers with column/filter provenance.

---

## 2. Project Directory Layout

```
eda_cloud_project/
├── app/
│   ├── main.py                     # FastAPI application entrypoint
│   ├── core/
│   │   ├── schema_profiler.py      # Schema profiler & semantic concept indexer
│   │   ├── page1_baseline_eda.py   # Univariate/Bivariate/Multivariate visual engine
│   │   ├── nlp_parser.py           # Natural Language -> QueryPlan parser
│   │   ├── executor.py             # Whitelisted Pandas / DAX execution engine
│   │   ├── visual_selector.py      # Company-standard visual decision engine
│   │   ├── field_mapper.py         # Slot placement rules
│   │   └── summary_engine.py       # Grounded result summarizer
│   ├── schemas/
│   │   ├── json_plan_schema.py     # Pydantic schema for query plan
│   │   └── visual_payload.py       # Chart payload specifications
│   └── static/
│       └── index.html              # Responsive cockpit UI
└── tests/
    ├── test_baseline_eda.py
    ├── test_dax_pandas.py
    ├── test_nlp_parser_v2.py
    └── test_visual_rules.py
```

---

## 3. Verification Checklist

- [x] **Schema Indexing**: Clean columns profiled once on upload into `SchemaContext` + `SemanticProfile`.
- [x] **Insight-Ranked Baseline EDA**: Univariate, Bivariate, and Multivariate visuals capped cleanly per tier without chart explosion.
- [x] **Deterministic Interactive QA**: Semantic NL query parsing with zero `eval()` / `exec()`.
- [x] **Grounded Answers**: Answers strictly report computed figures alongside column provenance.
