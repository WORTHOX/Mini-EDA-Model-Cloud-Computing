"""Schema Profiler & Semantic Column Indexer.

Analyzes any cleaned DataFrame at ingestion time to build a shared metadata
profile (``SchemaContext``) and a vectorized semantic index (``SemanticProfile``)
for downstream baseline visualization ranking and natural-language query parsing.

No runtime external model calls are required: column-to-concept matching uses
a deterministic multi-signal NumPy vector representation combining normalized
tokens, character 3-grams, morphological stems, universal analytical concept
clusters, and bounded value-to-column reverse lookups.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class SchemaContext:
    """Comprehensive schema profile extracted once at dataset ingestion.

    Shared by both Baseline EDA visual ranking and Natural-Language QA parsing.
    """

    column_names: List[str] = field(default_factory=list)
    column_types: Dict[str, str] = field(default_factory=dict)
    sample_values: Dict[str, List[Any]] = field(default_factory=dict)
    value_ranges: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    cardinalities: Dict[str, int] = field(default_factory=dict)
    date_ranges: Dict[str, Tuple[str, str]] = field(default_factory=dict)
    detected_patterns: Dict[str, List[str]] = field(default_factory=dict)
    row_count: int = 0
    null_fractions: Dict[str, float] = field(default_factory=dict)
    numeric_columns: List[str] = field(default_factory=list)
    categorical_columns: List[str] = field(default_factory=list)
    date_columns: List[str] = field(default_factory=list)
    geo_columns: List[str] = field(default_factory=list)
    year_columns: List[str] = field(default_factory=list)
    binary_columns: List[str] = field(default_factory=list)
    # Reverse index: lowercase value / scoped alias -> list of candidate (column, canonical_val)
    # Pre-sorted descending by phrase length at schema profiling time.
    value_to_column_map: Dict[str, str] = field(default_factory=dict)
    value_canonical_map: Dict[Tuple[str, str], Any] = field(default_factory=dict)
    sorted_value_keys: List[str] = field(default_factory=list)
    semantic_column_synonyms: Dict[str, Set[str]] = field(default_factory=dict)


@dataclass
class SemanticProfile:
    """Vectorized semantic knowledge profile built from ``SchemaContext``."""

    column_embeddings: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    domain_vocabulary: Set[str] = field(default_factory=set)
    query_templates: List[Dict[str, Any]] = field(default_factory=list)
    normalization_params: Dict[str, Dict[str, float]] = field(default_factory=dict)
    schema_fingerprint: str = ""
    # Normalized dense embedding matrix (n_columns, n_features) + feature index
    vocab_index: Dict[str, int] = field(default_factory=dict)
    column_matrix: Optional[np.ndarray] = None
    ordered_columns: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Pattern, role & concept vocabularies
# ---------------------------------------------------------------------------

_PATTERN_REGEXES: List[Tuple[str, re.Pattern[str]]] = [
    ("email", re.compile(r"^[\w.+-]+@[\w-]+\.[\w.]+$")),
    ("phone", re.compile(r"^[\+]?[\d\s\-().]{7,20}$")),
    ("url", re.compile(r"^https?://\S+$")),
    ("currency", re.compile(r"^[\$€£¥₹][\d,]+\.?\d*$")),
    ("percentage", re.compile(r"^\d+\.?\d*\s*%$")),
    ("iso_date", re.compile(r"^\d{4}-\d{2}-\d{2}")),
    ("us_date", re.compile(r"^\d{1,2}/\d{1,2}/\d{2,4}$")),
    ("zipcode_us", re.compile(r"^\d{5}(-\d{4})?$")),
    ("icd_code", re.compile(r"^[A-Z]\d{2}(\.\d{1,4})?$")),
    ("uuid", re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.I)),
]

_GEO_KEYWORDS: Set[str] = {
    "city", "state", "country", "region", "province", "county",
    "zip", "zipcode", "zip_code", "postal", "postal_code",
    "latitude", "lat", "longitude", "lon", "lng", "location",
    "address", "geo", "territory", "district", "area", "origin", "destination",
}

# Domain-agnostic concept clusters for semantic similarity across arbitrary CSV schemas.
_CONCEPT_CLUSTERS: List[Tuple[str, Set[str]]] = [
    ("gender", {"sex", "gender", "male", "female", "man", "woman", "men", "women"}),
    ("country_team", {"country", "nation", "nationality", "team", "squad", "citizenship", "state"}),
    ("city_location", {"city", "town", "municipality", "metro", "venue", "location", "origin", "destination"}),
    ("athlete_person", {"name", "athlete", "player", "participant", "person", "member", "customer", "client", "patient", "user", "employee", "staff"}),
    ("sport_discipline", {"sport", "discipline", "athletics", "game", "activity"}),
    ("event_competition", {"event", "competition", "match", "race", "category", "division", "program"}),
    ("season_term", {"season", "quarter", "term", "semester", "edition"}),
    ("medal_award", {"medal", "award", "trophy", "prize", "podium", "win", "won", "medalist", "medalists"}),
    ("time_year", {"year", "yr", "annual", "edition", "decade", "period"}),
    ("time_date", {"date", "datetime", "timestamp", "day", "month", "week", "admission", "dispatch", "orderdate"}),
    ("money_revenue", {"revenue", "sales", "income", "turnover", "receipts", "proceeds", "earnings"}),
    ("money_profit", {"profit", "margin", "net", "gain", "surplus"}),
    ("money_cost", {"cost", "expense", "expenditure", "spend", "spending", "price", "fee", "charge", "tariff", "freight", "treatment"}),
    ("economy_gdp", {"gdp", "per capita", "economic", "debt", "tax", "military", "yield", "cereal", "agriculture"}),
    ("age_demog", {"age", "old", "young", "years old"}),
    ("height_size", {"height", "tall", "stature", "cm"}),
    ("weight_mass", {"weight", "heavy", "mass", "kg", "lbs"}),
    ("temperature", {"temp", "temperature", "avg_temp", "celsius", "fahrenheit", "climate", "weather"}),
    ("quantity_units", {"quantity", "qty", "units", "volume", "pieces", "items", "count"}),
    ("duration_time", {"length", "stay", "duration", "transit", "days", "hours", "minutes", "delay"}),
    ("status_outcome", {"status", "state", "outcome", "readmitted", "delivered", "completed", "cancelled", "pending", "result", "host"}),
    ("department_unit", {"department", "dept", "division", "unit", "ward", "category", "segment", "type"}),
    ("carrier_vendor", {"carrier", "vendor", "supplier", "provider", "shipper", "brand", "company"}),
    ("diagnosis_code", {"diagnosis", "condition", "disease", "icd", "icd10", "symptom"}),
    ("product_item", {"product", "item", "sku", "goods", "merchandise", "model"}),
]

# Pre-build fast reverse token -> cluster labels index.
_TOKEN_TO_CONCEPTS: Dict[str, Set[str]] = {}
for _cid, _words in _CONCEPT_CLUSTERS:
    for _w in _words:
        _TOKEN_TO_CONCEPTS.setdefault(_w, set()).add(_cid)

# Semantic synonyms keyed by exact column token or column name.
_SEMANTIC_SYNONYMS: Dict[str, List[str]] = {
    "sex": ["gender", "sex"],
    "gender": ["sex", "gender"],
    "team": ["country", "nation", "nationality", "club", "squad", "team"],
    "country": ["nation", "countries", "country"],
    "host_country": ["host country", "host nation"],
    "host_city": ["host city", "venue city"],
    "city": ["town", "cities", "municipality", "city"],
    "sport": ["sports", "discipline", "game", "sport"],
    "event": ["events", "competition", "match", "race", "event"],
    "season": ["season", "olympic season"],
    "medal": ["medal", "medals", "award", "podium", "trophy"],
    "medal_binary": ["medal", "medals", "won medal", "medalist", "medalists", "podium finish"],
    "year": ["year", "years", "yr", "annual", "edition"],
    "age": ["age", "old", "years old"],
    "height": ["height", "tall", "stature"],
    "weight": ["weight", "heavy", "mass", "kg"],
    "avg_temp": ["temperature", "temp", "avg temp", "climate"],
    "gdp_per_capita_constant_lcu_value": ["gdp", "gdp per capita", "economic output"],
    "cereal_yield_kg_per_hectare_value": ["cereal yield", "crop yield"],
    "military_expenditure_current_lcu_value": ["military expenditure", "defense spending", "military"],
    "tax_revenue_current_lcu_value": ["tax revenue", "tax", "taxes"],
    "expense_current_lcu_value": ["government expense", "expense", "spending"],
    "central_government_debt_total_current_lcu_value": ["debt", "government debt", "national debt"],
    "representing_host": ["host athlete", "home athlete", "representing host"],
    "revenue": ["sales", "income", "turnover", "revenue"],
    "profit": ["margin", "earnings", "net profit", "profit"],
    "units": ["quantity", "qty", "volume", "units"],
    "treatment_cost": ["cost", "medical cost", "treatment cost", "bill", "expense"],
    "length_of_stay": ["stay", "duration", "days", "length of stay"],
    "diagnosis_code": ["diagnosis", "condition", "icd", "disease"],
    "freight_cost": ["freight", "shipping cost", "cost"],
    "transit_days": ["transit", "delivery time", "days", "duration"],
    "delivery_status": ["status", "delivery", "outcome"],
}

# Country / demographic value aliases anchored to canonical stored values.
# Guarded by optional column-name predicate so "gold": "1" NEVER pollutes unrelated 0/1 flags.
_SCOPED_VALUE_SYNONYMS: List[Tuple[str, str, Optional[Tuple[str, ...]]]] = [
    # Demographic sex
    ("male", "M", ("sex", "gender")),
    ("males", "M", ("sex", "gender")),
    ("men", "M", ("sex", "gender")),
    ("man", "M", ("sex", "gender")),
    ("boy", "M", ("sex", "gender")),
    ("boys", "M", ("sex", "gender")),
    ("female", "F", ("sex", "gender")),
    ("females", "F", ("sex", "gender")),
    ("women", "F", ("sex", "gender")),
    ("woman", "F", ("sex", "gender")),
    ("girl", "F", ("sex", "gender")),
    ("girls", "F", ("sex", "gender")),
    # Season aliases
    ("summer olympics", "Summer", ("season",)),
    ("winter olympics", "Winter", ("season",)),
    # Medal codes — strictly scoped to medal columns!
    ("gold", "1", ("medal",)),
    ("gold medal", "1", ("medal",)),
    ("gold medals", "1", ("medal",)),
    ("gold medalist", "1", ("medal",)),
    ("gold medalists", "1", ("medal",)),
    ("silver", "2", ("medal",)),
    ("silver medal", "2", ("medal",)),
    ("silver medals", "2", ("medal",)),
    ("bronze", "3", ("medal",)),
    ("bronze medal", "3", ("medal",)),
    ("bronze medals", "3", ("medal",)),
    # Common country abbreviations -> canonical country names
    ("usa", "United States", None),
    ("u.s.", "United States", None),
    ("u.s.a.", "United States", None),
    ("america", "United States", None),
    ("us", "United States", None),
    ("uk", "United Kingdom", None),
    ("britain", "Great Britain", None),
    ("england", "Great Britain", None),
    ("russia", "Russian Federation", None),
    ("south korea", "South Korea", None),
    ("korea", "South Korea", None),
]

_STOPWORDS: Set[str] = {
    "a", "an", "the", "of", "in", "on", "at", "by", "per", "for", "from", "to",
    "and", "or", "with", "is", "are", "was", "were", "be", "been", "being",
    "what", "which", "who", "whom", "where", "when", "why", "how",
    "many", "much", "show", "me", "give", "tell", "list", "find", "get",
    "did", "do", "does", "has", "have", "had", "there", "please", "all",
    "this", "that", "these", "those", "than", "vs", "versus",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _stem(word: str) -> str:
    """Lightweight English singularization/stemming for column & query alignment."""
    w = word.lower().strip()
    if len(w) <= 3:
        return w
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith("ses") or w.endswith("ches") or w.endswith("shes") or w.endswith("xes"):
        return w[:-2]
    if w.endswith("s") and not w.endswith("ss") and not w.endswith("us"):
        return w[:-1]
    if w.endswith("ing") and len(w) > 5:
        return w[:-3]
    return w


def _featurize_text(text: str) -> Dict[str, float]:
    """Convert text into weighted word + stem + concept + char-3gram sparse vector."""
    feats: Dict[str, float] = {}
    cleaned = re.sub(r"[_/\-]+", " ", text.lower())
    words = [w for w in re.findall(r"[a-z0-9]+", cleaned) if w not in _STOPWORDS]

    for w in words:
        feats[f"tok:{w}"] = feats.get(f"tok:{w}", 0.0) + 1.5
        s = _stem(w)
        if s != w:
            feats[f"tok:{s}"] = feats.get(f"tok:{s}", 0.0) + 1.2

        # Add concept cluster projections for true synonym generalization
        for check in (w, s):
            for cid in _TOKEN_TO_CONCEPTS.get(check, ()):
                c_key = f"cpt:{cid}"
                feats[c_key] = feats.get(c_key, 0.0) + 1.8

        # Character 3-grams for partial/morphological resilience
        if len(w) >= 3:
            for i in range(len(w) - 2):
                g = f"c3:{w[i:i+3]}"
                feats[g] = feats.get(g, 0.0) + 0.35

    return feats


def _detect_patterns(series: pd.Series) -> List[str]:
    """Detect regex-based value patterns from a sample of string values."""
    sample = series.dropna().astype(str).head(50)
    if sample.empty:
        return []

    detected: List[str] = []
    for label, regex in _PATTERN_REGEXES:
        match_ratio = sample.apply(lambda v: bool(regex.match(v))).mean()
        if match_ratio >= 0.6:
            detected.append(label)
    return detected


def _is_likely_geo(col_name: str) -> bool:
    """Heuristic check for geographic columns based on column name tokens."""
    normalised = col_name.lower().replace("_", " ").split()
    return any(kw in normalised or kw == col_name.lower() for kw in _GEO_KEYWORDS)


def _is_year_column(col_name: str, series: pd.Series) -> bool:
    """Return True if column represents calendar/edition years rather than additive quantities."""
    lower = col_name.lower()
    if not any(tok in lower.replace("_", " ").split() for tok in ("year", "yr", "fiscal_year")):
        return False
    s = pd.to_numeric(series.dropna(), errors="coerce").dropna()
    if s.empty:
        return False
    return float(s.min()) >= 1800 and float(s.max()) <= 2150


def _generate_aliases(col_name: str) -> Set[str]:
    """Generate normalized lowercase aliases for a column name."""
    aliases: Set[str] = set()
    lower = col_name.lower()
    aliases.add(lower)
    aliases.add(lower.replace("_", "").replace("-", ""))
    space_sep = lower.replace("_", " ").replace("-", " ")
    aliases.add(space_sep)

    camel_parts = re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z]|$)|\d+", col_name)
    if camel_parts:
        aliases.add(" ".join(p.lower() for p in camel_parts))
        for part in camel_parts:
            if len(part) > 2:
                pl = part.lower()
                aliases.add(pl)
                aliases.add(_stem(pl))

    for token in lower.split("_"):
        if len(token) > 2:
            aliases.add(token)
            aliases.add(_stem(token))

    return aliases


def _infer_semantic_role(
    col_name: str,
    dtype_class: str,
    cardinality: int,
    row_count: int,
    is_year: bool = False,
) -> str:
    """Infer a column's analytical role (measure, dimension, date_axis, geo, flag, identifier, label)."""
    lower = col_name.lower()
    if is_year or dtype_class == "date":
        return "date_axis"
    if dtype_class == "geo":
        return "geo"

    if dtype_class == "numeric":
        if cardinality <= 5 and not any(
            kw in lower for kw in ("amount", "revenue", "price", "cost", "total", "qty", "profit", "sales")
        ):
            return "flag"
        return "measure"

    if any(tok in lower.split("_") for tok in ("id", "key", "uuid", "identifier")) or lower.endswith("_id"):
        return "identifier"
    if cardinality <= 2:
        return "flag"
    if cardinality / max(row_count, 1) > 0.35 and cardinality > 100:
        return "label"
    return "dimension"


# ---------------------------------------------------------------------------
# Main Profiler
# ---------------------------------------------------------------------------


class SchemaProfiler:
    """Analyzes DataFrame schemas and builds semantic vector indices for NL QA."""

    def analyze_schema(self, df: pd.DataFrame) -> SchemaContext:
        """Profile all columns in *df* and construct the shared ``SchemaContext``."""
        if df.empty or len(df.columns) == 0:
            raise ValueError("Cannot analyse schema of an empty DataFrame.")

        ctx = SchemaContext()
        ctx.row_count = len(df)
        ctx.column_names = list(df.columns)

        for col in df.columns:
            series = df[col]
            dtype_str = str(series.dtype)
            ctx.column_types[col] = dtype_str

            null_frac = float(series.isna().mean())
            ctx.null_fractions[col] = round(null_frac, 4)

            non_null = series.dropna()
            if pd.api.types.is_float_dtype(series):
                non_null = series.replace([np.inf, -np.inf], np.nan).dropna()
            ctx.sample_values[col] = non_null.drop_duplicates().head(10).tolist()
            card = int(series.nunique())
            ctx.cardinalities[col] = card

            if pd.api.types.is_datetime64_any_dtype(series):
                ctx.date_columns.append(col)
                if non_null.shape[0] > 0:
                    ctx.date_ranges[col] = (str(non_null.min()), str(non_null.max()))

            elif pd.api.types.is_numeric_dtype(series):
                col_tokens = set(col.lower().replace("-", "_").split("_"))
                measure_hints = {
                    "amount", "price", "revenue", "total", "qty", "quantity", "cost",
                    "profit", "sales", "units", "unit", "days", "day", "stay", "length",
                    "transit", "weight", "height", "age", "score", "rating", "temp", "hours",
                }
                is_numeric_measure_name = bool(col_tokens & measure_hints) or any(
                    h in col.lower() for h in ("amount", "price", "revenue", "total", "cost", "profit", "sales")
                )
                is_discrete_code = (
                    card <= 2
                    or (
                        card <= 4
                        and not non_null.empty
                        and pd.api.types.is_integer_dtype(series)
                        and float(non_null.min()) == 0.0
                        and float(non_null.max()) <= 5.0
                    )
                )

                if _is_year_column(col, series):
                    ctx.year_columns.append(col)
                    ctx.numeric_columns.append(col)
                    if non_null.shape[0] > 0:
                        ctx.value_ranges[col] = (float(non_null.min()), float(non_null.max()))
                elif is_discrete_code and not is_numeric_measure_name:
                    ctx.binary_columns.append(col)
                    ctx.categorical_columns.append(col)
                else:
                    ctx.numeric_columns.append(col)
                    if non_null.shape[0] > 0:
                        ctx.value_ranges[col] = (float(non_null.min()), float(non_null.max()))

            elif _is_likely_geo(col):
                ctx.geo_columns.append(col)

            else:
                if (pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)) and non_null.shape[0] > 0:
                    sample_str = non_null.head(20).astype(str)
                    # Only treat as date if values contain date separators or col name suggests date
                    col_has_date_hint = any(
                        kw in col.lower() for kw in ("date", "time", "timestamp", "day", "month", "created", "updated")
                    )
                    looks_like_date_str = sample_str.str.contains(r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}|^\d{1,2}[-/]\d{1,2}[-/]\d{2,4}", regex=True).mean() >= 0.7
                    if col_has_date_hint or looks_like_date_str:
                        try:
                            parsed = pd.to_datetime(sample_str, errors="raise", format="mixed")
                            if len(parsed) > 0:
                                full_parsed = pd.to_datetime(non_null, errors="coerce").dropna()
                                if len(full_parsed) / max(len(non_null), 1) >= 0.7:
                                    ctx.date_columns.append(col)
                                    ctx.date_ranges[col] = (str(full_parsed.min()), str(full_parsed.max()))
                                    continue
                        except Exception:
                            pass

                ctx.categorical_columns.append(col)

            if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
                patterns = _detect_patterns(series)
                if patterns:
                    ctx.detected_patterns[col] = patterns

        # Build bounded value -> column reverse index across BOTH categorical and geo columns
        # Skip high-cardinality identifier/person-name columns (card > 1000 or name/id with >200 uniques)
        indexable_cols = list(dict.fromkeys(ctx.categorical_columns + ctx.geo_columns))
        for col in indexable_cols:
            card = ctx.cardinalities.get(col, 0)
            col_lower = col.lower()
            is_id_or_name = (
                col_lower in ("name", "full_name", "athlete_name", "customer_name", "patient_name")
                or col_lower.endswith("_id")
                or col_lower == "id"
            )
            if card > 1000 or (is_id_or_name and card > 100):
                continue

            series = df[col]
            is_num_series = pd.api.types.is_numeric_dtype(series)
            unique_vals = series.dropna().unique()

            # Build normalized string -> canonical original value mapping for this column
            canonical_lookup: Dict[str, Any] = {}
            for raw_val in unique_vals:
                if is_num_series and isinstance(raw_val, (int, float, np.integer, np.floating)):
                    # Store integer form if clean integer (e.g. 1.0 -> "1")
                    canonical_val = int(raw_val) if float(raw_val).is_integer() else float(raw_val)
                    sv = str(canonical_val).strip().lower()
                else:
                    canonical_val = raw_val
                    sv = str(raw_val).strip().lower()

                if not sv:
                    continue

                canonical_lookup[sv] = canonical_val
                ctx.value_canonical_map[(col, sv)] = canonical_val

                # Do NOT overwrite categorical dimension values with geo values or binary 0/1 numbers
                if not is_num_series and len(sv) >= 1:
                    ctx.value_to_column_map.setdefault(sv, col)
                    ctx.value_canonical_map[(col, sv)] = canonical_val

            # Inject strictly scoped value synonyms ONLY when canonical value exists in THIS column
            for syn, target_val, col_guard in _SCOPED_VALUE_SYNONYMS:
                if col_guard is not None:
                    if not any(g in col_lower for g in col_guard):
                        continue
                target_lower = target_val.lower()
                if target_lower in canonical_lookup:
                    syn_lower = syn.lower()
                    ctx.value_to_column_map.setdefault(syn_lower, col)
                    ctx.value_canonical_map[(col, syn_lower)] = canonical_lookup[target_lower]

        # Pre-sort value keys once at upload time (longest phrase first)
        ctx.sorted_value_keys = sorted(
            ctx.value_to_column_map.keys(), key=len, reverse=True
        )

        # Build per-column semantic synonyms
        for col in ctx.column_names:
            col_lower = col.lower()
            synonyms: Set[str] = set()
            if col_lower in _SEMANTIC_SYNONYMS:
                synonyms.update(_SEMANTIC_SYNONYMS[col_lower])
            for token in col_lower.split("_"):
                if len(token) > 2 and token in _SEMANTIC_SYNONYMS:
                    synonyms.update(_SEMANTIC_SYNONYMS[token])
            if synonyms:
                ctx.semantic_column_synonyms[col] = synonyms

        return ctx

    def build_semantic_profile(self, schema_context: SchemaContext) -> SemanticProfile:
        """Build semantic embeddings, aliases, vocab, and normalization metadata."""
        profile = SemanticProfile()

        fingerprint_src = "|".join(
            f"{c}:{schema_context.column_types.get(c, '?')}"
            for c in schema_context.column_names
        )
        profile.schema_fingerprint = hashlib.sha256(fingerprint_src.encode()).hexdigest()

        # Column aliases, roles, and rich text representation for vector embeddings
        col_feature_dicts: List[Dict[str, float]] = []
        ordered_cols: List[str] = []

        for col in schema_context.column_names:
            if col in schema_context.numeric_columns:
                dtype_class = "numeric"
            elif col in schema_context.date_columns:
                dtype_class = "date"
            elif col in schema_context.geo_columns:
                dtype_class = "geo"
            else:
                dtype_class = "categorical"

            is_year = col in schema_context.year_columns
            role = _infer_semantic_role(
                col,
                dtype_class,
                schema_context.cardinalities.get(col, 0),
                schema_context.row_count,
                is_year=is_year,
            )
            aliases = _generate_aliases(col)
            for syn in schema_context.semantic_column_synonyms.get(col, set()):
                aliases.add(syn.lower())

            profile.column_embeddings[col] = {
                "aliases": aliases,
                "role": role,
                "dtype_class": dtype_class,
                "is_year": is_year,
            }

            # Build semantic text bag for this column: name + aliases + sample low-card values
            text_parts = [col.replace("_", " ")] + list(aliases)
            if col in schema_context.categorical_columns and schema_context.cardinalities.get(col, 0) <= 50:
                text_parts.extend(str(v) for v in schema_context.sample_values.get(col, []))
            col_feats = _featurize_text(" ".join(text_parts))
            col_feature_dicts.append(col_feats)
            ordered_cols.append(col)

        # Build L2-normalized dense NumPy matrix for fast cosine similarity at query time
        vocab: Dict[str, int] = {}
        for fdict in col_feature_dicts:
            for feat in fdict:
                if feat not in vocab:
                    vocab[feat] = len(vocab)

        if ordered_cols and vocab:
            mat = np.zeros((len(ordered_cols), len(vocab)), dtype=np.float32)
            for row_i, fdict in enumerate(col_feature_dicts):
                for feat, val in fdict.items():
                    mat[row_i, vocab[feat]] = val
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            mat /= norms
            profile.vocab_index = vocab
            profile.column_matrix = mat
            profile.ordered_columns = ordered_cols

        # Domain vocabulary
        vocab_words: Set[str] = set()
        for col in schema_context.column_names:
            for alias in profile.column_embeddings[col]["aliases"]:
                vocab_words.update(alias.split())
            if col in schema_context.categorical_columns:
                for val in schema_context.sample_values.get(col, []):
                    for token in str(val).lower().split():
                        if len(token) > 1:
                            vocab_words.add(token)
        profile.domain_vocabulary = vocab_words

        # Numeric normalization params
        for col in schema_context.numeric_columns:
            rng = schema_context.value_ranges.get(col)
            if rng is not None:
                col_min, col_max = rng
                approx_mean = (col_min + col_max) / 2.0
                approx_std = (col_max - col_min) / 4.0 if col_max != col_min else 1.0
                profile.normalization_params[col] = {
                    "min": col_min,
                    "max": col_max,
                    "mean": round(approx_mean, 4),
                    "std": round(approx_std, 4),
                }

        profile.query_templates = self._build_query_templates(schema_context, profile)
        return profile

    @staticmethod
    def score_text_against_columns(
        text: str,
        profile: SemanticProfile,
        min_score: float = 0.25,
    ) -> List[Tuple[str, float]]:
        """Rank columns by cosine similarity to a natural-language phrase."""
        if profile.column_matrix is None or not profile.vocab_index or not profile.ordered_columns:
            return []

        feats = _featurize_text(text)
        if not feats:
            return []

        q_vec = np.zeros((len(profile.vocab_index),), dtype=np.float32)
        for feat, val in feats.items():
            idx = profile.vocab_index.get(feat)
            if idx is not None:
                q_vec[idx] = val

        norm = float(np.linalg.norm(q_vec))
        if norm == 0.0:
            return []
        q_vec /= norm

        sims = profile.column_matrix @ q_vec
        scored = [
            (profile.ordered_columns[i], float(sims[i]))
            for i in range(len(profile.ordered_columns))
            if float(sims[i]) >= min_score
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored

    @staticmethod
    def _build_query_templates(
        ctx: SchemaContext,
        profile: SemanticProfile,
    ) -> List[Dict[str, Any]]:
        """Generate representative analytical templates for this schema."""
        templates: List[Dict[str, Any]] = []
        measures = [c for c, emb in profile.column_embeddings.items() if emb["role"] == "measure"]
        dimensions = [c for c, emb in profile.column_embeddings.items() if emb["role"] == "dimension"]
        date_axes = [c for c, emb in profile.column_embeddings.items() if emb["role"] == "date_axis"]

        for m in measures[:4]:
            templates.append({"pattern": f"average {m}", "operation": "aggregation", "slots": {"agg_col": m, "agg_fn": "mean"}})
            for d in dimensions[:4]:
                templates.append({
                    "pattern": f"average {m} by {d}",
                    "operation": "aggregation",
                    "slots": {"agg_col": m, "agg_fn": "mean", "group_by": [d]},
                })
        for date_col in date_axes[:2]:
            for m in measures[:3]:
                templates.append({
                    "pattern": f"{m} over {date_col}",
                    "operation": "trend",
                    "slots": {"agg_col": m, "date_col": date_col, "agg_fn": "mean"},
                })
        return templates
