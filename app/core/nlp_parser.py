"""Natural Language -> Structured JSON Query Plan Parser.

Converts free-form English questions into validated :class:`QueryPlan` objects
executed deterministically by the whitelisted Pandas engine.

Uses ``SchemaProfiler`` / ``SemanticProfile`` built at dataset upload:
1. Bounded categorical/geo value-to-column resolution (extracting filters for
   single-value mentions like "from India" / "in 2012" / "gold medalists" vs
   group-by for multi-value contrasts like "male and female").
2. Multi-signal semantic column matching (exact aliases, NumPy TF-IDF + concept
   cluster cosine similarity, stemmed tokens, bounded fuzzy matching).
3. Superlative, ranking, trend, distribution, and correlation intent inference.
4. Post-match type validation (skipping year/identifier columns for SUM/MEAN).
"""

from __future__ import annotations

import difflib
import os
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from app.core.page1_baseline_eda import _is_additive_metric
from app.core.schema_profiler import SchemaContext, SchemaProfiler, SemanticProfile, _STOPWORDS, _stem
from app.schemas.json_plan_schema import (
    AggregationSpec,
    FilterCondition,
    FilterOp,
    OperationType,
    QueryPlan,
    SortSpec,
)


# ---------------------------------------------------------------------------
# Keyword & intent vocabularies
# ---------------------------------------------------------------------------

_AGG_KEYWORDS: Dict[str, str] = {
    "total": "sum",
    "sum": "sum",
    "add up": "sum",
    "combined": "sum",
    "overall": "sum",
    "aggregate": "sum",
    "average": "mean",
    "mean": "mean",
    "avg": "mean",
    "count": "count",
    "how many": "count",
    "number of": "count",
    "quantity of": "count",
    "unique": "distinct_count",
    "unique count": "distinct_count",
    "distinct": "distinct_count",
    "distinct count": "distinct_count",
    "different": "distinct_count",
    "minimum": "min",
    "lowest": "min",
    "smallest": "min",
    "min": "min",
    "least": "min",
    "fewest": "count",
    "maximum": "max",
    "highest": "max",
    "largest": "max",
    "max": "max",
    "greatest": "max",
    "standard deviation": "std",
    "std": "std",
    "stdev": "std",
    "volatility": "std",
    "variance": "std",
}

_INTENT_KEYWORDS: Dict[str, List[str]] = {
    "trend": [
        "trend", "over time", "over year", "over years", "by year", "by month",
        "monthly", "yearly", "weekly", "daily", "growth", "change over",
        "evolution", "progression", "timeline", "time series", "across years",
        "month over month", "year over year",
    ],
    "correlation": [
        "correlation", "correlated", "relationship", "associated", "relate",
        "co-relation", "dependency", "scatter",
    ],
    "distribution": [
        "distribution", "spread", "histogram", "frequency", "dispersion",
        "breakdown of values",
    ],
    "comparison": [
        "compare", "vs", "versus", "difference", "between", "against",
        "comparison", "contrasting",
    ],
    "proportion": [
        "proportion", "share", "percentage", "percent of", "fraction",
        "pie", "donut", "composition", "makeup", "breakdown by",
    ],
}

_GROUP_BY_SIGNALS: List[str] = [
    "broken down by", "segmented by", "categorized by", "grouped by",
    "for each", "across", "over", "per", "by",
]

_SORT_TOP_RE = re.compile(r"(?:top|first|best)\s+(\d+)", re.I)
_SORT_BOTTOM_RE = re.compile(r"(?:bottom|last|worst)\s+(\d+)", re.I)
_LIMIT_RE = re.compile(r"(?:limit|show|display)\s+(\d+)", re.I)

_TIME_INTEL_KEYWORDS: Dict[str, str] = {
    "year to date": "TOTALYTD",
    "ytd": "TOTALYTD",
    "year-to-date": "TOTALYTD",
    "cumulative this year": "TOTALYTD",
    "previous month": "PREVIOUSMONTH",
    "last month": "PREVIOUSMONTH",
    "prior month": "PREVIOUSMONTH",
}

# Hints for whether "most <X>" or "which <dim>" asks for a count ranking vs MAX metric
_COUNT_RANK_RE = re.compile(
    r"\b(?:most|highest\s+number\s+of|largest\s+number\s+of|fewest|least)\s+([a-z][a-z_]*)",
    re.I,
)
_WHICH_WHO_RE = re.compile(r"^\s*(?:which|who)\b|\b(?:which|what)\s+(country|countries|nation|team|sport|sports|product|category|region|department|carrier|city|athlete|person)\b", re.I)

_EXTREMUM_AGG_KEYS: frozenset[str] = frozenset({
    "minimum", "lowest", "smallest", "min", "least",
    "fewest", "maximum", "highest", "largest", "max", "greatest",
})
_SUPERLATIVE_DESC_RE = re.compile(r"\b(?:highest|most|largest|greatest|maximum|max|top|best)\b", re.I)
_SUPERLATIVE_ASC_RE = re.compile(r"\b(?:lowest|smallest|least|fewest|minimum|min|bottom|worst)\b", re.I)

# Keywords that belong to query syntax rather than column names
_RESERVED_QUERY_WORDS: Set[str] = (
    _STOPWORDS
    | set(_AGG_KEYWORDS.keys())
    | {"top", "bottom", "highest", "lowest", "most", "best", "worst", "first", "last",
       "trend", "distribution", "correlation", "compare", "comparison", "average", "total",
       "sum", "mean", "count", "number", "percentage", "share", "over", "across", "time",
       "records", "rows", "entries", "values", "data", "greater", "less", "above", "below",
       "under", "before", "after", "since", "between", "where", "only", "just", "equals"}
)


def _norm_token(word: str) -> str:
    return _stem(word.lower().strip())


# ---------------------------------------------------------------------------
# NL Query Parser
# ---------------------------------------------------------------------------


class NLQueryParser:
    """Natural-language -> Structured Query Plan parser backed by SchemaProfiler."""

    def __init__(self, semantic_profile: SemanticProfile) -> None:
        self._profile = semantic_profile
        self._alias_map: Dict[str, str] = {}
        for col, emb in semantic_profile.column_embeddings.items():
            for alias in emb.get("aliases", set()):
                al = alias.lower().strip()
                if al:
                    self._alias_map.setdefault(al, col)
            self._alias_map[col.lower()] = col
            self._alias_map[col.lower().replace("_", " ")] = col
        # Pre-sort aliases longest first for greedy phrase matching
        self._sorted_aliases: List[str] = sorted(self._alias_map.keys(), key=len, reverse=True)

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def parse(self, query: str, schema_context: SchemaContext) -> QueryPlan:
        """Convert an English analytical question into a validated ``QueryPlan``."""
        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        q = query.strip()
        q_lower = q.lower()

        # 1. Time intelligence & explicit sort/limit
        time_intel = self._detect_time_intelligence(q_lower)
        sort_desc, limit = self._detect_sort_limit(q_lower)

        # 2. Extract entity/categorical values mentioned in the query
        matched_values_by_col, consumed_value_spans = self._extract_value_mentions(q, q_lower, schema_context)

        # 3. Detect explicit numeric / year / quoted / where filters
        filters = self._detect_filters(q, q_lower, schema_context, matched_values_by_col)

        # 4. Resolve column names mentioned explicitly or semantically
        resolved_columns = self._resolve_columns(q_lower, schema_context, matched_values_by_col, consumed_value_spans)

        # 5. Special handling: superlative ranking ("which country has the most gold medals?", "which category has the highest total revenue?")
        is_ranking_question = self._is_ranking_question(q_lower, sort_desc)
        has_explicit_agg_op = any(
            (re.search(rf"\b{re.escape(k)}\b", q_lower) if " " not in k else k in q_lower)
            for k in _AGG_KEYWORDS
            if k not in _EXTREMUM_AGG_KEYS
        )
        count_rank_match = _COUNT_RANK_RE.search(q_lower)
        is_most_count_query = False
        if count_rank_match and not has_explicit_agg_op:
            noun = _norm_token(count_rank_match.group(1))
            # Check if noun refers to a countable event/item/person rather than numeric stat ("highest score")
            num_norm_tokens = {_norm_token(t) for c in schema_context.numeric_columns for t in c.lower().split("_")}
            if noun not in num_norm_tokens or noun in ("medal", "win", "point"):
                is_most_count_query = True
            else:
                if any(w in noun for w in ("athlete", "player", "order", "record", "shipment", "patient", "event", "medal", "game", "item")):
                    is_most_count_query = True

        if is_ranking_question:
            if sort_desc is None:
                if _SUPERLATIVE_DESC_RE.search(q_lower):
                    sort_desc = True
                elif _SUPERLATIVE_ASC_RE.search(q_lower):
                    sort_desc = False
            if limit is None and (count_rank_match or sort_desc is not None):
                limit = 10  # Readable ranked chart showing Top 10 with #1 first

        # 6. Detect aggregation function (disambiguating "most" / "won")
        agg_fn = self._detect_aggregation(q_lower, schema_context, is_most_count_query)

        # 7. Detect group-by dimensions (explicit "by/per/over" + multi-value implicit groups + ranking "which <dim>/who")
        group_by = self._detect_group_by(
            q_lower, schema_context, resolved_columns, matched_values_by_col, is_ranking_question, filters
        )

        # Avoid grouping by a column that is already filtered by an equality condition
        filtered_eq_cols = {f.col for f in filters if f.op == FilterOp.EQ}
        group_by = [g for g in group_by if g not in filtered_eq_cols]

        # 8. Medal win semantics safeguard:
        # When user asks "how many medals did USA win?" / "who won the most medals?"
        # without specifying gold/silver/bronze, filter to actual medal winners (Medal_Binary == 1 or Medal > 0)
        if self._mentions_generic_medals_won(q_lower, filters):
            if "Medal_Binary" in schema_context.binary_columns:
                if "Medal_Binary" not in filtered_eq_cols:
                    filters.append(FilterCondition(col="Medal_Binary", op=FilterOp.EQ, value=1))
                    filtered_eq_cols.add("Medal_Binary")
            elif "Medal" in schema_context.column_names and "Medal" not in filtered_eq_cols:
                filters.append(FilterCondition(col="Medal", op=FilterOp.GT, value=0))

        # 9. Determine aggregation column
        agg_col = self._pick_agg_column(
            q_lower, resolved_columns, schema_context, agg_fn, group_by, filters
        )

        # 10. Classify intent
        intent = self._classify_intent(q_lower, agg_fn, group_by, schema_context)

        # Trend auto-inference ("trend of athlete age over year")
        if intent == "trend":
            if not agg_fn:
                target_metric = self._pick_agg_column(
                    q_lower, resolved_columns, schema_context, "sum", group_by, filters
                )
                if target_metric:
                    agg_fn = "mean" if not _is_additive_metric(target_metric) else "sum"
                    agg_col = target_metric
            # Ensure a time axis (DATE first, then Year) is in group_by
            time_cols = schema_context.date_columns + schema_context.year_columns
            if time_cols and not any(g in time_cols for g in group_by):
                group_by = [time_cols[0]] + group_by
                if agg_col in group_by:
                    agg_col = self._pick_agg_column(
                        q_lower, resolved_columns, schema_context, agg_fn, group_by, filters
                    )

        # Comparison auto-inference ("compare male and female participation by season")
        if intent == "comparison" and not agg_fn:
            # Check if a continuous numeric measure was explicitly mentioned
            explicit_num = [c for c in resolved_columns if c in schema_context.numeric_columns and c not in schema_context.year_columns and c not in group_by]
            if explicit_num:
                agg_col = explicit_num[0]
                agg_fn = "mean" if not _is_additive_metric(agg_col) else "sum"
            elif group_by:
                agg_fn = "count"
                agg_col = group_by[0]

        # Distribution auto-inference ("what is the distribution of age?")
        if intent == "distribution" and not agg_fn:
            agg_fn = "count"
            agg_col = self._pick_agg_column(q_lower, resolved_columns, schema_context, agg_fn, group_by, filters)

        # Explicit ranking ("top N <dim> by <metric>" or "highest/lowest <dim>")
        if sort_desc is not None and not agg_fn and group_by:
            metric = next(
                (c for c in resolved_columns if c in schema_context.numeric_columns and c not in schema_context.year_columns and c not in group_by),
                None,
            )
            if metric:
                agg_col = metric
                agg_fn = "mean" if not _is_additive_metric(metric) else "sum"
            else:
                agg_fn = "count"
                agg_col = group_by[0]

        # Infer descending/ascending order when a grouped query uses superlative wording
        if sort_desc is None and (group_by or is_ranking_question):
            if _SUPERLATIVE_DESC_RE.search(q_lower):
                sort_desc = True
            elif _SUPERLATIVE_ASC_RE.search(q_lower):
                sort_desc = False

        # 11. Build sort spec (use agg_col so QueryPlan validates against source schema columns;
        #     executor sorts on computed aggregate column e.g. 'Count' when agg_col == group_by)
        sort_spec: Optional[SortSpec] = None
        if sort_desc is not None:
            if agg_col:
                sort_spec = SortSpec(by=agg_col, desc=sort_desc)
            else:
                num_cand = next((c for c in resolved_columns if c in schema_context.numeric_columns), None)
                if num_cand:
                    sort_spec = SortSpec(by=num_cand, desc=sort_desc)

        # 12. Validate that the query was actually understood (fail loudly on complete gibberish)
        if not resolved_columns and not filters and not agg_fn and not group_by and not sort_spec and intent == "raw_table":
            cols_preview = ", ".join(schema_context.column_names[:8])
            raise ValueError(
                f"Could not map '{query}' to dataset columns. Try referencing columns like: {cols_preview}."
            )

        # 13. Determine OperationType
        if agg_fn and agg_col:
            operation = OperationType.AGGREGATION
        elif sort_spec:
            operation = OperationType.SORT
        elif filters:
            operation = OperationType.FILTER
        else:
            operation = OperationType.RAW

        agg_spec = AggregationSpec(col=agg_col, fn=agg_fn) if (agg_fn and agg_col) else None

        if sort_spec and not agg_spec and group_by:
            agg_spec = AggregationSpec(col=sort_spec.by if sort_spec.by != "Count" else group_by[0], fn="count")
            operation = OperationType.AGGREGATION

        return QueryPlan(
            operation=operation,
            filter=filters,
            group_by=group_by,
            agg=agg_spec,
            sort=sort_spec,
            limit=limit,
            time_intelligence=time_intel,
        )

    # ------------------------------------------------------------------ #
    # Value extraction (bounded categorical/geo reverse lookup)
    # ------------------------------------------------------------------ #

    def _extract_value_mentions(
        self, q_raw: str, q_lower: str, ctx: SchemaContext
    ) -> Tuple[Dict[str, List[Tuple[str, Any]]], List[Tuple[int, int]]]:
        """Find categorical/geo values present in query text without false overlaps."""
        matches_by_col: Dict[str, List[Tuple[str, Any]]] = {}
        used_spans: List[Tuple[int, int]] = []
        seen_vals: Set[Tuple[str, str]] = set()

        col_names_lower = {c.lower().replace("_", " ") for c in ctx.column_names} | {c.lower() for c in ctx.column_names}

        keys = ctx.sorted_value_keys or sorted(ctx.value_to_column_map.keys(), key=len, reverse=True)
        for val_key in keys:
            if not val_key:
                continue

            # Guard pronoun "us": only match "us" as United States if UPPERCASE "US" in raw query
            if val_key == "us" and not re.search(r"\bUS\b", q_raw):
                continue

            # Single-character values (e.g. 'm', 'f'): require strict token boundary and
            # avoid matching random articles/abbreviations unless uppercase or standalone
            if len(val_key) == 1:
                m_iter = list(re.finditer(rf"\b{re.escape(val_key)}\b", q_raw))  # case-sensitive for single letters like M / F
                if not m_iter:
                    continue
            else:
                m_iter = list(re.finditer(rf"\b{re.escape(val_key)}\b", q_lower))
                if not m_iter:
                    continue

            # Skip if this phrase literally names a dataset column directly mentioned
            # EXCEPT exact medal phrases like "gold medal" which carry filter value 1
            if val_key in col_names_lower and val_key not in ("gold", "silver", "bronze"):
                continue

            col = ctx.value_to_column_map[val_key]
            for m in m_iter:
                span = m.span()
                if any(not (span[1] <= s[0] or span[0] >= s[1]) for s in used_spans):
                    continue
                used_spans.append(span)
                canonical = ctx.value_canonical_map.get((col, val_key), val_key)
                canon_str = str(canonical).lower()
                if (col, canon_str) not in seen_vals:
                    seen_vals.add((col, canon_str))
                    matches_by_col.setdefault(col, []).append((val_key, canonical))
                break

        return matches_by_col, used_spans

    # ------------------------------------------------------------------ #
    # Column resolution (Aliases + Concept Vectors + Value Hints)
    # ------------------------------------------------------------------ #

    def _resolve_columns(
        self,
        q_lower: str,
        ctx: SchemaContext,
        matched_values_by_col: Dict[str, List[Tuple[str, Any]]],
        value_spans: Optional[List[Tuple[int, int]]] = None,
    ) -> List[str]:
        """Resolve dataset columns mentioned explicitly, semantically, or via values."""
        found: List[str] = []
        found_set: Set[str] = set()

        # Mask out exact matched entity spans (like "united states", "swimming", "india")
        # before fuzzy/semantic matching column names so values don't double-match unrelated columns
        masked_q = q_lower
        if value_spans:
            chars = list(q_lower)
            for start, end in value_spans:
                # Only mask if the span isn't itself a column alias
                sub = q_lower[start:end]
                if sub not in self._alias_map:
                    for i in range(start, min(end, len(chars))):
                        chars[i] = " "
            masked_q = "".join(chars)

        # 1. Exact alias matches (whole-word boundary, longest first)
        # Skip overly ambiguous aliases unless better match absent
        alias_hits: List[Tuple[str, str]] = []
        for alias in self._sorted_aliases:
            if len(alias) < 2:
                continue
            if re.search(rf"\b{re.escape(alias)}\b", masked_q):
                col = self._alias_map[alias]
                alias_hits.append((alias, col))

        # Rank alias hits cleanly: disambiguate "country"/"nation" -> Team vs Host_Country
        has_host_word = bool(re.search(r"\bhosts?|hosted|hosting|venue\b", q_lower))
        for alias, col in alias_hits:
            if col == "Host_Country" and not has_host_word and "Team" in ctx.column_names and alias in ("country", "countries", "nation"):
                col = "Team"
            if col not in found_set:
                found.append(col)
                found_set.add(col)

        # 2. Vector semantic matching over content n-grams & tokens (NLP concept weights)
        content_words = [
            w for w in re.findall(r"\b[a-z][a-z0-9_]{1,}\b", masked_q)
            if w not in _RESERVED_QUERY_WORDS
        ]
        # Build 1-gram and 2-gram candidate phrases from content words
        candidate_phrases: List[str] = []
        for i in range(len(content_words) - 1):
            candidate_phrases.append(f"{content_words[i]} {content_words[i+1]}")
        candidate_phrases.extend(content_words)

        for phrase in candidate_phrases:
            scored = SchemaProfiler.score_text_against_columns(phrase, self._profile, min_score=0.45)
            if scored:
                best_col, best_score = scored[0]
                if best_col == "Host_Country" and not has_host_word and "Team" in ctx.column_names and "country" in phrase:
                    best_col = "Team"
                if best_col not in found_set and best_score >= 0.45:
                    found.append(best_col)
                    found_set.add(best_col)

        # 3. Tight typo tolerance via difflib (only for leftover content tokens >= 4 chars)
        all_col_lower = [c.lower() for c in ctx.column_names]
        for token in content_words:
            if len(token) < 4:
                continue
            matches = difflib.get_close_matches(token, all_col_lower, n=1, cutoff=0.80)
            if matches:
                col = ctx.column_names[all_col_lower.index(matches[0])]
                if col not in found_set:
                    found.append(col)
                    found_set.add(col)

        # 4. Append columns surfaced via value detection
        for col in matched_values_by_col.keys():
            if col not in found_set:
                found.append(col)
                found_set.add(col)

        return found

    def resolve_columns(self, query: str, ctx: SchemaContext) -> List[str]:
        """Resolve dataset columns mentioned explicitly, semantically, or by values."""
        q = query.strip()
        q_lower = q.lower()
        matched_vals, spans = self._extract_value_mentions(q, q_lower, ctx)
        return self._resolve_columns(q_lower, ctx, matched_vals, spans)

    def assess_confidence(self, query: str, plan: QueryPlan, ctx: SchemaContext) -> float:
        """Estimate [0.0, 1.0] parse confidence so empty or complex queries can trigger AI fallback."""
        q = query.strip()
        q_lower = q.lower()
        resolved = self.resolve_columns(q, ctx)

        if plan.operation == OperationType.RAW and not plan.filter and not plan.group_by and not plan.sort:
            is_corr = any(w in q_lower for w in ("correlation", "correlated", "relationship", "scatter"))
            if is_corr and len([c for c in resolved if c in ctx.numeric_columns]) >= 2:
                return 0.9
            return 0.2

        # Complex SQL-like patterns not handled locally benefit from Gemini when configured
        if re.search(r"\b(?:ratio of|divided by|having|excluding|except|not in|neither)\b", q_lower):
            return 0.35

        if not resolved and not plan.filter and not plan.group_by:
            return 0.25

        return 0.85

    def _resolve_columns_from_values(self, q_lower: str, ctx: SchemaContext) -> List[str]:
        """Public helper preserved for unit tests — returns columns matched by data values."""
        matched, _ = self._extract_value_mentions(q_lower, q_lower, ctx)
        return list(matched.keys())

    def _fuzzy_match_column(self, term: str, columns: List[str]) -> Optional[str]:
        """Resolve a short column phrase to the best matching schema column."""
        t = term.lower().strip()
        if not t:
            return None
        if t in self._alias_map and self._alias_map[t] in columns:
            return self._alias_map[t]
        lower_cols = [c.lower() for c in columns]
        if t in lower_cols:
            return columns[lower_cols.index(t)]
        scored = SchemaProfiler.score_text_against_columns(t, self._profile, min_score=0.40)
        if scored and scored[0][0] in columns:
            return scored[0][0]
        matches = difflib.get_close_matches(t, lower_cols, n=1, cutoff=0.72)
        if matches:
            return columns[lower_cols.index(matches[0])]
        return None

    # ------------------------------------------------------------------ #
    # Filter detection
    # ------------------------------------------------------------------ #

    def _detect_filters(
        self,
        q_raw: str,
        q_lower: str,
        ctx: SchemaContext,
        matched_values_by_col: Dict[str, List[Tuple[str, Any]]],
    ) -> List[FilterCondition]:
        """Extract exact filter predicates cleanly without breaking multi-value group-bys."""
        filters: List[FilterCondition] = []
        seen: Set[Tuple[str, str, str]] = set()

        def _add_filter(col: str, op: FilterOp, val: Any) -> None:
            key = (col, op.value, str(val).lower())
            if key not in seen:
                seen.add(key)
                filters.append(FilterCondition(col=col, op=op, value=val))

        # 1. Explicit quoted filter values: where Status is 'Completed'
        quoted_re = re.compile(
            r"(?:where|for|with|only)\s+(\w[\w\s]*?)\s*(?:is|=|==|equals?)\s*['\"](.+?)['\"]",
            re.I,
        )
        for m in quoted_re.finditer(q_raw):
            col = self._fuzzy_match_column(m.group(1), ctx.column_names)
            if col:
                _add_filter(col, FilterOp.EQ, m.group(2).strip())

        # 2. Explicit numeric comparisons: Revenue > 400, Age at least 25
        numeric_ops = [
            (re.compile(r"([a-zA-Z_]\w*)\s*(?:is\s+)?(?:greater than|more than|above|over|>)\s*(-?\d+\.?\d*)", re.I), FilterOp.GT),
            (re.compile(r"([a-zA-Z_]\w*)\s*(?:is\s+)?(?:less than|fewer than|below|under|<)\s*(-?\d+\.?\d*)", re.I), FilterOp.LT),
            (re.compile(r"([a-zA-Z_]\w*)\s*(?:is\s+)?(?:at least|>=)\s*(-?\d+\.?\d*)", re.I), FilterOp.GE),
            (re.compile(r"([a-zA-Z_]\w*)\s*(?:is\s+)?(?:at most|<=)\s*(-?\d+\.?\d*)", re.I), FilterOp.LE),
        ]
        for pattern, op in numeric_ops:
            for m in pattern.finditer(q_lower):
                col = self._fuzzy_match_column(m.group(1), ctx.numeric_columns)
                val = self._extract_numeric_value(m.group(2))
                if col and val is not None:
                    _add_filter(col, op, val)

        # 3. Year filters ("in 2012", "for 2008", "in 2012 or 2016", "since 2000", "before 1990")
        if ctx.year_columns:
            yr_col = ctx.year_columns[0]
            yr_min, yr_max = ctx.value_ranges.get(yr_col, (1800, 2150))
            yr_context = bool(re.search(r"\b(?:in|for|during|year|years|since|after|before|between|compare|vs|versus)\b", q_lower))
            eq_years: List[int] = []
            bound_year_spans: List[Tuple[int, int]] = []
            for m in re.finditer(r"\b(since|after|before)\s+((?:19|20)\d{2})\b", q_lower):
                prep, yr_val = m.group(1), int(m.group(2))
                if yr_min <= yr_val <= yr_max:
                    bound_year_spans.append(m.span(2))
                    if prep in ("since", "after"):
                        _add_filter(yr_col, FilterOp.GE, yr_val)
                    else:
                        _add_filter(yr_col, FilterOp.LT, yr_val)
            if yr_context:
                for m in re.finditer(r"\b((?:19|20)\d{2})\b", q_lower):
                    span = m.span(1)
                    if any(span[0] >= s[0] and span[1] <= s[1] for s in bound_year_spans):
                        continue
                    prefix = q_lower[max(0, m.start() - 18):m.start()]
                    if re.search(r"(?:top|bottom|first|last|limit|>|<|>=|<=|than|above|below|under|over)\s*$", prefix):
                        continue
                    yr_val = int(m.group(1))
                    if yr_min <= yr_val <= yr_max and yr_val not in eq_years:
                        eq_years.append(yr_val)
            if len(eq_years) == 1:
                _add_filter(yr_col, FilterOp.EQ, eq_years[0])
            elif len(eq_years) >= 2:
                _add_filter(yr_col, FilterOp.IN, eq_years)

        # 4. Categorical/geo value mentions:
        #    - 1 distinct value in col -> FilterCondition(col == canonical_val)
        #    - 2+ distinct values in col ->
        #        * Exhaustive full-domain binary contrasts ("male and female", "summer and winter")
        #          stay filter-free for clean GROUP-BY.
        #        * Subset multi-value selections ("compare USA and China", "in Swimming or Athletics")
        #          emit FilterCondition(col, IN, [canonical_vals]).
        has_subset_cue = bool(re.search(r"\b(?:where|only|just|filter|whose|in|from|for)\b", q_lower))
        for col, items in matched_values_by_col.items():
            if len(items) > 1:
                col_card = ctx.cardinalities.get(col, 0)
                is_exhaustive_axis = (
                    col_card > 0
                    and len(items) >= col_card
                    and (col.lower() in ("sex", "gender", "season") or not has_subset_cue)
                )
                if not is_exhaustive_axis:
                    canon_vals = [canonical_val for _, canonical_val in items]
                    key = (col, "in", "|".join(str(v).lower() for v in canon_vals))
                    if key not in seen:
                        seen.add(key)
                        filters.append(FilterCondition(col=col, op=FilterOp.IN, value=canon_vals))
                continue
            # Single value mention -> filter predicate
            if re.search(rf"\b(?:by|per|for each|across)\s+(?:the\s+)?(?:{re.escape(col.lower())}|gender|sex)\b", q_lower) and col == "Sex":
                continue
            for _, canonical_val in items:
                _add_filter(col, FilterOp.EQ, canonical_val)

        return filters

    # ------------------------------------------------------------------ #
    # Group-By, Aggregation, Intent
    # ------------------------------------------------------------------ #

    def _detect_group_by(
        self,
        q_lower: str,
        ctx: SchemaContext,
        resolved_columns: List[str],
        matched_values_by_col: Optional[Dict[str, List[Tuple[str, Any]]]] = None,
        is_ranking_question: bool = False,
        filters: Optional[List[FilterCondition]] = None,
    ) -> List[str]:
        """Detect explicit ('by/per/over <col>') and implicit ('male and female') group-by columns."""
        group_cols: List[str] = []
        group_set: Set[str] = set()
        mv_map = matched_values_by_col or {}
        eq_filtered_cols = {f.col for f in (filters or []) if f.op == FilterOp.EQ}
        in_filtered_cols = {f.col for f in (filters or []) if f.op == FilterOp.IN}
        is_corr_intent = any(w in q_lower for w in _INTENT_KEYWORDS["correlation"])
        has_compare_split = (
            not is_corr_intent
            and (
                bool(re.search(r"\b(?:compare|vs|versus|comparison|contrasting|difference|breakdown)\b", q_lower))
                or bool(re.search(r"\b(?:by|per|for each|across|grouped by)\b", q_lower))
            )
        )

        # 1. Explicit prepositional signals ("by region", "per sport", "over year")
        for signal in _GROUP_BY_SIGNALS:
            pattern = re.compile(
                rf"\b{re.escape(signal)}\s+(?:the\s+|each\s+)?([a-z_][a-z0-9_\s]*?)(?:\s+(?:and|or|,|where|with|for|in|from|who|that)\b|$)",
                re.I,
            )
            for match in pattern.finditer(q_lower):
                candidate = match.group(1).strip()
                if candidate in ("time", "years", "months", "days"):
                    if candidate in ("years", "time") and ctx.year_columns and not ctx.date_columns:
                        col = ctx.year_columns[0]
                    elif ctx.date_columns:
                        col = ctx.date_columns[0]
                    else:
                        col = ctx.year_columns[0] if ctx.year_columns else None
                else:
                    col = self._fuzzy_match_column(candidate, ctx.column_names)

                if not col:
                    continue

                if col == "Host_Country" and not re.search(r"\bhosts?|hosted|venue\b", q_lower) and "Team" in ctx.column_names and candidate in ("country", "countries", "nation"):
                    col = "Team"

                # "top 5 products by profit" -> Profit is numeric measure, group by category instead
                if col in ctx.numeric_columns and col not in ctx.year_columns:
                    cat_candidates = [
                        c for c in resolved_columns
                        if (c in ctx.categorical_columns or c in ctx.date_columns or c in ctx.geo_columns)
                        and c not in eq_filtered_cols
                    ]
                    if cat_candidates:
                        for cc in cat_candidates:
                            if cc not in group_set:
                                group_cols.append(cc)
                                group_set.add(cc)
                        continue
                    continue

                if col not in group_set and col not in eq_filtered_cols:
                    group_cols.append(col)
                    group_set.add(col)

        # 2. Multi-value contrast -> group-by ("male and female", "compare USA and China")
        #    When the column uses FilterOp.IN ("in Swimming or Athletics"), only add it
        #    to group_by if comparison/breakdown phrasing is explicitly present.
        for col, vals in mv_map.items():
            if len(vals) < 2 or col in group_set or col in eq_filtered_cols:
                continue
            if col in in_filtered_cols and not has_compare_split:
                continue
            group_cols.append(col)
            group_set.add(col)

        # 3. Ranking questions ("which country has the most gold medals?", "who won the most medals?")
        if is_ranking_question and not group_cols:
            if re.search(r"^\s*who\b", q_lower) and "Name" in ctx.column_names:
                group_cols.append("Name")
                group_set.add("Name")
            else:
                which_m = _WHICH_WHO_RE.search(q_lower)
                if which_m and which_m.group(1):
                    target_dim = self._fuzzy_match_column(which_m.group(1), ctx.categorical_columns + ctx.geo_columns)
                    if target_dim == "Host_Country" and not re.search(r"\bhosts?|hosted\b", q_lower) and "Team" in ctx.column_names and which_m.group(1).lower() in ("country", "countries", "nation"):
                        target_dim = "Team"
                    if target_dim and target_dim not in eq_filtered_cols:
                        group_cols.append(target_dim)
                        group_set.add(target_dim)

                if not group_cols:
                    # Prefer explicit category mentioned after top/bottom N or non-Name categorical/geo
                    top_m = re.search(r"\b(?:top|bottom|first|last)\s+\d+\s+([a-z_]+)", q_lower)
                    if top_m:
                        dim = self._fuzzy_match_column(top_m.group(1), ctx.categorical_columns + ctx.geo_columns)
                        if dim and dim not in eq_filtered_cols:
                            group_cols.append(dim)
                            group_set.add(dim)
                if not group_cols:
                    for c in resolved_columns:
                        if (c in ctx.categorical_columns or c in ctx.geo_columns) and c not in eq_filtered_cols and c not in mv_map and c != "Name":
                            group_cols.append(c)
                            group_set.add(c)
                            break

        # 4. Fallback: if explicit numeric metric + low/medium-card categorical dimension without filter -> group by categorical
        if not group_cols and len(resolved_columns) > 1 and not is_corr_intent:
            has_measure = any(c in ctx.numeric_columns and c not in ctx.year_columns for c in resolved_columns)
            if has_measure:
                for rc in resolved_columns:
                    if (
                        (rc in ctx.categorical_columns or rc in ctx.geo_columns)
                        and rc not in eq_filtered_cols
                        and rc not in in_filtered_cols
                        and rc not in mv_map
                        and ctx.cardinalities.get(rc, 0) <= 100
                    ):
                        group_cols.append(rc)
                        group_set.add(rc)
                        break

        return group_cols

    def _detect_aggregation(
        self,
        q_lower: str,
        ctx: SchemaContext,
        is_most_count_query: bool = False,
    ) -> Optional[str]:
        """Detect aggregation function, prioritizing explicit operators over superlative modifiers."""
        if is_most_count_query:
            return "count"

        def _matches_kw(kw: str) -> bool:
            return bool(re.search(rf"\b{re.escape(kw)}\b", q_lower)) if " " not in kw else (kw in q_lower)

        # Pass 1: Explicit aggregation verbs (total/sum/mean/count/distinct/std) always win
        # over ranking superlatives ("highest total revenue" -> sum, not max).
        primary_keywords = sorted(
            (k for k in _AGG_KEYWORDS if k not in _EXTREMUM_AGG_KEYS),
            key=len,
            reverse=True,
        )
        for keyword in primary_keywords:
            if _matches_kw(keyword):
                return _AGG_KEYWORDS[keyword]

        # Pass 2: Fall back to pure extremum / superlative cues when no explicit agg is stated
        if re.search(r"\b(?:most|fewest)\b", q_lower) and _WHICH_WHO_RE.search(q_lower):
            return "count"
        extremum_keywords = sorted(_EXTREMUM_AGG_KEYS, key=len, reverse=True)
        for keyword in extremum_keywords:
            if _matches_kw(keyword):
                return _AGG_KEYWORDS[keyword]

        return None

    def _pick_agg_column(
        self,
        q_lower: str,
        resolved_columns: List[str],
        ctx: SchemaContext,
        agg_fn: Optional[str],
        group_by: Optional[List[str]] = None,
        filters: Optional[List[FilterCondition]] = None,
    ) -> Optional[str]:
        """Pick the target column consistent with the aggregation type."""
        if not agg_fn:
            return None

        gb = list(group_by or [])
        filt_cols = {f.col for f in (filters or [])}
        non_year_nums = [c for c in ctx.numeric_columns if c not in ctx.year_columns]

        if agg_fn in ("count", "distinct_count"):
            # Distinct count: pick resolved non-group column (e.g. "number of events per sport" -> Event)
            for col in resolved_columns:
                if col not in gb and col not in filt_cols and col != "Name":
                    return col
            for col in gb:
                return col
            for col in resolved_columns:
                if col in ctx.categorical_columns:
                    return col
            for col in resolved_columns:
                return col
            return ctx.column_names[0] if ctx.column_names else None

        # Numeric aggregations (sum, mean, min, max, std): prefer continuous non-year resolved columns
        for col in resolved_columns:
            if col in non_year_nums and col not in gb:
                return col
        # Allow year col ONLY if explicitly asking for min/max/avg year and no other numeric
        for col in resolved_columns:
            if col in ctx.numeric_columns and col not in gb and re.search(rf"\b(?:min|minimum|max|maximum|earliest|latest|average)\s+{re.escape(col.lower())}\b", q_lower):
                return col
        if non_year_nums:
            return non_year_nums[0]
        if ctx.numeric_columns:
            return ctx.numeric_columns[0]
        return None

    def _classify_intent(
        self,
        q_lower: str,
        agg_fn: Optional[str],
        group_by: List[str],
        ctx: SchemaContext,
    ) -> str:
        """Classify analytical intent."""
        for intent, keywords in _INTENT_KEYWORDS.items():
            for kw in keywords:
                if kw in q_lower:
                    return intent

        time_cols = set(ctx.date_columns + ctx.year_columns)
        if agg_fn and not group_by:
            return "single_value"
        if agg_fn and group_by:
            if any(g in time_cols for g in group_by):
                return "trend"
            return "category_comparison"
        if any(kw in q_lower for kw in ("top", "bottom", "rank", "highest", "lowest", "most")):
            return "sort"
        return "raw_table"

    def _is_ranking_question(self, q_lower: str, sort_desc: Optional[bool] = None) -> bool:
        if sort_desc is not None:
            return True
        return bool(_WHICH_WHO_RE.search(q_lower) and re.search(r"\b(?:most|highest|largest|top|fewest|lowest|best|worst)\b", q_lower))

    @staticmethod
    def _mentions_generic_medals_won(q_lower: str, filters: List[FilterCondition]) -> bool:
        if any("medal" in f.col.lower() for f in filters):
            return False  # Already filtered to Gold/Silver/Bronze specifically
        return bool(re.search(r"\b(?:medals?|won|win)\b", q_lower))

    def _detect_sort_limit(self, q_lower: str) -> Tuple[Optional[bool], Optional[int]]:
        sort_desc: Optional[bool] = None
        limit: Optional[int] = None

        m = _SORT_TOP_RE.search(q_lower)
        if m:
            limit = int(m.group(1))
            sort_desc = True

        m = _SORT_BOTTOM_RE.search(q_lower)
        if m:
            limit = int(m.group(1))
            sort_desc = False

        if limit is None:
            m = _LIMIT_RE.search(q_lower)
            if m:
                limit = int(m.group(1))

        return sort_desc, limit

    def _detect_time_intelligence(self, q_lower: str) -> Optional[str]:
        for phrase in sorted(_TIME_INTEL_KEYWORDS.keys(), key=len, reverse=True):
            if phrase in q_lower:
                return _TIME_INTEL_KEYWORDS[phrase]
        return None

    @staticmethod
    def _extract_numeric_value(text: str) -> Optional[float]:
        cleaned = re.sub(r"[,$%]", "", text.strip())
        try:
            return float(cleaned)
        except ValueError:
            return None


# ---------------------------------------------------------------------------
# Active Gemini Semantic Planner (used whenever GEMINI_API_KEY is configured)
# ---------------------------------------------------------------------------

_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)


def _strip_json_fences(raw_text: str) -> str:
    """Strip accidental markdown code fences surrounding JSON responses."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = _FENCE_RE.sub("", cleaned).strip()
    return cleaned


_AGG_FN_ALIASES: Dict[str, str] = {
    "avg": "mean",
    "average": "mean",
    "total": "sum",
    "stddev": "std",
    "stdev": "std",
    "nunique": "distinct_count",
    "count_distinct": "distinct_count",
    "distinct": "distinct_count",
}

_FILTER_OP_ALIASES: Dict[str, str] = {
    "=": "==",
    "eq": "==",
    "ne": "!=",
    "neq": "!=",
    "<>": "!=",
    "gt": ">",
    "ge": ">=",
    "gte": ">=",
    "lt": "<",
    "le": "<=",
    "lte": "<=",
}

_GEMINI_FEW_SHOT_EXAMPLES: Tuple[Tuple[str, Dict[str, Any]], ...] = (
    (
        "How much money did Cardiology and ICU bring in?",
        {
            "operation": "aggregation",
            "filter": [{"col": "Department", "op": "in", "value": ["Cardiology", "ICU"]}],
            "group_by": ["Department"],
            "agg": {"col": "Billing_Amount_INR", "fn": "sum"},
            "sort": {"by": "Billing_Amount_INR", "desc": True},
            "limit": None,
            "time_intelligence": None,
        },
    ),
    (
        "Which branch treats the oldest patients on average?",
        {
            "operation": "aggregation",
            "filter": [],
            "group_by": ["Hospital_Branch"],
            "agg": {"col": "Age", "fn": "mean"},
            "sort": {"by": "Age", "desc": True},
            "limit": None,
            "time_intelligence": None,
        },
    ),
)


def _normalize_gemini_plan_payload(raw_obj: Any) -> Dict[str, Any]:
    """Normalize minor key/enum casing mismatches from LLM JSON into strict QueryPlan fields."""
    if not isinstance(raw_obj, dict):
        raise ValueError(f"Expected JSON object for QueryPlan, got {type(raw_obj).__name__}")

    data = dict(raw_obj)

    # Top-level key aliases
    if "filters" in data and "filter" not in data:
        data["filter"] = data.pop("filters")
    if "groupBy" in data and "group_by" not in data:
        data["group_by"] = data.pop("groupBy")
    if "agg" not in data:
        if isinstance(data.get("aggregation"), dict):
            data["agg"] = data.pop("aggregation")
        elif isinstance(data.get("aggregations"), list) and len(data["aggregations"]) == 1 and isinstance(data["aggregations"][0], dict):
            data["agg"] = data.pop("aggregations")[0]

    # Single-string group_by coercion
    if isinstance(data.get("group_by"), str):
        data["group_by"] = [data["group_by"]]
    elif data.get("group_by") is None:
        data["group_by"] = []

    # Filter list normalization
    raw_filters = data.get("filter")
    if raw_filters is None:
        data["filter"] = []
    elif isinstance(raw_filters, list):
        norm_filters = []
        for item in raw_filters:
            if isinstance(item, dict):
                f_item = dict(item)
                if "column" in f_item and "col" not in f_item:
                    f_item["col"] = f_item.pop("column")
                if "operator" in f_item and "op" not in f_item:
                    f_item["op"] = f_item.pop("operator")
                if "val" in f_item and "value" not in f_item:
                    f_item["value"] = f_item.pop("val")
                if isinstance(f_item.get("op"), str):
                    op_norm = f_item["op"].strip().lower()
                    f_item["op"] = _FILTER_OP_ALIASES.get(op_norm, op_norm)
                norm_filters.append(f_item)
            else:
                norm_filters.append(item)
        data["filter"] = norm_filters

    # Aggregation normalization
    if isinstance(data.get("agg"), dict):
        agg_item = dict(data["agg"])
        if "column" in agg_item and "col" not in agg_item:
            agg_item["col"] = agg_item.pop("column")
        if "function" in agg_item and "fn" not in agg_item:
            agg_item["fn"] = agg_item.pop("function")
        elif "func" in agg_item and "fn" not in agg_item:
            agg_item["fn"] = agg_item.pop("func")
        if isinstance(agg_item.get("fn"), str):
            fn_norm = agg_item["fn"].strip().lower()
            agg_item["fn"] = _AGG_FN_ALIASES.get(fn_norm, fn_norm)
        data["agg"] = agg_item

    # Sort normalization (dict or top-level sort_by / sort_desc shorthand)
    sort_by_shorthand = data.pop("sort_by", None)
    sort_desc_shorthand = data.pop("sort_desc", None)
    if isinstance(data.get("sort"), dict):
        sort_item = dict(data["sort"])
        if "column" in sort_item and "by" not in sort_item:
            sort_item["by"] = sort_item.pop("column")
        elif "col" in sort_item and "by" not in sort_item:
            sort_item["by"] = sort_item.pop("col")
        if "desc" not in sort_item:
            direction = sort_item.pop("order", sort_item.pop("direction", None))
            if isinstance(direction, str):
                sort_item["desc"] = direction.strip().lower() == "desc"
        data["sort"] = sort_item
    elif data.get("sort") is None and (isinstance(sort_desc_shorthand, bool) or isinstance(sort_by_shorthand, str)):
        agg_spec = data.get("agg")
        gb = data.get("group_by")
        sort_by = sort_by_shorthand
        if not sort_by:
            if isinstance(agg_spec, dict) and agg_spec.get("col"):
                sort_by = agg_spec["col"]
            elif isinstance(gb, list) and gb:
                sort_by = gb[0]
        if sort_by:
            data["sort"] = {
                "by": sort_by,
                "desc": bool(sort_desc_shorthand) if isinstance(sort_desc_shorthand, bool) else False,
            }

    # Enum casing normalization
    if isinstance(data.get("operation"), str):
        data["operation"] = data["operation"].strip().lower()
    if isinstance(data.get("time_intelligence"), str):
        data["time_intelligence"] = data["time_intelligence"].strip().upper()

    if not data.get("operation"):
        if isinstance(data.get("agg"), dict):
            data["operation"] = "aggregation"
        elif data.get("sort") is not None:
            data["operation"] = "sort"
        elif data.get("filter"):
            data["operation"] = "filter"
        else:
            data["operation"] = "raw"

    return data


def _collect_column_samples(col: str, ctx: SchemaContext) -> List[str]:
    """Return up to 10 unique sample values for categorical/geo/low-card columns."""
    vals: List[str] = []
    seen: Set[str] = set()
    for v in ctx.sample_values.get(col, [])[:10]:
        sv = str(v)
        if sv not in seen:
            seen.add(sv)
            vals.append(sv)
    if len(vals) < 10 and (col in ctx.categorical_columns or col in ctx.geo_columns):
        for (c_name, _), canon_val in ctx.value_canonical_map.items():
            if c_name == col:
                sv = str(canon_val)
                if sv not in seen:
                    seen.add(sv)
                    vals.append(sv)
                    if len(vals) >= 10:
                        break
    return vals[:10]


def _validate_plan_columns(plan: QueryPlan, ctx: SchemaContext) -> Optional[str]:
    """Return an error string if any column in *plan* does not exist in *ctx*."""
    valid_cols = set(ctx.column_names)
    for f in plan.filter:
        if f.col not in valid_cols:
            return f"Unknown filter column '{f.col}'"
    for g in plan.group_by:
        if g not in valid_cols:
            return f"Unknown group_by column '{g}'"
    if plan.agg and plan.agg.col not in valid_cols:
        return f"Unknown agg column '{plan.agg.col}'"
    if plan.sort and plan.sort.by not in valid_cols and plan.sort.by != "Count":
        return f"Unknown sort column '{plan.sort.by}'"
    return None


async def try_gemini_query_plan(
    question: str,
    ctx: SchemaContext,
) -> Tuple[Optional[QueryPlan], Optional[str]]:
    """Call Gemini REST API asynchronously to convert *question* into a strict QueryPlan.

    Returns ``(QueryPlan, None)`` on success or ``(None, error_reason)`` when
    ``GEMINI_API_KEY`` is missing or the request/validation fails (logging exact
    status/error details instead of failing silently).
    """
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return None, "GEMINI_API_KEY is not set"

    model = os.getenv("GEMINI_MODEL", "gemini-2.5-pro").strip() or "gemini-2.5-pro"

    try:
        import json
        import httpx

        schema_desc = {
            "columns": [
                {
                    "name": c,
                    "type": ctx.column_types.get(c, "unknown"),
                    **(
                        {"sample_values": _collect_column_samples(c, ctx)}
                        if (c in ctx.categorical_columns or c in ctx.geo_columns or _collect_column_samples(c, ctx))
                        else {}
                    ),
                }
                for c in ctx.column_names
            ]
        }
        plan_json_schema = json.dumps(QueryPlan.model_json_schema())
        examples_block = "\n\n".join(
            f'Question: "{ex_q}"\nOutput: {json.dumps(ex_plan)}'
            for ex_q, ex_plan in _GEMINI_FEW_SHOT_EXAMPLES
        )
        system_prompt = (
            "You are a deterministic tabular query planner.\n"
            "Translate the user's question into strict JSON conforming exactly to this Pydantic JSON Schema:\n"
            f"{plan_json_schema}\n\n"
            "Few-shot format examples (illustrative column names only — in your output, use ONLY exact column names from Dataset Schema below):\n"
            f"{examples_block}\n\n"
            "Rules:\n"
            "- Field names MUST match the schema exactly: operation, filter (list of {col, op, value}), group_by (list of str), agg ({col, fn} or null), sort ({by, desc} or null), limit (int >= 1 or null), time_intelligence ('TOTALYTD' | 'PREVIOUSMONTH' | null).\n"
            "- Allowed enum values: operation in [aggregation, filter, sort, raw]; op in [==, !=, >, >=, <, <=, in]; fn in [sum, mean, count, distinct_count, min, max, std]. Use 'mean' (never 'avg').\n"
            "- For rankings combined with totals/averages (e.g. 'Which category has the highest total revenue?'), keep agg.fn='sum' (or 'mean') and set sort={'by': agg.col, 'desc': true}.\n"
            "- For multi-value subset filters (e.g. 'Cardiology and ICU', '2012 or 2016'), use op='in' with a JSON array in 'value'.\n"
            "- Only use exact column names present in Dataset Schema.\n"
            "- Return ONLY valid JSON with no markdown or commentary.\n"
            f"Dataset Schema: {json.dumps(schema_desc)}"
        )

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        async with httpx.AsyncClient(timeout=25.0) as client:
            resp = await client.post(
                url,
                headers={
                    "x-goog-api-key": api_key,
                    "Content-Type": "application/json",
                },
                json={
                    "contents": [{"parts": [{"text": f"{system_prompt}\n\nQuestion: {question}"}]}],
                    "generationConfig": {
                        "temperature": 0.0,
                        "responseMimeType": "application/json",
                    },
                },
            )

        if resp.status_code != 200:
            body_preview = resp.text[:300].replace("\n", " ")
            err_msg = f"HTTP {resp.status_code} ({model}): {body_preview}"
            print(f"[GEMINI ERROR] {err_msg}", flush=True)
            return None, err_msg

        payload = resp.json()
        candidates = payload.get("candidates") or []
        if not candidates:
            err_msg = f"Empty candidates in response ({model}): {str(payload)[:250]}"
            print(f"[GEMINI ERROR] {err_msg}", flush=True)
            return None, err_msg

        text = candidates[0]["content"]["parts"][0]["text"]
        cleaned_text = _strip_json_fences(text)
        parsed_obj = json.loads(cleaned_text)
        normalized_obj = _normalize_gemini_plan_payload(parsed_obj)
        plan = QueryPlan.model_validate(normalized_obj)

        col_err = _validate_plan_columns(plan, ctx)
        if col_err:
            print(f"[GEMINI ERROR] Validation error ({model}): {col_err}", flush=True)
            return None, col_err

        return plan, None
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"
        print(f"[GEMINI ERROR] {err_msg}", flush=True)
        return None, err_msg
