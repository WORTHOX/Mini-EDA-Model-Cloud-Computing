"""NLP Parser & Schema Profiler Regression Tests.

Validates value-awareness, semantic concept matching, implicit vs explicit
group-by, filter disambiguation, year/superlative handling, and multi-domain
query resolution using ``SchemaProfiler`` and ``NLQueryParser``.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd
import pytest

from app.core.nlp_parser import NLQueryParser
from app.core.schema_profiler import SchemaProfiler


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def olympics_df() -> pd.DataFrame:
    """Realistic multi-variable Olympics dataset fixture."""
    n = 120
    sexes = ["M", "F"]
    teams = ["China", "United States", "Germany", "Russian Federation", "India", "Japan"]
    seasons = ["Summer", "Winter"]
    sports = ["Athletics", "Swimming", "Judo", "Skating", "Cycling", "Boxing"]
    medals = [0, 0, 0, 1, 2, 3]

    rows = []
    for i in range(n):
        m = medals[i % len(medals)]
        rows.append({
            "Name": f"Athlete_{i:03d}",
            "Sex": sexes[i % 2],
            "Age": 20 + (i % 20),
            "Height": 155 + (i % 30),
            "Weight": 50 + (i % 40),
            "Team": teams[i % len(teams)],
            "Year": 2000 + (i % 5) * 4,
            "Season": seasons[i % 2],
            "Host_City": "London" if i % 2 == 0 else "Beijing",
            "Host_Country": "United Kingdom" if i % 2 == 0 else "China",
            "Sport": sports[i % len(sports)],
            "Medal": m,
            "Medal_Binary": 1 if m > 0 else 0,
            "Representing_Host": 1 if i % 10 == 0 else 0,
        })
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def profiler() -> SchemaProfiler:
    return SchemaProfiler()


@pytest.fixture(scope="module")
def schema_ctx(profiler, olympics_df):
    return profiler.analyze_schema(olympics_df)


@pytest.fixture(scope="module")
def semantic_profile(profiler, schema_ctx):
    return profiler.build_semantic_profile(schema_ctx)


@pytest.fixture(scope="module")
def parser(semantic_profile) -> NLQueryParser:
    return NLQueryParser(semantic_profile)


# ---------------------------------------------------------------------------
# Value-to-Column Indexing & Scoped Synonym Tests
# ---------------------------------------------------------------------------


class TestValueToColumnMap:
    def test_sex_values_indexed(self, schema_ctx):
        vtc = schema_ctx.value_to_column_map
        assert vtc.get("male") == "Sex"
        assert vtc.get("female") == "Sex"

    def test_season_values_indexed(self, schema_ctx):
        vtc = schema_ctx.value_to_column_map
        assert vtc.get("summer") == "Season"
        assert vtc.get("winter") == "Season"

    def test_team_abbreviations_indexed(self, schema_ctx):
        vtc = schema_ctx.value_to_column_map
        assert vtc.get("usa") == "Team"
        assert vtc.get("india") == "Team"

    def test_gold_scoped_strictly_to_medal_not_representing_host(self, schema_ctx):
        vtc = schema_ctx.value_to_column_map
        assert vtc.get("gold") == "Medal"
        assert "Representing_Host" not in vtc.values()

    def test_year_classified_as_year_column(self, schema_ctx):
        assert "Year" in schema_ctx.year_columns


# ---------------------------------------------------------------------------
# Semantic Column Synonyms & Concept Matching Tests
# ---------------------------------------------------------------------------


class TestSemanticColumnSynonyms:
    def test_sex_has_gender_synonym(self, schema_ctx):
        assert "gender" in schema_ctx.semantic_column_synonyms.get("Sex", set())

    def test_sex_synonym_in_alias_map(self, parser):
        assert parser._alias_map.get("gender") == "Sex"

    def test_season_has_synonym(self, schema_ctx):
        assert "Season" in schema_ctx.semantic_column_synonyms


# ---------------------------------------------------------------------------
# Gender Count Query Tests
# ---------------------------------------------------------------------------


class TestGenderCountQuery:
    def test_gender_count_group_by_sex(self, parser, schema_ctx):
        plan = parser.parse("what is the gender count of male and female?", schema_ctx)
        assert plan.agg is not None
        assert plan.agg.fn == "count"
        assert "Sex" in plan.group_by

    def test_agg_col_is_sex_not_name(self, parser, schema_ctx):
        plan = parser.parse("what is the gender count of male and female?", schema_ctx)
        assert plan.agg.col != "Name"

    def test_no_spurious_male_female_filters(self, parser, schema_ctx):
        plan = parser.parse("what is the gender count of male and female?", schema_ctx)
        sex_eq_filters = [f for f in (plan.filter or []) if f.col == "Sex"]
        assert len(sex_eq_filters) == 0

    def test_male_count_explicit_filter(self, parser, schema_ctx):
        plan = parser.parse("how many male athletes?", schema_ctx)
        assert plan.agg is not None and plan.agg.fn == "count"
        assert any(f.col == "Sex" and f.value == "M" for f in plan.filter)


# ---------------------------------------------------------------------------
# Value Resolution, Filter Extraction & Superlatives
# ---------------------------------------------------------------------------


class TestSemanticUnderstanding:
    def test_summer_resolves_season(self, parser, schema_ctx):
        cols = parser._resolve_columns_from_values("how many athletes competed in summer?", schema_ctx)
        assert "Season" in cols

    def test_gold_resolves_medal(self, parser, schema_ctx):
        cols = parser._resolve_columns_from_values("who won gold medals?", schema_ctx)
        assert "Medal" in cols

    def test_usa_medals_filter_and_count(self, parser, schema_ctx):
        plan = parser.parse("how many medals did USA win?", schema_ctx)
        assert plan.agg is not None and plan.agg.fn == "count"
        assert any(f.col == "Team" and f.value == "United States" for f in plan.filter)
        assert any(f.col == "Medal_Binary" and f.value == 1 for f in plan.filter)

    def test_which_country_most_gold_medals(self, parser, schema_ctx):
        plan = parser.parse("which country has the most gold medals?", schema_ctx)
        assert plan.agg is not None and plan.agg.fn == "count"
        assert "Team" in plan.group_by
        assert any(f.col == "Medal" and f.value == 1 for f in plan.filter)
        assert plan.sort is not None and plan.sort.desc is True

    def test_average_age_of_gold_medalists(self, parser, schema_ctx):
        plan = parser.parse("average age of gold medalists", schema_ctx)
        assert plan.agg is not None
        assert plan.agg.fn == "mean" and plan.agg.col == "Age"
        assert plan.group_by == []
        assert any(f.col == "Medal" and f.value == 1 for f in plan.filter)

    def test_trend_age_over_year(self, parser, schema_ctx):
        plan = parser.parse("trend of athlete age over year", schema_ctx)
        assert plan.agg is not None
        assert plan.agg.col == "Age"
        assert plan.agg.fn == "mean"
        assert "Year" in plan.group_by

    def test_top_10_sports_most_athletes(self, parser, schema_ctx):
        plan = parser.parse("top 10 sports with most athletes", schema_ctx)
        assert plan.agg is not None and plan.agg.fn == "count"
        assert "Sport" in plan.group_by
        assert plan.limit == 10
        assert plan.sort is not None and plan.sort.desc is True

    def test_athletes_competed_in_2012(self, parser, schema_ctx):
        plan = parser.parse("how many athletes competed in 2012?", schema_ctx)
        assert plan.agg is not None and plan.agg.fn == "count"
        assert any(f.col == "Year" and f.value == 2012 for f in plan.filter)

    def test_show_athletes_from_india(self, parser, schema_ctx):
        plan = parser.parse("show athletes from India", schema_ctx)
        assert any(f.col == "Team" and f.value == "India" for f in plan.filter)

    def test_compare_male_female_by_season(self, parser, schema_ctx):
        plan = parser.parse("compare male and female participation by season", schema_ctx)
        assert plan.agg is not None and plan.agg.fn == "count"
        assert "Sex" in plan.group_by and "Season" in plan.group_by

    def test_nonsense_query_raises_value_error(self, parser, schema_ctx):
        with pytest.raises(ValueError, match="Could not map"):
            parser.parse("xyzzy frobnitz qwerty", schema_ctx)


# ---------------------------------------------------------------------------
# Regression Patterns
# ---------------------------------------------------------------------------


class TestRegressionExistingPatterns:
    def test_total_age_by_team(self, parser, schema_ctx):
        plan = parser.parse("total age by team", schema_ctx)
        assert plan.agg is not None and plan.agg.fn == "sum"
        assert "Team" in plan.group_by

    def test_top_5_athletes_by_weight(self, parser, schema_ctx):
        plan = parser.parse("top 5 athletes by weight", schema_ctx)
        assert plan.limit == 5

    def test_average_height_by_sex(self, parser, schema_ctx):
        plan = parser.parse("average height by sex", schema_ctx)
        assert plan.agg is not None and plan.agg.fn == "mean"
        assert plan.agg.col == "Height"
        assert "Sex" in plan.group_by

    def test_distribution_of_age(self, parser, schema_ctx):
        plan = parser.parse("distribution of age", schema_ctx)
        assert plan.agg is not None and plan.agg.fn == "count"

    def test_how_many_athletes(self, parser, schema_ctx):
        plan = parser.parse("how many athletes are there?", schema_ctx)
        assert plan.agg is not None and plan.agg.fn == "count"

    def test_logistics_transit_days_not_misclassified(self, profiler):
        df_log = pd.read_csv("sample_logistics.csv")
        ctx = profiler.analyze_schema(df_log)
        prof = profiler.build_semantic_profile(ctx)
        p = NLQueryParser(prof)
        assert "Transit_Days" in ctx.numeric_columns
        plan = p.parse("average transit days by carrier", ctx)
        assert plan.agg is not None
        assert plan.agg.col == "Transit_Days"
        assert plan.agg.fn == "mean"
        assert "Carrier" in plan.group_by

    def test_highest_total_revenue_by_category_keeps_sum_and_sorts_desc(self, profiler):
        df_sales = pd.DataFrame({
            "Category": ["Cloud Infra", "Cybersecurity", "DevOps", "AI Compute", "Analytics"] * 4,
            "Revenue_USD": [1000.0 + i * 250.0 for i in range(20)],
            "Customer_Rating": [4.1, 4.5, 3.9, 4.7, 4.3] * 4,
        })
        ctx = profiler.analyze_schema(df_sales)
        prof = profiler.build_semantic_profile(ctx)
        p = NLQueryParser(prof)

        for q in (
            "Which category has the highest total revenue?",
            "Which category has the most total revenue?",
            "Which category has the largest sum of revenue?",
            "top category by total revenue",
        ):
            plan = p.parse(q, ctx)
            assert plan.agg is not None, q
            assert plan.agg.fn == "sum", f"{q} -> {plan.agg}"
            assert plan.agg.col == "Revenue_USD", f"{q} -> {plan.agg}"
            assert plan.group_by == ["Category"], f"{q} -> {plan.group_by}"
            assert plan.sort is not None and plan.sort.desc is True, f"{q} -> {plan.sort}"

        low_plan = p.parse("Which category has the lowest average customer_rating?", ctx)
        assert low_plan.agg is not None and low_plan.agg.fn == "mean"
        assert low_plan.agg.col == "Customer_Rating"
        assert low_plan.group_by == ["Category"]
        assert low_plan.sort is not None and low_plan.sort.desc is False
