from __future__ import annotations

import math
import re
from datetime import datetime
from difflib import SequenceMatcher
from typing import Any

import pandas as pd

from .models import (
    DatasetBundle,
    FieldProfile,
    RelationshipProfile,
    SemanticProfile,
    TableProfile,
    TaskSpec,
)
from .utils import normalize_scalar, safe_float, tokenize


DATE_NAME = re.compile(r"(^|[_\-.])(date|datetime|timestamp|time|year|month|day|week|quarter)($|[_\-.])", re.I)
ID_NAME = re.compile(r"(^|[_\-.])(id|key|uuid|guid|code|identifier)($|[_\-.])", re.I)
SOURCE_NAME = re.compile(r"(^|[_\-.])(source|src|from)($|[_\-.])", re.I)
TARGET_NAME = re.compile(r"(^|[_\-.])(target|dst|to)($|[_\-.])", re.I)
PERCENT_NAME = re.compile(r"percent|percentage|pct|rate|ratio|share", re.I)
CURRENCY_NAME = re.compile(r"price|cost|revenue|income|salary|amount|usd|eur|gbp|dollar", re.I)
DURATION_NAME = re.compile(r"duration|elapsed|latency|seconds?|minutes?|hours?|days?", re.I)
COUNT_NAME = re.compile(r"count|number|total|frequency|volume|size", re.I)
GEO_NAME = re.compile(r"country|state|province|city|county|region|latitude|longitude|lat|lon", re.I)
TEXT_NAME = re.compile(r"description|summary|abstract|comment|message|text|title|name|label", re.I)


def understand_data(bundle: DatasetBundle, task: TaskSpec) -> SemanticProfile:
    tables: dict[str, TableProfile] = {}
    task_tokens = tokenize(f"{task.title} {task.body}")

    for table_name, table in bundle.tables.items():
        fields: dict[str, FieldProfile] = {}
        quality_warnings: list[str] = []
        frame = table.frame
        duplicate_count = int(frame.duplicated().sum()) if len(frame) else 0
        if duplicate_count:
            quality_warnings.append(f"{duplicate_count} duplicate rows detected")

        for column in frame.columns:
            fields[str(column)] = _profile_field(frame[str(column)], str(column), len(frame))

        candidate_keys = [
            name
            for name, profile in fields.items()
            if profile.non_null == len(frame)
            and profile.cardinality == len(frame)
            and len(frame) > 1
            and profile.semantic_type not in {"free_text", "quantitative"}
        ]
        for name, profile in fields.items():
            if profile.missing_rate >= 0.35:
                quality_warnings.append(f"{name}: {profile.missing_rate:.0%} missing")

        column_tokens = set().union(*(tokenize(str(column).replace(".", " ")) for column in frame.columns)) if len(frame.columns) else set()
        overlap = len(task_tokens & column_tokens)
        row_bonus = min(math.log10(max(len(frame), 1) + 1) / 5.0, 1.0)
        field_bonus = min(len(frame.columns) / 20.0, 1.0)
        relevance = round(2.5 * overlap + row_bonus + 0.35 * field_bonus, 4)
        tables[table_name] = TableProfile(
            name=table_name,
            row_count=int(len(frame)),
            column_count=int(len(frame.columns)),
            fields=fields,
            candidate_keys=candidate_keys,
            quality_warnings=quality_warnings,
            task_relevance_score=relevance,
        )

    relationships = _infer_relationships(bundle, tables)
    graph_profiles = []
    for graph_name, graph in bundle.graphs.items():
        source_field, target_field = _detect_edge_endpoints(graph.edges)
        graph_profiles.append(
            {
                "name": graph_name,
                "node_count": int(len(graph.nodes)),
                "edge_count": int(len(graph.edges)),
                "source_field": source_field,
                "target_field": target_field,
                "node_fields": [str(c) for c in graph.nodes.columns],
                "edge_fields": [str(c) for c in graph.edges.columns],
            }
        )

    primary_table = None
    if tables:
        primary_table = max(
            tables.values(),
            key=lambda table: (table.task_relevance_score, table.row_count, table.column_count),
        ).name

    if bundle.graphs and tables:
        dataset_kind = "mixed"
    elif bundle.graphs:
        dataset_kind = "graph"
    elif len(tables) > 1:
        dataset_kind = "multi_table"
    else:
        dataset_kind = "table"

    warnings = list(bundle.warnings)
    if len(tables) > 1 and not relationships:
        warnings.append("Multiple tables were loaded, but no high-confidence relationship was inferred.")

    return SemanticProfile(
        tables=tables,
        relationships=relationships,
        graphs=graph_profiles,
        primary_table=primary_table,
        dataset_kind=dataset_kind,
        warnings=warnings,
    )


def _profile_field(series: pd.Series, name: str, row_count: int) -> FieldProfile:
    non_null_series = series.dropna()
    non_null = int(len(non_null_series))
    cardinality = int(non_null_series.astype(str).nunique()) if non_null else 0
    unique_ratio = cardinality / max(non_null, 1)
    missing_rate = 1.0 - non_null / max(row_count, 1)
    sample = non_null_series.head(2000)
    examples = [normalize_scalar(value) for value in non_null_series.drop_duplicates().head(5).tolist()]

    physical_type = str(series.dtype)
    lower = name.lower()
    numeric_values = pd.to_numeric(sample, errors="coerce") if non_null else pd.Series(dtype=float)
    numeric_parse_rate = float(numeric_values.notna().mean()) if non_null else 0.0

    year_rate = 0.0
    if numeric_parse_rate >= 0.8 and len(numeric_values):
        valid_numbers = numeric_values.dropna()
        integer_mask = (valid_numbers % 1).abs() < 1e-9
        current_year = datetime.now().year
        year_mask = valid_numbers.between(1800, current_year + 5) & integer_mask
        year_rate = float(year_mask.mean()) if len(valid_numbers) else 0.0

    looks_like_date_value = False
    if non_null and (pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)):
        as_text = sample.astype(str)
        looks_like_date_value = bool(as_text.str.contains(r"[-/:T]", regex=True).mean() >= 0.5)
    date_parse_rate = 0.0
    if non_null and (DATE_NAME.search(lower) or looks_like_date_value):
        parsed = pd.to_datetime(sample, errors="coerce", utc=False)
        date_parse_rate = float(parsed.notna().mean())

    unit = _infer_unit(name)
    warnings: list[str] = []

    if pd.api.types.is_bool_dtype(series):
        semantic_type, role, confidence = "boolean", "category", 0.99
    elif year_rate >= 0.9 and ("year" in lower or cardinality <= 300):
        semantic_type, role, unit, confidence = "temporal", "time_dimension", "year", 0.99
    elif date_parse_rate >= 0.8 and (DATE_NAME.search(lower) or looks_like_date_value):
        semantic_type, role, confidence = "temporal", "time_dimension", 0.95
    elif SOURCE_NAME.search(lower):
        semantic_type, role, confidence = "identifier", "source_entity", 0.96
    elif TARGET_NAME.search(lower):
        semantic_type, role, confidence = "identifier", "target_entity", 0.96
    elif ID_NAME.search(lower):
        # Repeated foreign keys are still identifiers; treating them as
        # categories produces unhelpful "top customer_id" charts.
        semantic_type, role = "identifier", "identifier"
        confidence = 0.97 if unique_ratio >= 0.5 else 0.9
    elif numeric_parse_rate >= 0.95:
        semantic_type, role, confidence = "quantitative", "measure", 0.95
        if unit == "percentage":
            values = numeric_values.dropna()
            if len(values) and float(values.max()) <= 1.0:
                warnings.append("Percentage-like values appear to use a 0–1 scale.")
    elif cardinality <= min(60, max(8, int(non_null * 0.12))) and unique_ratio < 0.7:
        semantic_type, role, confidence = "categorical", "dimension", 0.9
    elif GEO_NAME.search(lower):
        semantic_type, role, confidence = "categorical", "geography", 0.84
    elif unique_ratio >= 0.98 and non_null == row_count and not TEXT_NAME.search(lower):
        semantic_type, role, confidence = "identifier", "identifier", 0.82
    elif TEXT_NAME.search(lower) or _average_text_length(sample) >= 32:
        semantic_type, role, confidence = "free_text", "text", 0.82
    else:
        semantic_type, role, confidence = "categorical", "dimension", 0.7

    if missing_rate >= 0.5:
        warnings.append("More than half of the values are missing.")
    if semantic_type == "categorical" and cardinality > 50:
        warnings.append("High-cardinality category; top-k or filtering may be required.")

    return FieldProfile(
        name=name,
        physical_type=physical_type,
        semantic_type=semantic_type,
        role=role,
        unit=unit,
        non_null=non_null,
        cardinality=cardinality,
        unique_ratio=round(unique_ratio, 4),
        missing_rate=round(missing_rate, 4),
        numeric_parse_rate=round(numeric_parse_rate, 4),
        date_parse_rate=round(date_parse_rate, 4),
        confidence=round(confidence, 3),
        examples=examples,
        warnings=warnings,
    )


def _infer_unit(name: str) -> str | None:
    lower = name.lower()
    if PERCENT_NAME.search(lower):
        return "percentage"
    if CURRENCY_NAME.search(lower):
        return "currency"
    if DURATION_NAME.search(lower):
        return "duration"
    if "year" in lower:
        return "year"
    if COUNT_NAME.search(lower):
        return "count"
    return None


def _average_text_length(series: pd.Series) -> float:
    if not len(series):
        return 0.0
    values = [len(str(value)) for value in series.head(200).tolist()]
    return sum(values) / max(len(values), 1)


def _infer_relationships(bundle: DatasetBundle, tables: dict[str, TableProfile]) -> list[RelationshipProfile]:
    relationships: list[RelationshipProfile] = []
    table_names = list(bundle.tables)
    value_cache: dict[tuple[str, str], set[str]] = {}

    for table_name, table in bundle.tables.items():
        profile = tables[table_name]
        for field_name, field in profile.fields.items():
            if field.non_null == 0 or field.cardinality > 50_000:
                continue
            if field.role not in {"identifier", "source_entity", "target_entity", "dimension"}:
                continue
            values = table.frame[field_name].dropna().astype(str).head(100_000)
            value_cache[(table_name, field_name)] = set(values.tolist())

    for i, left_name in enumerate(table_names):
        for right_name in table_names[i + 1 :]:
            left_profile = tables[left_name]
            right_profile = tables[right_name]
            for left_field, left_values in [
                (field, values)
                for (table, field), values in value_cache.items()
                if table == left_name
            ]:
                for right_field, right_values in [
                    (field, values)
                    for (table, field), values in value_cache.items()
                    if table == right_name
                ]:
                    if not left_values or not right_values:
                        continue
                    intersection = left_values & right_values
                    if not intersection:
                        continue
                    coverage = len(intersection) / max(1, min(len(left_values), len(right_values)))
                    name_similarity = _name_similarity(left_field, right_field)
                    left_unique = left_profile.fields[left_field].unique_ratio >= 0.98
                    right_unique = right_profile.fields[right_field].unique_ratio >= 0.98
                    key_bonus = 0.18 if left_unique or right_unique else 0.0
                    confidence = 0.55 * coverage + 0.27 * name_similarity + key_bonus
                    if coverage >= 0.5 and confidence >= 0.58:
                        relationships.append(
                            RelationshipProfile(
                                left_table=left_name,
                                left_field=left_field,
                                right_table=right_name,
                                right_field=right_field,
                                left_unique=left_unique,
                                right_unique=right_unique,
                                overlap_count=len(intersection),
                                coverage=round(coverage, 4),
                                confidence=round(min(confidence, 0.99), 4),
                            )
                        )

    relationships.sort(key=lambda item: (item.confidence, item.coverage), reverse=True)
    deduped: list[RelationshipProfile] = []
    seen_pairs: set[tuple[str, str]] = set()
    for relationship in relationships:
        pair = tuple(sorted((relationship.left_table, relationship.right_table)))
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        deduped.append(relationship)
    return deduped


def _name_similarity(left: str, right: str) -> float:
    normalize = lambda value: re.sub(r"(^|[_\-.])(id|key|code)($|[_\-.])", " ", value.lower()).replace(".", " ").replace("_", " ").strip()
    left_norm, right_norm = normalize(left), normalize(right)
    if left_norm == right_norm and left_norm:
        return 1.0
    return SequenceMatcher(None, left_norm, right_norm).ratio()


def _detect_edge_endpoints(edges: pd.DataFrame) -> tuple[str | None, str | None]:
    columns = [str(column) for column in edges.columns]
    source = next((column for column in columns if SOURCE_NAME.search(column)), None)
    target = next((column for column in columns if TARGET_NAME.search(column)), None)
    return source, target
