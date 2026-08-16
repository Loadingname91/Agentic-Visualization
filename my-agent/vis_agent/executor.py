from __future__ import annotations

import math
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd

from .models import AnalysisOp, AnalysisResult, DatasetBundle, SemanticProfile
from .utils import json_safe, safe_float, safe_number, stable_hash


def execute_plan(
    bundle: DatasetBundle,
    profile: SemanticProfile,
    operations: list[AnalysisOp],
) -> list[AnalysisResult]:
    results: list[AnalysisResult] = []
    for index, operation in enumerate(operations, start=1):
        result_id = f"R{index:03d}"
        try:
            rows, summary, checks = _execute_operation(bundle, profile, operation)
            if not rows and operation.op not in {"profile_table", "graph_structure"}:
                raise ValueError("operation returned no rows")
            verification = {
                "verified": bool(checks.get("verified", True)),
                "checks": checks,
                "query_hash": stable_hash({
                    "operation": operation,
                    "input": _input_fingerprint(bundle, operation),
                }),
            }
            results.append(
                AnalysisResult(
                    id=result_id,
                    op_id=operation.id,
                    op=operation.op,
                    table=operation.table,
                    question_ids=operation.question_ids,
                    status="ok" if verification["verified"] else "warning",
                    rows=json_safe(rows),
                    summary=json_safe(summary),
                    verification=json_safe(verification),
                )
            )
        except Exception as exc:
            results.append(
                AnalysisResult(
                    id=result_id,
                    op_id=operation.id,
                    op=operation.op,
                    table=operation.table,
                    question_ids=operation.question_ids,
                    status="error",
                    error=str(exc),
                    verification={"verified": False, "checks": {"exception": str(exc)}},
                )
            )
    return results


def _execute_operation(
    bundle: DatasetBundle,
    profile: SemanticProfile,
    operation: AnalysisOp,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    if operation.op == "graph_degree":
        return _graph_degree(bundle, operation)
    if operation.op == "graph_structure":
        return _graph_structure(bundle, operation)
    if operation.op == "join_category_rank":
        return _join_category_rank(bundle, profile, operation)

    if not operation.table or operation.table not in bundle.tables:
        raise ValueError(f"unknown table: {operation.table}")
    frame = bundle.tables[operation.table].frame.copy()
    if operation.op == "profile_table":
        return _profile_table(frame)
    if operation.op == "missingness":
        return _missingness(frame)
    if operation.op == "category_rank":
        return _category_rank(frame, operation.params)
    if operation.op == "trend":
        return _trend(frame, operation.params)
    if operation.op == "period_change":
        return _period_change(frame, operation.params)
    if operation.op == "distribution":
        return _distribution(frame, operation.params)
    if operation.op == "correlation":
        return _correlation(frame, operation.params)
    raise ValueError(f"unsupported operation: {operation.op}")


def _profile_table(frame: pd.DataFrame) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    missing_cells = int(frame.isna().sum().sum())
    duplicate_rows = int(frame.duplicated().sum()) if len(frame) else 0
    row = {
        "records": int(len(frame)),
        "fields": int(len(frame.columns)),
        "missing_cells": missing_cells,
        "duplicate_rows": duplicate_rows,
    }
    return [row], row.copy(), {"verified": True, "record_count_matches": row["records"] == len(frame)}


def _missingness(frame: pd.DataFrame) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    rows = []
    for column in frame.columns:
        missing = int(frame[column].isna().sum())
        rows.append({
            "field": str(column),
            "missing": missing,
            "missing_rate": missing / max(len(frame), 1),
            "non_null": int(frame[column].notna().sum()),
        })
    rows.sort(key=lambda row: (row["missing_rate"], row["field"]), reverse=True)
    summary = {
        "fields_with_missing": sum(row["missing"] > 0 for row in rows),
        "total_missing": sum(row["missing"] for row in rows),
        "max_missing_rate": max((row["missing_rate"] for row in rows), default=0.0),
    }
    return rows, summary, {"verified": True, "column_count_matches": len(rows) == len(frame.columns)}


def _category_rank(frame: pd.DataFrame, params: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    dimension = _require_field(frame, params.get("dimension"), "dimension")
    measure = params.get("measure")
    aggregation = str(params.get("aggregation") or ("sum" if measure else "count"))
    top_k = max(3, min(int(params.get("top_k") or 20), 50))

    working = pd.DataFrame({"category": frame[dimension].fillna("Missing").astype(str)})
    if measure:
        measure = _require_field(frame, measure, "measure")
        working["measure"] = pd.to_numeric(frame[measure], errors="coerce")
    if aggregation == "count" or not measure:
        grouped = working.groupby("category", dropna=False).size().rename("value").to_frame()
        grouped["count"] = grouped["value"]
        source_total = int(len(working))
    elif aggregation in {"sum", "mean"}:
        grouped = working.groupby("category", dropna=False)["measure"].agg([aggregation, "count"])
        grouped = grouped.rename(columns={aggregation: "value"})
        source_total = float(working["measure"].sum(skipna=True)) if aggregation == "sum" else None
    else:
        raise ValueError(f"invalid category aggregation: {aggregation}")

    grouped = grouped.replace([np.inf, -np.inf], np.nan).dropna(subset=["value"])
    grouped = grouped.sort_values("value", ascending=False)
    total_value = float(grouped["value"].sum()) if aggregation != "mean" else None
    all_categories = int(len(grouped))
    visible = grouped.head(top_k)
    rows = []
    for rank, (category, row) in enumerate(visible.iterrows(), start=1):
        value = float(row["value"])
        rows.append({
            "rank": rank,
            "category": str(category),
            "value": safe_number(value),
            "count": int(row.get("count", 0)),
            "share": value / total_value if total_value not in (None, 0) else None,
        })
    summary = {
        "dimension": dimension,
        "measure": measure,
        "aggregation": aggregation,
        "category_count": all_categories,
        "displayed_categories": len(rows),
        "truncated": all_categories > len(rows),
        "total_value": safe_number(total_value),
        "top_category": rows[0]["category"] if rows else None,
        "top_value": rows[0]["value"] if rows else None,
        "top_share": rows[0]["share"] if rows else None,
    }
    if aggregation == "count":
        verified = int(grouped["value"].sum()) == source_total
        check = {"verified": verified, "group_count_sum": int(grouped["value"].sum()), "source_rows": source_total}
    elif aggregation == "sum":
        grouped_total = float(grouped["value"].sum())
        verified = math.isclose(grouped_total, float(source_total or 0.0), rel_tol=1e-7, abs_tol=1e-7)
        check = {"verified": verified, "group_sum": grouped_total, "source_sum": source_total}
    else:
        check = {"verified": True, "means_are_not_additive": True}
    return rows, summary, check


def _trend(frame: pd.DataFrame, params: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    time_field = _require_field(frame, params.get("time"), "time")
    measure = params.get("measure")
    aggregation = str(params.get("aggregation") or ("sum" if measure else "count"))
    group_by = params.get("group_by")
    top_groups = max(2, min(int(params.get("top_groups") or 6), 10))

    periods, granularity = _time_buckets(frame[time_field])
    working = pd.DataFrame({"period": periods})
    if measure:
        measure = _require_field(frame, measure, "measure")
        working["measure"] = pd.to_numeric(frame[measure], errors="coerce")
    if group_by:
        group_by = _require_field(frame, group_by, "group_by")
        working["group"] = frame[group_by].fillna("Missing").astype(str)
    working = working.dropna(subset=["period"])

    if group_by:
        if measure and aggregation == "sum":
            group_totals = working.groupby("group")["measure"].sum().sort_values(ascending=False)
        else:
            group_totals = working.groupby("group").size().sort_values(ascending=False)
        keep = set(group_totals.head(top_groups).index.astype(str))
        working = working[working["group"].isin(keep)]
        group_fields = ["period", "group"]
    else:
        group_fields = ["period"]

    if aggregation == "count" or not measure:
        grouped = working.groupby(group_fields, dropna=False).size().rename("value").reset_index()
        source_total = int(len(working))
        result_total = int(grouped["value"].sum())
        verified = source_total == result_total
    elif aggregation in {"sum", "mean"}:
        grouped = working.groupby(group_fields, dropna=False)["measure"].agg(aggregation).rename("value").reset_index()
        if aggregation == "sum":
            source_total = float(working["measure"].sum(skipna=True))
            result_total = float(grouped["value"].sum(skipna=True))
            verified = math.isclose(source_total, result_total, rel_tol=1e-7, abs_tol=1e-7)
        else:
            source_total = None
            result_total = None
            verified = True
    else:
        raise ValueError(f"invalid trend aggregation: {aggregation}")

    grouped = grouped.replace([np.inf, -np.inf], np.nan).dropna(subset=["value"])
    grouped = grouped.sort_values(group_fields)
    rows = []
    for _, row in grouped.iterrows():
        item = {"period": _period_scalar(row["period"]), "value": safe_number(row["value"])}
        if group_by:
            item["group"] = str(row["group"])
        rows.append(item)
    values = [safe_float(row["value"]) for row in rows]
    values = [value for value in values if value is not None]
    summary = {
        "time": time_field,
        "measure": measure,
        "aggregation": aggregation,
        "group_by": group_by,
        "granularity": granularity,
        "period_count": len({row["period"] for row in rows}),
        "series_count": len({row.get("group", "__all__") for row in rows}),
        "min_period": rows[0]["period"] if rows else None,
        "max_period": rows[-1]["period"] if rows else None,
        "max_value": safe_number(max(values)) if values else None,
        "total_value": safe_number(sum(values)) if values and aggregation != "mean" else None,
    }
    checks = {"verified": verified, "source_total": safe_number(source_total), "result_total": safe_number(result_total)}
    return rows, summary, checks


def _period_change(frame: pd.DataFrame, params: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    trend_rows, trend_summary, trend_checks = _trend(frame, {**params, "group_by": params.get("group_by")})
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in trend_rows:
        groups.setdefault(str(row.get("group", "__all__")), []).append(row)
    output: list[dict[str, Any]] = []
    for group, rows in groups.items():
        rows = sorted(rows, key=lambda item: str(item["period"]))
        previous = None
        for row in rows:
            value = safe_float(row["value"])
            if value is None:
                continue
            change = None if previous is None else value - previous
            pct_change = None if previous in (None, 0) else change / abs(previous)
            item = {"period": row["period"], "value": safe_number(value), "change": safe_number(change), "pct_change": pct_change}
            if group != "__all__":
                item["group"] = group
            output.append(item)
            previous = value
    changed = [row for row in output if row["change"] is not None]
    largest_increase = max(changed, key=lambda row: float(row["change"]), default=None)
    largest_decrease = min(changed, key=lambda row: float(row["change"]), default=None)
    summary = {
        **trend_summary,
        "largest_increase": largest_increase,
        "largest_decrease": largest_decrease,
    }
    return output, summary, trend_checks


def _distribution(frame: pd.DataFrame, params: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    field = _require_field(frame, params.get("field"), "field")
    bins = max(5, min(int(params.get("bins") or 12), 30))
    values = pd.to_numeric(frame[field], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if not len(values):
        raise ValueError(f"{field} has no numeric values")
    counts, edges = np.histogram(values.to_numpy(dtype=float), bins=bins)
    rows = []
    for index, count in enumerate(counts):
        start, end = float(edges[index]), float(edges[index + 1])
        rows.append({
            "bin_start": safe_number(start),
            "bin_end": safe_number(end),
            "label": f"{safe_number(start)}–{safe_number(end)}",
            "count": int(count),
        })
    q1, median, q3 = (float(value) for value in values.quantile([0.25, 0.5, 0.75]).tolist())
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    outlier_count = int(((values < lower) | (values > upper)).sum())
    summary = {
        "field": field,
        "n": int(len(values)),
        "min": safe_number(values.min()),
        "q1": safe_number(q1),
        "median": safe_number(median),
        "q3": safe_number(q3),
        "max": safe_number(values.max()),
        "mean": safe_number(values.mean()),
        "std": safe_number(values.std(ddof=0)),
        "skew": safe_number(values.skew()),
        "outlier_count": outlier_count,
        "bin_count": len(rows),
    }
    return rows, summary, {"verified": int(sum(counts)) == len(values), "bin_total": int(sum(counts)), "numeric_count": int(len(values))}


def _correlation(frame: pd.DataFrame, params: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    x_field = _require_field(frame, params.get("x"), "x")
    y_field = _require_field(frame, params.get("y"), "y")
    sample_size = max(50, min(int(params.get("sample") or 600), 2000))
    paired = pd.DataFrame({
        "x": pd.to_numeric(frame[x_field], errors="coerce"),
        "y": pd.to_numeric(frame[y_field], errors="coerce"),
    }).replace([np.inf, -np.inf], np.nan).dropna()
    if len(paired) < 3:
        raise ValueError("correlation requires at least three paired numeric rows")
    r = float(paired["x"].corr(paired["y"]))
    sampled = paired if len(paired) <= sample_size else paired.sample(sample_size, random_state=17)
    rows = [{"x": safe_number(row.x), "y": safe_number(row.y)} for row in sampled.itertuples(index=False)]
    summary = {
        "x": x_field,
        "y": y_field,
        "r": safe_number(r),
        "n": int(len(paired)),
        "sampled_points": int(len(rows)),
    }
    return rows, summary, {"verified": math.isfinite(r), "paired_rows": int(len(paired))}


def _join_category_rank(
    bundle: DatasetBundle,
    profile: SemanticProfile,
    operation: AnalysisOp,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    left_name = operation.table
    right_name = str(operation.params.get("right_table"))
    if left_name not in bundle.tables or right_name not in bundle.tables:
        raise ValueError("join references an unknown table")
    left = bundle.tables[left_name].frame
    right = bundle.tables[right_name].frame
    left_on = _require_field(left, operation.params.get("left_on"), "left_on")
    right_on = _require_field(right, operation.params.get("right_on"), "right_on")
    dimension = _require_field(right, operation.params.get("dimension"), "dimension")
    measure = operation.params.get("measure")
    if measure:
        measure = _require_field(left, measure, "measure")
    right_unique = bool(right[right_on].dropna().is_unique)
    left_unique = bool(left[left_on].dropna().is_unique)
    if not (right_unique or left_unique):
        raise ValueError("join rejected because neither join key is unique; aggregation grain would be ambiguous")

    right_view = right[[right_on, dimension]].copy()
    left_columns = [left_on] + ([measure] if measure else [])
    joined = left[left_columns].merge(
        right_view,
        left_on=left_on,
        right_on=right_on,
        how="inner",
        validate="many_to_one" if right_unique else "one_to_many",
    )
    if not len(joined):
        raise ValueError("join produced no matching rows")
    rows, summary, checks = _category_rank(
        joined,
        {
            "dimension": dimension,
            "measure": measure,
            "aggregation": operation.params.get("aggregation"),
            "top_k": operation.params.get("top_k"),
        },
    )
    summary.update({
        "left_table": left_name,
        "right_table": right_name,
        "left_on": left_on,
        "right_on": right_on,
        "joined_rows": int(len(joined)),
        "left_match_rate": len(joined) / max(len(left), 1),
    })
    checks.update({
        "join_key_unique_on_left": left_unique,
        "join_key_unique_on_right": right_unique,
        "joined_rows": int(len(joined)),
    })
    return rows, summary, checks


def _graph_degree(bundle: DatasetBundle, operation: AnalysisOp) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    graph_name = str(operation.params.get("graph"))
    if graph_name not in bundle.graphs:
        raise ValueError(f"unknown graph: {graph_name}")
    asset = bundle.graphs[graph_name]
    graph, label_map = _networkx_graph(asset.nodes, asset.edges)
    top_k = max(5, min(int(operation.params.get("top_k") or 20), 50))
    rows = []
    for node, degree in sorted(graph.degree, key=lambda item: item[1], reverse=True)[:top_k]:
        if graph.is_directed():
            in_degree = int(graph.in_degree(node))
            out_degree = int(graph.out_degree(node))
        else:
            in_degree = out_degree = int(degree)
        rows.append({
            "node": label_map.get(node, str(node)),
            "node_id": str(node),
            "degree": int(degree),
            "in_degree": in_degree,
            "out_degree": out_degree,
        })
    summary = {
        "graph": graph_name,
        "nodes": int(graph.number_of_nodes()),
        "edges": int(graph.number_of_edges()),
        "directed": bool(graph.is_directed()),
        "density": safe_number(nx.density(graph)),
        "displayed_nodes": len(rows),
    }
    degree_sum = sum(dict(graph.degree()).values())
    expected = 2 * graph.number_of_edges()
    return rows, summary, {"verified": degree_sum == expected, "degree_sum": degree_sum, "twice_edge_count": expected}


def _graph_structure(bundle: DatasetBundle, operation: AnalysisOp) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    graph_name = str(operation.params.get("graph"))
    if graph_name not in bundle.graphs:
        raise ValueError(f"unknown graph: {graph_name}")
    asset = bundle.graphs[graph_name]
    graph, _ = _networkx_graph(asset.nodes, asset.edges)
    undirected = graph.to_undirected()
    components = sorted((len(component) for component in nx.connected_components(undirected)), reverse=True)
    rows = [{"component_rank": index, "size": size} for index, size in enumerate(components[:20], start=1)]
    summary = {
        "graph": graph_name,
        "nodes": int(graph.number_of_nodes()),
        "edges": int(graph.number_of_edges()),
        "component_count": int(len(components)),
        "largest_component": int(components[0]) if components else 0,
        "largest_component_share": (components[0] / graph.number_of_nodes()) if components and graph.number_of_nodes() else 0.0,
        "isolates": int(nx.number_of_isolates(undirected)),
        "density": safe_number(nx.density(graph)),
        "average_clustering": safe_number(nx.average_clustering(undirected)) if graph.number_of_nodes() else 0,
    }
    return rows, summary, {"verified": sum(components) == graph.number_of_nodes(), "component_node_sum": sum(components)}


def _networkx_graph(nodes: pd.DataFrame, edges: pd.DataFrame) -> tuple[nx.Graph, dict[Any, str]]:
    source, target = _edge_fields(edges)
    directed = source is not None and target is not None
    graph: nx.Graph = nx.DiGraph() if directed else nx.Graph()
    node_id_field = _node_id_field(nodes)
    label_field = next((column for column in nodes.columns if str(column).lower() in {"label", "name", "title"}), None)
    label_map: dict[Any, str] = {}
    if node_id_field:
        for _, row in nodes.iterrows():
            node_id = row[node_id_field]
            if pd.isna(node_id):
                continue
            label = row[label_field] if label_field is not None and not pd.isna(row[label_field]) else node_id
            graph.add_node(node_id)
            label_map[node_id] = str(label)
    if source and target:
        for _, row in edges.iterrows():
            left, right = row[source], row[target]
            if pd.isna(left) or pd.isna(right):
                continue
            graph.add_edge(left, right)
            label_map.setdefault(left, str(left))
            label_map.setdefault(right, str(right))
    return graph, label_map


def _edge_fields(edges: pd.DataFrame) -> tuple[str | None, str | None]:
    columns = [str(column) for column in edges.columns]
    lower = {column.lower(): column for column in columns}
    source = next((lower[key] for key in ("source", "src", "from") if key in lower), None)
    target = next((lower[key] for key in ("target", "dst", "to") if key in lower), None)
    if source is None:
        source = next((column for column in columns if any(token in column.lower() for token in ("source", "src", "from"))), None)
    if target is None:
        target = next((column for column in columns if any(token in column.lower() for token in ("target", "dst", "to"))), None)
    return source, target


def _node_id_field(nodes: pd.DataFrame) -> str | None:
    columns = [str(column) for column in nodes.columns]
    lower = {column.lower(): column for column in columns}
    return next((lower[key] for key in ("id", "node_id", "key", "name") if key in lower), columns[0] if columns else None)


def _time_buckets(series: pd.Series) -> tuple[pd.Series, str]:
    numeric = pd.to_numeric(series, errors="coerce")
    numeric_valid = numeric.dropna()
    current_year = pd.Timestamp.now().year
    if len(numeric_valid) and float((numeric_valid.between(1800, current_year + 5) & ((numeric_valid % 1).abs() < 1e-9)).mean()) >= 0.9:
        return numeric.round().astype("Int64"), "year"

    parsed = pd.to_datetime(series, errors="coerce")
    valid = parsed.dropna()
    if not len(valid):
        raise ValueError("temporal field could not be parsed")
    span_days = max((valid.max() - valid.min()).days, 0)
    if span_days > 730:
        return parsed.dt.year.astype("Int64"), "year"
    if span_days > 90:
        return parsed.dt.to_period("M").astype(str).replace("NaT", None), "month"
    return parsed.dt.date.astype("string").replace("NaT", None), "day"


def _period_scalar(value: Any) -> Any:
    if value is pd.NA or value is None:
        return None
    if hasattr(value, "item"):
        try:
            value = value.item()
        except Exception:
            pass
    return int(value) if isinstance(value, (int, np.integer)) else str(value)


def _require_field(frame: pd.DataFrame, value: Any, label: str) -> str:
    if value is None:
        raise ValueError(f"missing required parameter: {label}")
    field = str(value)
    if field not in frame.columns:
        raise ValueError(f"unknown {label} field: {field}")
    return field


def _input_fingerprint(bundle: DatasetBundle, operation: AnalysisOp) -> dict[str, Any]:
    if operation.op.startswith("graph_"):
        graph_name = str(operation.params.get("graph"))
        asset = bundle.graphs.get(graph_name)
        return {
            "graph": graph_name,
            "nodes": int(len(asset.nodes)) if asset else None,
            "edges": int(len(asset.edges)) if asset else None,
        }
    if operation.table and operation.table in bundle.tables:
        frame = bundle.tables[operation.table].frame
        return {"table": operation.table, "shape": list(frame.shape), "columns": [str(column) for column in frame.columns]}
    return {}
