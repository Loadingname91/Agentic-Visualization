from __future__ import annotations

import json
from collections import defaultdict
from typing import Any

import numpy as np
import plotly.graph_objects as go

from .models import AnalysisResult, ChartSpec, Fact, KnowledgePack, StoryPlan
from .utils import format_number, humanize_field, json_safe, safe_float


# Colorblind-safe Okabe–Ito core, ordered for narrative charts (trend → rank → alert).
PALETTE = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#332288"]
BAR_SEQUENTIAL = ["#08306B", "#08519C", "#2171B5", "#4292C6", "#6BAED6", "#9ECAE1", "#C6DBEF", "#DEEBF7"]
FILL_RGBA = [
    "rgba(0,114,178,0.16)",
    "rgba(230,159,0,0.16)",
    "rgba(0,158,115,0.16)",
    "rgba(213,94,0,0.16)",
    "rgba(204,121,167,0.16)",
    "rgba(86,180,233,0.16)",
    "rgba(240,228,66,0.18)",
    "rgba(51,34,136,0.16)",
]


def build_chart_specs(
    story: StoryPlan,
    facts: list[Fact],
    results: list[AnalysisResult],
    knowledge: KnowledgePack,
) -> list[ChartSpec]:
    fact_map = {fact.id: fact for fact in facts}
    result_map = {result.id: result for result in results}
    charts: list[ChartSpec] = []
    used_results: set[str] = set()

    for section in story.sections:
        section_facts = [fact_map[fact_id] for fact_id in section.fact_ids if fact_id in fact_map]
        if not section_facts:
            continue
        result_id = next((fact.analysis_id for fact in section_facts if fact.analysis_id in result_map), None)
        if not result_id or result_id in used_results:
            continue
        result = result_map[result_id]
        spec = _chart_from_result(result, section.title, section_facts)
        if spec:
            spec.id = f"C{len(charts)+1:03d}"
            charts.append(_apply_chart_rules(spec))
            used_results.add(result_id)

    # Add high-value analyses not represented by the selected story when the
    # report would otherwise be too sparse.
    priority = ["trend", "category_rank", "join_category_rank", "graph_degree", "correlation", "distribution", "missingness", "graph_structure"]
    for op in priority:
        if len(charts) >= 5:
            break
        for result in results:
            if result.op != op or result.id in used_results or result.status not in {"ok", "warning"}:
                continue
            linked_facts = [fact for fact in facts if fact.analysis_id == result.id]
            spec = _chart_from_result(result, _default_title(result), linked_facts)
            if spec:
                spec.id = f"C{len(charts)+1:03d}"
                charts.append(_apply_chart_rules(spec))
                used_results.add(result.id)
                break
    return charts[:5]


def _chart_from_result(result: AnalysisResult, section_title: str, facts: list[Fact]) -> ChartSpec | None:
    if not result.rows:
        return None
    fact_ids = [fact.id for fact in facts]
    question_ids = sorted({qid for fact in facts for qid in fact.question_ids} | set(result.question_ids))
    subtitle = facts[0].statement if facts else _default_subtitle(result)

    if result.op == "trend":
        return _trend_chart(result, section_title, subtitle, fact_ids, question_ids)
    if result.op == "period_change":
        return _change_chart(result, section_title, subtitle, fact_ids, question_ids)
    if result.op in {"category_rank", "join_category_rank"}:
        return _rank_chart(result, section_title, subtitle, fact_ids, question_ids)
    if result.op == "distribution":
        return _distribution_chart(result, section_title, subtitle, fact_ids, question_ids)
    if result.op == "correlation":
        return _correlation_chart(result, section_title, subtitle, fact_ids, question_ids)
    if result.op == "graph_degree":
        return _graph_degree_chart(result, section_title, subtitle, fact_ids, question_ids)
    if result.op == "graph_structure":
        return _graph_structure_chart(result, section_title, subtitle, fact_ids, question_ids)
    if result.op == "missingness":
        return _missingness_chart(result, section_title, subtitle, fact_ids, question_ids)
    return None


def _trend_chart(result: AnalysisResult, title: str, subtitle: str, fact_ids: list[str], question_ids: list[str]) -> ChartSpec:
    rows = result.rows
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get("group", "Overall"))].append(row)
    figure = go.Figure()
    for index, (group, group_rows) in enumerate(grouped.items()):
        group_rows = sorted(group_rows, key=lambda row: str(row["period"]))
        x = [row["period"] for row in group_rows]
        y = [row["value"] for row in group_rows]
        color = PALETTE[index % len(PALETTE)]
        show_text = len(group_rows) <= 16 and len(grouped) <= 3
        figure.add_trace(
            go.Scatter(
                x=x,
                y=y,
                mode="lines+markers+text" if show_text else "lines+markers",
                name=group,
                line={"width": 3.2, "color": color, "shape": "spline", "smoothing": 0.55},
                marker={
                    "size": 8,
                    "color": color,
                    "line": {"width": 1.5, "color": "#ffffff"},
                },
                fill="tozeroy" if len(grouped) == 1 else None,
                fillcolor=FILL_RGBA[index % len(FILL_RGBA)] if len(grouped) == 1 else None,
                text=[format_number(value) for value in y] if show_text else None,
                textposition="top center",
                textfont={"size": 11, "color": "#1f2933"},
                hovertemplate=("%{x}<br>" + (f"{group}<br>" if group != "Overall" else "") + "%{y:,.3~g}<extra></extra>"),
            )
        )
    layout = _base_layout(
        x_title=str(result.summary.get("time") or "Period"),
        y_title=_measure_title(result.summary),
        height=390,
    )
    if result.summary.get("granularity") in {"year", "month", "day"}:
        layout["xaxis"]["rangeslider"] = {"visible": len({row["period"] for row in rows}) > 12, "thickness": 0.08}
    figure.update_layout(**layout)
    return ChartSpec(
        id="",
        title=title,
        subtitle=subtitle,
        chart_type="line",
        analysis_id=result.id,
        fact_ids=fact_ids,
        question_ids=question_ids,
        rows=rows,
        x="period",
        y="value",
        color="group" if len(grouped) > 1 else None,
        show_values=len(rows) <= 20,
        figure=_figure_json(figure),
        metadata={"series_count": len(grouped)},
    )


def _change_chart(result: AnalysisResult, title: str, subtitle: str, fact_ids: list[str], question_ids: list[str]) -> ChartSpec:
    rows = [row for row in result.rows if row.get("change") is not None]
    rows = sorted(rows, key=lambda row: abs(float(row.get("change") or 0)), reverse=True)[:14]
    rows = list(reversed(rows))
    labels = [f"{row.get('group') + ' · ' if row.get('group') else ''}{row['period']}" for row in rows]
    values = [row["change"] for row in rows]
    colors = [PALETTE[2] if float(value) >= 0 else PALETTE[3] for value in values]
    figure = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker={"color": colors, "line": {"width": 0}, "cornerradius": 4},
            text=[format_number(value) for value in values],
            textposition="outside",
            textfont={"size": 11, "color": "#1f2933"},
            cliponaxis=False,
            hovertemplate="%{y}<br>Change: %{x:,.3~g}<extra></extra>",
        )
    )
    figure.update_layout(**_base_layout(x_title="Adjacent change", y_title="Period", height=max(330, 26 * len(rows) + 90)))
    return ChartSpec(
        id="",
        title=title,
        subtitle=subtitle,
        chart_type="change_bar",
        analysis_id=result.id,
        fact_ids=fact_ids,
        question_ids=question_ids,
        rows=rows,
        x="change",
        y="period",
        orientation="horizontal",
        show_values=True,
        top_k=14,
        disclosure="Shows the largest absolute adjacent changes when more than 14 changes exist.",
        figure=_figure_json(figure),
    )


def _rank_chart(result: AnalysisResult, title: str, subtitle: str, fact_ids: list[str], question_ids: list[str]) -> ChartSpec:
    rows = result.rows[:15]
    display = list(reversed(rows))
    n = max(len(display), 1)
    colors = [BAR_SEQUENTIAL[min(len(BAR_SEQUENTIAL) - 1, int((n - 1 - i) * (len(BAR_SEQUENTIAL) - 1) / max(n - 1, 1)))] for i in range(n)]
    figure = go.Figure(
        go.Bar(
            x=[row["value"] for row in display],
            y=[row["category"] for row in display],
            orientation="h",
            marker={"color": colors, "line": {"width": 0}, "cornerradius": 4},
            text=[format_number(row["value"]) for row in display],
            textposition="outside",
            textfont={"size": 11, "color": "#1f2933"},
            cliponaxis=False,
            customdata=[[row.get("share"), row.get("count")] for row in display],
            hovertemplate="%{y}<br>Value: %{x:,.3~g}<br>Share: %{customdata[0]:.1%}<br>Records: %{customdata[1]:,}<extra></extra>",
        )
    )
    figure.update_layout(**_base_layout(
        x_title=_measure_title(result.summary),
        y_title=str(result.summary.get("dimension") or "Category"),
        height=max(360, 28 * len(display) + 100),
    ))
    disclosure = ""
    if result.summary.get("truncated") or len(result.rows) > len(rows):
        disclosure = f"Shows the top {len(rows)} of {result.summary.get('category_count', len(result.rows))} categories; totals and shares use all categories."
    return ChartSpec(
        id="",
        title=title,
        subtitle=subtitle,
        chart_type="bar",
        analysis_id=result.id,
        fact_ids=fact_ids,
        question_ids=question_ids,
        rows=result.rows,
        x="value",
        y="category",
        orientation="horizontal",
        show_values=True,
        top_k=len(rows),
        disclosure=disclosure,
        figure=_figure_json(figure),
        metadata={"category_count": result.summary.get("category_count"), "supports_share": True},
    )


def _distribution_chart(result: AnalysisResult, title: str, subtitle: str, fact_ids: list[str], question_ids: list[str]) -> ChartSpec:
    rows = result.rows
    figure = go.Figure(
        go.Bar(
            x=[row["label"] for row in rows],
            y=[row["count"] for row in rows],
            marker={"color": PALETTE[1], "line": {"width": 0}, "cornerradius": 3},
            text=[format_number(row["count"]) for row in rows],
            textposition="outside",
            textfont={"size": 11, "color": "#1f2933"},
            cliponaxis=False,
            hovertemplate="%{x}<br>Records: %{y:,}<extra></extra>",
        )
    )
    figure.update_layout(**_base_layout(x_title=str(result.summary.get("field") or "Value bin"), y_title="Records", height=380))
    return ChartSpec(
        id="",
        title=title,
        subtitle=subtitle,
        chart_type="histogram",
        analysis_id=result.id,
        fact_ids=fact_ids,
        question_ids=question_ids,
        rows=rows,
        x="label",
        y="count",
        show_values=True,
        disclosure=f"Distribution uses {result.summary.get('bin_count', len(rows))} equal-width bins; outliers are defined with the 1.5×IQR rule.",
        figure=_figure_json(figure),
    )


def _correlation_chart(result: AnalysisResult, title: str, subtitle: str, fact_ids: list[str], question_ids: list[str]) -> ChartSpec:
    rows = result.rows
    x = np.array([float(row["x"]) for row in rows], dtype=float)
    y = np.array([float(row["y"]) for row in rows], dtype=float)
    figure = go.Figure(
        go.Scatter(
            x=x,
            y=y,
            mode="markers",
            marker={
                "color": PALETTE[0],
                "size": 8,
                "opacity": 0.72,
                "line": {"width": 0.6, "color": "#ffffff"},
            },
            hovertemplate="x: %{x:,.3~g}<br>y: %{y:,.3~g}<extra></extra>",
            name="Records",
        )
    )
    if len(x) >= 3 and np.nanstd(x) > 0:
        slope, intercept = np.polyfit(x, y, 1)
        x_line = np.array([np.nanmin(x), np.nanmax(x)])
        figure.add_trace(
            go.Scatter(
                x=x_line,
                y=slope * x_line + intercept,
                mode="lines",
                line={"color": PALETTE[3], "width": 3, "dash": "dash"},
                name="Linear fit",
                hoverinfo="skip",
            )
        )
    figure.update_layout(**_base_layout(
        x_title=str(result.summary.get("x") or "x"),
        y_title=str(result.summary.get("y") or "y"),
        height=410,
    ))
    return ChartSpec(
        id="",
        title=title,
        subtitle=subtitle,
        chart_type="scatter",
        analysis_id=result.id,
        fact_ids=fact_ids,
        question_ids=question_ids,
        rows=rows,
        x="x",
        y="y",
        show_values=False,
        disclosure=f"Displays {len(rows)} sampled points from {result.summary.get('n')} paired records; the dashed line is descriptive, not causal.",
        figure=_figure_json(figure),
    )


def _graph_degree_chart(result: AnalysisResult, title: str, subtitle: str, fact_ids: list[str], question_ids: list[str]) -> ChartSpec:
    rows = result.rows[:15]
    display = list(reversed(rows))
    figure = go.Figure(
        go.Bar(
            x=[row["degree"] for row in display],
            y=[row["node"] for row in display],
            orientation="h",
            marker={"color": PALETTE[4], "line": {"width": 0}, "cornerradius": 4},
            text=[format_number(row["degree"]) for row in display],
            textposition="outside",
            textfont={"size": 11, "color": "#1f2933"},
            cliponaxis=False,
            customdata=[[row.get("in_degree"), row.get("out_degree")] for row in display],
            hovertemplate="%{y}<br>Total degree: %{x:,}<br>In: %{customdata[0]:,}<br>Out: %{customdata[1]:,}<extra></extra>",
        )
    )
    figure.update_layout(**_base_layout(x_title="Incident relationships", y_title="Node", height=max(360, 28 * len(display) + 100)))
    return ChartSpec(
        id="",
        title=title,
        subtitle=subtitle,
        chart_type="bar",
        analysis_id=result.id,
        fact_ids=fact_ids,
        question_ids=question_ids,
        rows=result.rows,
        x="degree",
        y="node",
        orientation="horizontal",
        show_values=True,
        top_k=len(rows),
        disclosure=f"Shows the {len(rows)} highest-degree nodes.",
        figure=_figure_json(figure),
    )


def _graph_structure_chart(result: AnalysisResult, title: str, subtitle: str, fact_ids: list[str], question_ids: list[str]) -> ChartSpec:
    rows = result.rows[:15]
    figure = go.Figure(
        go.Bar(
            x=[str(row["component_rank"]) for row in rows],
            y=[row["size"] for row in rows],
            marker={"color": PALETTE[2], "line": {"width": 0}, "cornerradius": 3},
            text=[format_number(row["size"]) for row in rows],
            textposition="outside",
            textfont={"size": 11, "color": "#1f2933"},
            cliponaxis=False,
            hovertemplate="Component %{x}<br>Nodes: %{y:,}<extra></extra>",
        )
    )
    figure.update_layout(**_base_layout(x_title="Component rank", y_title="Nodes", height=360))
    return ChartSpec(
        id="",
        title=title,
        subtitle=subtitle,
        chart_type="bar",
        analysis_id=result.id,
        fact_ids=fact_ids,
        question_ids=question_ids,
        rows=result.rows,
        x="component_rank",
        y="size",
        show_values=True,
        disclosure="Connected components are computed on an undirected view of the graph.",
        figure=_figure_json(figure),
    )


def _missingness_chart(result: AnalysisResult, title: str, subtitle: str, fact_ids: list[str], question_ids: list[str]) -> ChartSpec:
    nonzero = [row for row in result.rows if float(row.get("missing_rate") or 0) > 0]
    rows = (nonzero or result.rows[:8])[:12]
    display = list(reversed(rows))
    figure = go.Figure(
        go.Bar(
            x=[row["missing_rate"] for row in display],
            y=[row["field"] for row in display],
            orientation="h",
            marker={"color": PALETTE[3], "line": {"width": 0}, "cornerradius": 4},
            text=[format_number(row["missing_rate"], percent=True) for row in display],
            textposition="outside",
            textfont={"size": 11, "color": "#1f2933"},
            cliponaxis=False,
            hovertemplate="%{y}<br>Missing: %{x:.1%}<extra></extra>",
        )
    )
    layout = _base_layout(x_title="Missing rate", y_title="Field", height=max(330, 28 * len(display) + 100))
    layout["xaxis"]["tickformat"] = ".0%"
    figure.update_layout(**layout)
    return ChartSpec(
        id="",
        title=title,
        subtitle=subtitle,
        chart_type="bar",
        analysis_id=result.id,
        fact_ids=fact_ids,
        question_ids=question_ids,
        rows=result.rows,
        x="missing_rate",
        y="field",
        orientation="horizontal",
        show_values=True,
        top_k=len(rows),
        disclosure="Fields with non-zero missingness are prioritized.",
        figure=_figure_json(figure),
    )


def _apply_chart_rules(spec: ChartSpec) -> ChartSpec:
    issues: list[str] = []
    if spec.chart_type == "bar" and spec.y == "category":
        max_label = max((len(str(row.get("category", ""))) for row in spec.rows), default=0)
        if max_label > 18 and spec.orientation != "horizontal":
            spec.orientation = "horizontal"
            issues.append("long labels forced horizontal orientation")
    if spec.chart_type == "bar" and len(spec.rows) > 15 and not spec.top_k:
        spec.top_k = 15
        issues.append("top-k applied for readability")
    if spec.chart_type in {"bar", "histogram", "change_bar"} and not spec.show_values:
        spec.show_values = True
        issues.append("direct values enabled")
    spec.metadata["rule_adjustments"] = issues
    return spec


def _base_layout(*, x_title: str, y_title: str, height: int) -> dict[str, Any]:
    return {
        "template": None,
        "height": height,
        "margin": {"l": 88, "r": 56, "t": 28, "b": 64},
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(255,255,255,0.55)",
        "font": {
            "family": 'Avenir Next, Segoe UI, Candara, Calibri, sans-serif',
            "size": 12,
            "color": "#1f2933",
        },
        "hoverlabel": {
            "bgcolor": "#1f2933",
            "bordercolor": "#1f2933",
            "font": {"family": 'Avenir Next, Segoe UI, sans-serif', "size": 12, "color": "#f5f7fa"},
        },
        "xaxis": {
            "title": {"text": x_title, "font": {"size": 12, "color": "#52606d"}},
            "showgrid": True,
            "gridcolor": "rgba(31,41,51,0.08)",
            "zeroline": True,
            "zerolinecolor": "rgba(31,41,51,0.22)",
            "zerolinewidth": 1,
            "linecolor": "rgba(31,41,51,0.18)",
            "tickfont": {"size": 11, "color": "#52606d"},
            "automargin": True,
        },
        "yaxis": {
            "title": {"text": y_title, "font": {"size": 12, "color": "#52606d"}},
            "showgrid": False,
            "linecolor": "rgba(31,41,51,0.18)",
            "tickfont": {"size": 11, "color": "#52606d"},
            "automargin": True,
        },
        "legend": {
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.08,
            "xanchor": "left",
            "x": 0,
            "bgcolor": "rgba(0,0,0,0)",
            "font": {"size": 11},
        },
        "hovermode": "closest",
        "showlegend": True,
        "bargap": 0.28,
    }


def _figure_json(figure: go.Figure) -> dict[str, Any]:
    payload = figure.to_plotly_json()
    # Plotly may include ndarray objects; JSON round-trip converts them to
    # ordinary lists using Plotly's encoder.
    return json.loads(json.dumps(payload, cls=__import__("plotly").utils.PlotlyJSONEncoder))


def _measure_title(summary: dict[str, Any]) -> str:
    measure = summary.get("measure")
    aggregation = str(summary.get("aggregation") or "count")
    if not measure:
        return "Records"
    return f"{aggregation.title()} of {humanize_field(measure)}"


def _default_title(result: AnalysisResult) -> str:
    return {
        "trend": "How the result changes over time",
        "period_change": "Where the largest changes occur",
        "category_rank": "Leading categories",
        "join_category_rank": "Cross-table category comparison",
        "distribution": "Distribution of the main measure",
        "correlation": "Relationship between measures",
        "graph_degree": "Most connected nodes",
        "graph_structure": "Connected-component structure",
        "missingness": "Data completeness by field",
    }.get(result.op, "Evidence view")


def _default_subtitle(result: AnalysisResult) -> str:
    return f"Deterministically computed from analysis {result.id}; values are linked to the evidence table below."
