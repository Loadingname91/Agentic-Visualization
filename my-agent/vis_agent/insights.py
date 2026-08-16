from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

from .models import AnalysisResult, CoverageEntry, Fact, Question, SemanticProfile
from .utils import format_number, humanize_field, safe_float, safe_number


def discover_insights(
    results: list[AnalysisResult],
    questions: list[Question],
    profile: SemanticProfile,
    *,
    max_selected: int = 7,
) -> tuple[list[Fact], list[str], list[CoverageEntry]]:
    facts: list[Fact] = []
    for result in results:
        if result.status not in {"ok", "warning"} or not result.verification.get("verified"):
            continue
        facts.extend(_facts_from_result(result, profile, start_index=len(facts) + 1))

    # Reassign stable sequential IDs after all specialist passes.
    for index, fact in enumerate(facts, start=1):
        fact.id = f"F{index:03d}"

    selected = _select_diverse_facts(facts, questions, max_selected=max_selected)
    selected_ids = [fact.id for fact in selected]
    coverage = _coverage(questions, facts)
    return facts, selected_ids, coverage


def answered_question_ids(coverage: list[CoverageEntry]) -> set[str]:
    return {entry.question_id for entry in coverage if entry.answered}


def _facts_from_result(result: AnalysisResult, profile: SemanticProfile, *, start_index: int) -> list[Fact]:
    handlers = {
        "profile_table": _profile_facts,
        "missingness": _missing_facts,
        "category_rank": _category_facts,
        "join_category_rank": _category_facts,
        "trend": _trend_facts,
        "period_change": _change_facts,
        "distribution": _distribution_facts,
        "correlation": _correlation_facts,
        "graph_degree": _graph_degree_facts,
        "graph_structure": _graph_structure_facts,
    }
    handler = handlers.get(result.op)
    if not handler:
        return []
    facts = handler(result, profile)
    for offset, fact in enumerate(facts):
        fact.id = f"F{start_index + offset:03d}"
    return facts


def _profile_facts(result: AnalysisResult, profile: SemanticProfile) -> list[Fact]:
    if not result.rows:
        return []
    row = result.rows[0]
    records, fields = int(row.get("records", 0)), int(row.get("fields", 0))
    table = result.table or "dataset"
    # This statement becomes the report subtitle, so avoid echoing a raw table
    # slug when the dataset has nothing to disambiguate against.
    subject_phrase = "This dataset" if len(profile.tables) <= 1 else f"The {humanize_field(table)} table"
    facts = [
        _fact(
            result,
            kind="scale",
            title=f"{format_number(records)} records across {format_number(fields)} fields",
            statement=f"{subject_phrase} contains {format_number(records)} records and {format_number(fields)} fields.",
            value={"records": records, "fields": fields},
            unit="records",
            subject=table,
            fields=[],
            score=0.86,
            rows=[row],
            tags=["context", "scale"],
        )
    ]
    duplicates = int(row.get("duplicate_rows", 0))
    missing = int(row.get("missing_cells", 0))
    facts.append(
        _fact(
            result,
            kind="quality",
            title="Data-quality checks are explicit",
            statement=f"The table contains {format_number(duplicates)} duplicate rows and {format_number(missing)} missing cells.",
            value={"duplicate_rows": duplicates, "missing_cells": missing},
            unit="cells/rows",
            subject=table,
            fields=[],
            score=0.7 if duplicates or missing else 0.58,
            rows=[row],
            tags=["quality", "methodology"],
        )
    )
    return facts


def _missing_facts(result: AnalysisResult, profile: SemanticProfile) -> list[Fact]:
    if not result.rows:
        return []
    top = result.rows[0]
    total = int(result.summary.get("total_missing", 0))
    field_count = int(result.summary.get("fields_with_missing", 0))
    max_rate = float(result.summary.get("max_missing_rate", 0.0) or 0.0)
    if total:
        statement = (
            f"Missing data affects {format_number(field_count)} fields; {humanize_field(top['field'])} has the highest missing rate at "
            f"{format_number(max_rate, percent=True)}."
        )
        title = f"Missingness peaks in {humanize_field(top['field'])}"
    else:
        statement = "No missing cells were detected in the analyzed table."
        title = "The analyzed table is complete"
    return [
        _fact(
            result,
            kind="quality",
            title=title,
            statement=statement,
            value={"total_missing": total, "max_missing_rate": max_rate},
            unit="missing values",
            subject=str(top.get("field")),
            fields=[str(top.get("field"))],
            score=0.76,
            rows=result.rows[:5],
            tags=["quality", "missingness"],
        )
    ]


def _category_facts(result: AnalysisResult, profile: SemanticProfile) -> list[Fact]:
    rows = result.rows
    if not rows:
        return []
    summary = result.summary
    top = rows[0]
    dimension = str(summary.get("dimension") or "category")
    measure = summary.get("measure")
    aggregation = str(summary.get("aggregation") or "count")
    unit = _field_unit(profile, result.table, str(measure)) if measure else "records"
    share = safe_float(top.get("share"))
    statement = f"{top['category']} ranks first on {dimension} with {format_number(top['value'])}"
    if unit:
        statement += f" {unit}"
    if share is not None:
        statement += f", representing {format_number(share, percent=True)} of the total"
    statement += "."
    facts = [
        _fact(
            result,
            kind="ranking",
            title=f"{top['category']} leads {dimension}",
            statement=statement,
            value=top["value"],
            unit=unit,
            subject=str(top["category"]),
            fields=[dimension] + ([str(measure)] if measure else []),
            score=0.93,
            rows=rows[:3],
            tags=["ranking", "category", aggregation],
        )
    ]
    if len(rows) >= 2:
        first, second = safe_float(rows[0]["value"]), safe_float(rows[1]["value"])
        if first is not None and second is not None:
            gap = first - second
            facts.append(
                _fact(
                    result,
                    kind="comparison",
                    title=f"The lead over second place is {format_number(gap)}",
                    statement=f"{rows[0]['category']} exceeds {rows[1]['category']} by {format_number(gap)} {unit or 'units'}.",
                    value=gap,
                    unit=unit,
                    subject=f"{rows[0]['category']} vs {rows[1]['category']}",
                    fields=[dimension] + ([str(measure)] if measure else []),
                    score=0.79,
                    rows=rows[:2],
                    tags=["comparison", "gap"],
                )
            )
    top_shares = [safe_float(row.get("share")) or 0.0 for row in rows[:3]]
    if top_shares and sum(top_shares) > 0:
        concentration = sum(top_shares)
        facts.append(
            _fact(
                result,
                kind="concentration",
                title=f"The top three account for {format_number(concentration, percent=True)}",
                statement=f"The three leading {dimension} groups account for {format_number(concentration, percent=True)} of the aggregated total.",
                value=concentration,
                unit="share",
                subject=dimension,
                fields=[dimension],
                score=0.74,
                rows=rows[:3],
                tags=["concentration", "share"],
            )
        )
    return facts


def _trend_facts(result: AnalysisResult, profile: SemanticProfile) -> list[Fact]:
    rows = result.rows
    if not rows:
        return []
    summary = result.summary
    measure = summary.get("measure")
    unit = _field_unit(profile, result.table, str(measure)) if measure else "records"
    group_by = summary.get("group_by")
    facts: list[Fact] = []

    if not group_by:
        numeric = [(row, safe_float(row.get("value"))) for row in rows]
        numeric = [(row, value) for row, value in numeric if value is not None]
        if not numeric:
            return []
        peak_row, peak_value = max(numeric, key=lambda item: item[1])
        low_row, low_value = min(numeric, key=lambda item: item[1])
        facts.append(
            _fact(
                result,
                kind="temporal_peak",
                title=(
                    f"{humanize_field(measure) if measure else 'Record count'} peaks at "
                    f"{format_number(peak_value)} in {peak_row['period']}"
                ),
                statement=f"The series reaches its highest value in {peak_row['period']} at {format_number(peak_value)} {unit or 'units'}.",
                value=peak_value,
                unit=unit,
                subject=str(peak_row["period"]),
                fields=[str(summary.get("time"))] + ([str(measure)] if measure else []),
                score=0.94,
                rows=[peak_row, low_row],
                tags=["temporal", "peak"],
            )
        )
        first, last = numeric[0], numeric[-1]
        change = last[1] - first[1]
        pct = None if first[1] == 0 else change / abs(first[1])
        direction = "increases" if change > 0 else "decreases" if change < 0 else "is unchanged"
        pct_text = f" ({format_number(pct, percent=True)})" if pct is not None else ""
        facts.append(
            _fact(
                result,
                kind="temporal_change",
                title=f"The series {direction} from start to finish",
                statement=(
                    f"The value moves from {format_number(first[1])} in {first[0]['period']} to "
                    f"{format_number(last[1])} in {last[0]['period']}, a change of {format_number(change)}{pct_text}."
                ),
                value={"absolute_change": safe_number(change), "percent_change": pct},
                unit=unit,
                subject=str(summary.get("time")),
                fields=[str(summary.get("time"))] + ([str(measure)] if measure else []),
                score=0.88,
                rows=[first[0], last[0]],
                tags=["temporal", "change"],
            )
        )
    else:
        totals: dict[str, float] = defaultdict(float)
        for row in rows:
            value = safe_float(row.get("value"))
            if value is not None:
                totals[str(row.get("group"))] += value
        if totals:
            leading_group, leading_value = max(totals.items(), key=lambda item: item[1])
            facts.append(
                _fact(
                    result,
                    kind="group_trend",
                    title=f"{leading_group} contributes the largest series total",
                    statement=f"Across the displayed periods, {leading_group} has the largest aggregated value at {format_number(leading_value)} {unit or 'units'}.",
                    value=leading_value,
                    unit=unit,
                    subject=leading_group,
                    fields=[str(summary.get("time")), str(group_by)] + ([str(measure)] if measure else []),
                    score=0.81,
                    rows=[row for row in rows if str(row.get("group")) == leading_group][:5],
                    tags=["temporal", "group", "comparison"],
                )
            )
    return facts


def _change_facts(result: AnalysisResult, profile: SemanticProfile) -> list[Fact]:
    facts: list[Fact] = []
    summary = result.summary
    unit = _field_unit(profile, result.table, str(summary.get("measure"))) if summary.get("measure") else "records"
    increase = summary.get("largest_increase")
    decrease = summary.get("largest_decrease")
    if isinstance(increase, dict) and increase.get("change") is not None:
        group = f" for {increase['group']}" if increase.get("group") else ""
        facts.append(
            _fact(
                result,
                kind="largest_increase",
                title=f"The largest increase arrives in {increase['period']}",
                statement=f"The largest adjacent increase is {format_number(increase['change'])} {unit or 'units'} in {increase['period']}{group}.",
                value=increase["change"],
                unit=unit,
                subject=str(increase.get("group") or increase["period"]),
                fields=[str(summary.get("time"))],
                score=0.86,
                rows=[increase],
                tags=["temporal", "change", "exception"],
            )
        )
    if isinstance(decrease, dict) and safe_float(decrease.get("change")) is not None and float(decrease["change"]) < 0:
        group = f" for {decrease['group']}" if decrease.get("group") else ""
        facts.append(
            _fact(
                result,
                kind="largest_decrease",
                title=f"The sharpest decline arrives in {decrease['period']}",
                statement=f"The largest adjacent decline is {format_number(decrease['change'])} {unit or 'units'} in {decrease['period']}{group}.",
                value=decrease["change"],
                unit=unit,
                subject=str(decrease.get("group") or decrease["period"]),
                fields=[str(summary.get("time"))],
                score=0.83,
                rows=[decrease],
                tags=["temporal", "decline", "exception"],
            )
        )
    return facts


def _distribution_facts(result: AnalysisResult, profile: SemanticProfile) -> list[Fact]:
    summary = result.summary
    field = str(summary.get("field"))
    unit = _field_unit(profile, result.table, field)
    median = summary.get("median")
    q1, q3 = summary.get("q1"), summary.get("q3")
    skew = safe_float(summary.get("skew"))
    outliers = int(summary.get("outlier_count", 0))
    facts = [
        _fact(
            result,
            kind="distribution",
            title=f"The median {field} is {format_number(median)}",
            statement=f"The middle half of {field} ranges from {format_number(q1)} to {format_number(q3)}, with a median of {format_number(median)} {unit or 'units'}.",
            value={"q1": q1, "median": median, "q3": q3},
            unit=unit,
            subject=field,
            fields=[field],
            score=0.7,
            rows=result.rows[:5],
            tags=["distribution", "range"],
        )
    ]
    if skew is not None and abs(skew) >= 0.6:
        direction = "right-skewed" if skew > 0 else "left-skewed"
        facts.append(
            _fact(
                result,
                kind="distribution_shape",
                title=f"{field} is {direction}",
                statement=f"The distribution of {field} is {direction} (skew {format_number(skew)}) and contains {format_number(outliers)} IQR-defined outliers.",
                value={"skew": skew, "outliers": outliers},
                unit=None,
                subject=field,
                fields=[field],
                score=0.72,
                rows=result.rows[:5],
                tags=["distribution", "exception"],
            )
        )
    return facts


def _correlation_facts(result: AnalysisResult, profile: SemanticProfile) -> list[Fact]:
    summary = result.summary
    r = safe_float(summary.get("r"))
    if r is None:
        return []
    magnitude = abs(r)
    strength = "strong" if magnitude >= 0.7 else "moderate" if magnitude >= 0.4 else "weak"
    direction = "positive" if r > 0 else "negative" if r < 0 else "negligible"
    x, y = str(summary.get("x")), str(summary.get("y"))
    return [
        _fact(
            result,
            kind="correlation",
            title=f"{x} and {y} have a {strength} {direction} association",
            statement=f"Across {format_number(summary.get('n'))} paired records, {x} and {y} have a {strength} {direction} correlation (r={format_number(r)}); this does not establish causation.",
            value=r,
            unit="correlation coefficient",
            subject=f"{x} vs {y}",
            fields=[x, y],
            score=0.62 + min(magnitude, 1.0) * 0.25,
            rows=result.rows[:8],
            tags=["relationship", "correlation"],
        )
    ]


def _graph_degree_facts(result: AnalysisResult, profile: SemanticProfile) -> list[Fact]:
    if not result.rows:
        return []
    top = result.rows[0]
    return [
        _fact(
            result,
            kind="graph_hub",
            title=f"{top['node']} is the most connected node",
            statement=f"{top['node']} has the highest total degree with {format_number(top['degree'])} incident relationships.",
            value=top["degree"],
            unit="relationships",
            subject=str(top["node"]),
            fields=[],
            score=0.95,
            rows=result.rows[:5],
            tags=["graph", "hub", "ranking"],
        )
    ]


def _graph_structure_facts(result: AnalysisResult, profile: SemanticProfile) -> list[Fact]:
    summary = result.summary
    share = safe_float(summary.get("largest_component_share")) or 0.0
    return [
        _fact(
            result,
            kind="graph_structure",
            title=f"The graph contains {format_number(summary.get('component_count'))} connected components",
            statement=(
                f"The largest connected component contains {format_number(summary.get('largest_component'))} nodes "
                f"({format_number(share, percent=True)} of all nodes), while {format_number(summary.get('isolates'))} nodes are isolated."
            ),
            value={"components": summary.get("component_count"), "largest_share": share, "isolates": summary.get("isolates")},
            unit="nodes",
            subject=str(summary.get("graph")),
            fields=[],
            score=0.82,
            rows=result.rows[:5],
            tags=["graph", "components", "structure"],
        )
    ]


def _fact(
    result: AnalysisResult,
    *,
    kind: str,
    title: str,
    statement: str,
    value: Any,
    unit: str | None,
    subject: str | None,
    fields: list[str],
    score: float,
    rows: list[dict[str, Any]],
    tags: list[str],
) -> Fact:
    return Fact(
        id="",
        analysis_id=result.id,
        question_ids=list(result.question_ids),
        kind=kind,
        title=title,
        statement=statement,
        value=value,
        unit=unit,
        subject=subject,
        scope=result.table,
        fields=[field for field in fields if field and field != "None"],
        score=round(min(max(score, 0.0), 1.0), 4),
        confidence=1.0 if result.verification.get("verified") else 0.6,
        supporting_rows=rows,
        tags=tags,
    )


def _field_unit(profile: SemanticProfile, table_name: str | None, field: str) -> str | None:
    if table_name and table_name in profile.tables and field in profile.tables[table_name].fields:
        return profile.tables[table_name].fields[field].unit
    return None


def _coverage(questions: list[Question], facts: list[Fact]) -> list[CoverageEntry]:
    by_question: dict[str, list[str]] = defaultdict(list)
    for fact in facts:
        for question_id in fact.question_ids:
            by_question[question_id].append(fact.id)
    return [
        CoverageEntry(
            question_id=question.id,
            answered=bool(by_question.get(question.id)),
            fact_ids=by_question.get(question.id, []),
            note="Verified fact available" if by_question.get(question.id) else "No verified fact produced",
        )
        for question in questions
    ]


def _select_diverse_facts(facts: list[Fact], questions: list[Question], *, max_selected: int) -> list[Fact]:
    if not facts:
        return []
    required_ids = {question.id for question in questions if question.required}
    selected: list[Fact] = []

    # First guarantee one best fact for every required question when possible.
    for question_id in [question.id for question in questions if question.required]:
        candidates = [fact for fact in facts if question_id in fact.question_ids and fact not in selected]
        if candidates:
            selected.append(max(candidates, key=lambda fact: (fact.score, fact.confidence)))
        if len(selected) >= max_selected:
            return selected[:max_selected]

    # Then use a simple maximal-marginal-relevance selector.
    remaining = [fact for fact in facts if fact not in selected]
    while remaining and len(selected) < max_selected:
        scored = []
        for fact in remaining:
            coverage_bonus = 0.12 * len(required_ids & set(fact.question_ids))
            redundancy = max((_similarity(fact, chosen) for chosen in selected), default=0.0)
            marginal = fact.score + coverage_bonus - 0.36 * redundancy
            scored.append((marginal, fact))
        _, chosen = max(scored, key=lambda item: (item[0], item[1].score))
        selected.append(chosen)
        remaining.remove(chosen)
    return selected


def _similarity(left: Fact, right: Fact) -> float:
    score = 0.0
    if left.kind == right.kind:
        score += 0.45
    left_fields, right_fields = set(left.fields), set(right.fields)
    if left_fields or right_fields:
        score += 0.35 * len(left_fields & right_fields) / max(len(left_fields | right_fields), 1)
    left_tags, right_tags = set(left.tags), set(right.tags)
    if left_tags or right_tags:
        score += 0.2 * len(left_tags & right_tags) / max(len(left_tags | right_tags), 1)
    return min(score, 1.0)
