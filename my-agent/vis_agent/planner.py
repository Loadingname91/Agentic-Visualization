from __future__ import annotations

import json
from dataclasses import asdict
from typing import Any

from .llm import call_json
from .models import AnalysisOp, DatasetBundle, KnowledgePack, Question, SemanticProfile, TaskSpec
from .utils import json_safe, stable_hash, tokenize


ALLOWED_OPERATIONS = {
    "profile_table",
    "missingness",
    "category_rank",
    "trend",
    "period_change",
    "distribution",
    "correlation",
    "graph_degree",
    "graph_structure",
    "join_category_rank",
}


PLANNER_SYSTEM_PROMPT = """You are the planning component of a data-visualization system.
You may inspect metadata and verified schema summaries, but you do not calculate values.
Return JSON only. Select a small set of typed analysis operations that answer the supplied
questions and add at most three useful, answerable questions. Never emit Python, SQL, HTML,
or invented field names. Prefer the provided questions, use exact table/field names, and
keep the plan under 12 operations.

Output shape:
{
  "questions": [
    {"text":"...","family":"...","table":"exact-name-or-null","fields":["..."],"priority":"high|medium"}
  ],
  "operations": [
    {"op":"allowed_operation","table":"exact-name-or-null","question_ids":["Q001"],"params":{}}
  ]
}
"""


def plan_analyses(
    bundle: DatasetBundle,
    profile: SemanticProfile,
    task: TaskSpec,
    questions: list[Question],
    knowledge: KnowledgePack,
) -> tuple[list[Question], list[AnalysisOp], dict[str, Any]]:
    deterministic = _deterministic_plan(bundle, profile, task, questions)
    payload = {
        "task": task.to_dict(),
        "dataset_documentation": bundle.context_text(limit=4000) if bundle else "",
        "profile": _compact_profile(profile),
        "questions": [asdict(question) for question in questions],
        "knowledge": [rule.text for rule in knowledge.rules if rule.section in {"analysis_recipes", "question_templates", "semantic_rules"}],
        "allowed_operations": sorted(ALLOWED_OPERATIONS),
        "operation_contracts": _operation_contracts(),
    }
    response, error = call_json(
        purpose="generation-analysis-planning",
        system_prompt=PLANNER_SYSTEM_PROMPT,
        user_payload=json.dumps(json_safe(payload), ensure_ascii=False),
        model_env="VIS_AGENT_PLANNER_MODEL",
    )

    augmented_questions = list(questions)
    llm_ops: list[AnalysisOp] = []
    if isinstance(response, dict):
        augmented_questions.extend(_validate_llm_questions(response.get("questions"), profile, augmented_questions))
        llm_ops = _validate_llm_operations(response.get("operations"), profile, augmented_questions, bundle)

    operations = _merge_operations(deterministic, llm_ops)
    metadata = {
        "llm_used": bool(llm_ops or len(augmented_questions) > len(questions)),
        "llm_error": error,
        "deterministic_operation_count": len(deterministic),
        "llm_operation_count": len(llm_ops),
        "operation_count": len(operations),
    }
    return augmented_questions, operations, metadata


def build_supplemental_plan(
    profile: SemanticProfile,
    questions: list[Question],
    answered_question_ids: set[str],
    existing_ops: list[AnalysisOp],
) -> list[AnalysisOp]:
    """One bounded backward pass for required questions that remain unanswered."""
    missing = [question for question in questions if question.required and question.id not in answered_question_ids]
    if not missing:
        return []
    candidate = _deterministic_plan(None, profile, TaskSpec("supplemental", "", ""), missing)
    existing_signatures = {_op_signature(op) for op in existing_ops}
    supplemental = [op for op in candidate if _op_signature(op) not in existing_signatures]
    for index, op in enumerate(supplemental[:4], start=1):
        op.id = f"AS{index:03d}"
        op.source = "supplemental"
    return supplemental[:4]


def _deterministic_plan(
    bundle: DatasetBundle | None,
    profile: SemanticProfile,
    task: TaskSpec,
    questions: list[Question],
) -> list[AnalysisOp]:
    operations: list[AnalysisOp] = []
    primary = profile.primary_table
    context = bundle.context_text(limit=4000) if bundle else ""
    by_family: dict[str, list[Question]] = {}
    for question in questions:
        by_family.setdefault(question.family, []).append(question)

    if primary and primary in profile.tables:
        table = profile.tables[primary]
        operations.append(AnalysisOp("A001", "profile_table", primary, _ids(by_family, "scale"), {}, "deterministic"))
        operations.append(AnalysisOp("A002", "missingness", primary, _ids(by_family, "quality"), {}, "deterministic"))

        temporal = _fields(table, "temporal")
        categorical = _fields(table, "categorical")
        quantitative = _fields(table, "quantitative")
        measure = _choose_measure(quantitative, task, context)

        if temporal:
            operations.append(
                AnalysisOp(
                    id=f"A{len(operations)+1:03d}",
                    op="trend",
                    table=primary,
                    question_ids=_ids(by_family, "temporal_peak", "temporal_change"),
                    params={"time": temporal[0], "measure": measure, "aggregation": "sum" if measure else "count"},
                )
            )
            operations.append(
                AnalysisOp(
                    id=f"A{len(operations)+1:03d}",
                    op="period_change",
                    table=primary,
                    question_ids=_ids(by_family, "temporal_change"),
                    params={"time": temporal[0], "measure": measure, "aggregation": "sum" if measure else "count"},
                )
            )
            if categorical:
                operations.append(
                    AnalysisOp(
                        id=f"A{len(operations)+1:03d}",
                        op="trend",
                        table=primary,
                        question_ids=_ids(by_family, "temporal_change", "category_rank"),
                        params={
                            "time": temporal[0],
                            "measure": measure,
                            "aggregation": "sum" if measure else "count",
                            "group_by": categorical[0],
                            "top_groups": 5,
                        },
                    )
                )

        if categorical:
            operations.append(
                AnalysisOp(
                    id=f"A{len(operations)+1:03d}",
                    op="category_rank",
                    table=primary,
                    question_ids=_ids(by_family, "category_rank", "category_concentration"),
                    params={
                        "dimension": categorical[0],
                        "measure": measure,
                        "aggregation": "sum" if measure else "count",
                        "top_k": 20,
                    },
                )
            )

        if quantitative:
            operations.append(
                AnalysisOp(
                    id=f"A{len(operations)+1:03d}",
                    op="distribution",
                    table=primary,
                    question_ids=_ids(by_family, "distribution"),
                    params={"field": quantitative[0], "bins": 12},
                )
            )
        if len(quantitative) >= 2:
            operations.append(
                AnalysisOp(
                    id=f"A{len(operations)+1:03d}",
                    op="correlation",
                    table=primary,
                    question_ids=_ids(by_family, "relationship"),
                    params={"x": quantitative[0], "y": quantitative[1], "sample": 600},
                )
            )

    for graph in profile.graphs[:1]:
        graph_name = graph["name"]
        operations.append(
            AnalysisOp(
                id=f"A{len(operations)+1:03d}",
                op="graph_degree",
                table=None,
                question_ids=_ids(by_family, "graph_hubs"),
                params={"graph": graph_name, "top_k": 20},
            )
        )
        operations.append(
            AnalysisOp(
                id=f"A{len(operations)+1:03d}",
                op="graph_structure",
                table=None,
                question_ids=_ids(by_family, "graph_structure"),
                params={"graph": graph_name},
            )
        )

    if profile.relationships:
        relationship = profile.relationships[0]
        left = profile.tables[relationship.left_table]
        right = profile.tables[relationship.right_table]
        right_dimensions = _fields(right, "categorical")
        left_measures = _fields(left, "quantitative")
        if right_dimensions:
            operations.append(
                AnalysisOp(
                    id=f"A{len(operations)+1:03d}",
                    op="join_category_rank",
                    table=relationship.left_table,
                    question_ids=[],
                    params={
                        "right_table": relationship.right_table,
                        "left_on": relationship.left_field,
                        "right_on": relationship.right_field,
                        "dimension": right_dimensions[0],
                        "measure": _choose_measure(left_measures, task, context) if left_measures else None,
                        "aggregation": "sum" if left_measures else "count",
                        "top_k": 15,
                    },
                )
            )
    return operations[:12]


def _validate_llm_questions(raw: Any, profile: SemanticProfile, existing: list[Question]) -> list[Question]:
    if not isinstance(raw, list):
        return []
    output: list[Question] = []
    existing_text = {question.text.lower() for question in existing}
    for item in raw[:3]:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text") or "").strip()
        table = item.get("table")
        fields = [str(field) for field in item.get("fields", []) if isinstance(field, str)]
        if len(text) < 12 or text.lower() in existing_text:
            continue
        if table is not None and str(table) not in profile.tables:
            continue
        table_name = str(table) if table is not None else None
        if table_name and any(field not in profile.tables[table_name].fields for field in fields):
            continue
        output.append(
            Question(
                id=f"QL{len(output)+1:02d}",
                text=text,
                family=str(item.get("family") or "discovery"),
                priority=str(item.get("priority") or "medium"),
                required=False,
                table=table_name,
                fields=fields,
                answer_kind="fact",
                source="llm",
            )
        )
        existing_text.add(text.lower())
    return output


def _validate_llm_operations(
    raw: Any,
    profile: SemanticProfile,
    questions: list[Question],
    bundle: DatasetBundle,
) -> list[AnalysisOp]:
    if not isinstance(raw, list):
        return []
    valid_question_ids = {question.id for question in questions}
    output: list[AnalysisOp] = []
    for item in raw[:12]:
        if not isinstance(item, dict):
            continue
        op_name = str(item.get("op") or "")
        if op_name not in ALLOWED_OPERATIONS:
            continue
        table = item.get("table")
        table_name = str(table) if table is not None else None
        if op_name.startswith("graph_"):
            graph_name = str((item.get("params") or {}).get("graph") or "")
            if graph_name not in bundle.graphs:
                continue
        elif table_name not in profile.tables:
            continue
        params = item.get("params") if isinstance(item.get("params"), dict) else {}
        if not _params_valid(op_name, table_name, params, profile):
            continue
        qids = [str(qid) for qid in item.get("question_ids", []) if str(qid) in valid_question_ids]
        output.append(
            AnalysisOp(
                id=f"AL{len(output)+1:03d}",
                op=op_name,
                table=table_name,
                question_ids=qids,
                params=json_safe(params),
                source="llm",
            )
        )
    return output


def _params_valid(op: str, table: str | None, params: dict[str, Any], profile: SemanticProfile) -> bool:
    if op in {"profile_table", "missingness"}:
        return table in profile.tables
    if op in {"graph_degree", "graph_structure"}:
        return bool(params.get("graph"))
    if table not in profile.tables:
        return False
    fields = profile.tables[table].fields
    required: dict[str, tuple[str, ...]] = {
        "category_rank": ("dimension",),
        "trend": ("time",),
        "period_change": ("time",),
        "distribution": ("field",),
        "correlation": ("x", "y"),
        "join_category_rank": ("right_table", "left_on", "right_on", "dimension"),
    }
    for key in required.get(op, ()):
        if not params.get(key):
            return False
    local_fields = [params.get(key) for key in ("dimension", "time", "field", "x", "y", "measure", "group_by", "left_on") if params.get(key)]
    if any(str(field) not in fields for field in local_fields):
        return False
    if op == "join_category_rank":
        right_table = str(params.get("right_table"))
        if right_table not in profile.tables:
            return False
        right_fields = profile.tables[right_table].fields
        if str(params.get("right_on")) not in right_fields or str(params.get("dimension")) not in right_fields:
            return False
    return True


def _merge_operations(base: list[AnalysisOp], extra: list[AnalysisOp]) -> list[AnalysisOp]:
    merged: list[AnalysisOp] = []
    seen: set[str] = set()
    # Keep deterministic coverage operations first. Optional LLM operations
    # can extend the plan, but may not crowd out the safety net at the cap.
    for op in [*base, *extra]:
        signature = _op_signature(op)
        if signature in seen:
            continue
        seen.add(signature)
        merged.append(op)
    for index, op in enumerate(merged[:12], start=1):
        op.id = f"A{index:03d}"
    return merged[:12]


def _op_signature(op: AnalysisOp) -> str:
    return stable_hash({"op": op.op, "table": op.table, "params": op.params})


def _ids(by_family: dict[str, list[Question]], *families: str) -> list[str]:
    return [question.id for family in families for question in by_family.get(family, [])]


def _fields(table, semantic_type: str) -> list[str]:
    candidates = [field for field in table.fields.values() if field.semantic_type == semantic_type]
    candidates.sort(key=lambda field: (field.confidence, -field.missing_rate, field.non_null), reverse=True)
    return [field.name for field in candidates]


def _choose_measure(fields: list[str], task: TaskSpec, context: str = "") -> str | None:
    """Pick a measure only when the task genuinely asks about one.

    Returning ``None`` makes callers aggregate by record count, which is what
    "how have publications changed" means when the entity is the row itself.
    A measure-shaped name alone must not decide this: "CitationCount_CrossRef"
    would otherwise capture every trend on a task about publication volume.
    Documentation may rank competing measures but never introduces one.
    """
    if not fields:
        return None
    task_tokens = tokenize(f"{task.title} {task.body}")
    context_tokens = tokenize(context)
    scored: list[tuple[int, int, str]] = []
    for index, field in enumerate(fields):
        field_tokens = tokenize(field.replace(".", " ").replace("_", " "))
        if not field_tokens & task_tokens:
            continue
        score = 3 * len(field_tokens & task_tokens) + len(field_tokens & context_tokens)
        if any(
            token in field.lower()
            for token in ("count", "value", "amount", "total", "score", "revenue", "price")
        ):
            score += 1
        scored.append((score, -index, field))
    if not scored:
        return None
    scored.sort(reverse=True)
    return scored[0][2]


def _compact_profile(profile: SemanticProfile) -> dict[str, Any]:
    return {
        "dataset_kind": profile.dataset_kind,
        "primary_table": profile.primary_table,
        "tables": {
            table_name: {
                "row_count": table.row_count,
                "candidate_keys": table.candidate_keys[:5],
                "fields": [
                    {
                        "name": field.name,
                        "semantic_type": field.semantic_type,
                        "role": field.role,
                        "unit": field.unit,
                        "cardinality": field.cardinality,
                        "missing_rate": field.missing_rate,
                    }
                    for field in table.fields.values()
                ],
            }
            for table_name, table in profile.tables.items()
        },
        "relationships": [asdict(item) for item in profile.relationships[:5]],
        "graphs": profile.graphs,
    }


def _operation_contracts() -> dict[str, Any]:
    return {
        "profile_table": {"params": {}},
        "missingness": {"params": {}},
        "category_rank": {"params": {"dimension": "field", "measure": "field|null", "aggregation": "count|sum|mean", "top_k": "integer"}},
        "trend": {"params": {"time": "field", "measure": "field|null", "aggregation": "count|sum|mean", "group_by": "field|null", "top_groups": "integer"}},
        "period_change": {"params": {"time": "field", "measure": "field|null", "aggregation": "count|sum|mean", "group_by": "field|null"}},
        "distribution": {"params": {"field": "field", "bins": "integer"}},
        "correlation": {"params": {"x": "field", "y": "field", "sample": "integer"}},
        "graph_degree": {"params": {"graph": "graph-name", "top_k": "integer"}},
        "graph_structure": {"params": {"graph": "graph-name"}},
        "join_category_rank": {"params": {"right_table": "table", "left_on": "field", "right_on": "field", "dimension": "right-field", "measure": "left-field|null", "aggregation": "count|sum|mean", "top_k": "integer"}},
    }
