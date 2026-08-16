from __future__ import annotations

from .models import Question, SemanticProfile, TaskSpec
from .utils import tokenize


def build_question_bank(task: TaskSpec, profile: SemanticProfile) -> list[Question]:
    questions: list[Question] = []
    task_tokens = tokenize(f"{task.title} {task.body}")
    primary = profile.primary_table

    if primary and primary in profile.tables:
        table = profile.tables[primary]
        questions.append(
            Question(
                id="Q001",
                text=f"What is the scale and field coverage of the {primary} dataset?",
                family="scale",
                priority="required",
                required=True,
                table=primary,
                fields=[],
                answer_kind="summary",
            )
        )

        temporal = _best_fields(table, "temporal")
        categorical = _best_fields(table, "categorical")
        quantitative = _best_fields(table, "quantitative")
        primary_measure = _task_measure(quantitative, task_tokens)

        if temporal:
            field = temporal[0]
            metric = primary_measure or "record count"
            questions.append(
                Question(
                    id=f"Q{len(questions)+1:03d}",
                    text=f"When does {metric} reach its highest level across {field}?",
                    family="temporal_peak",
                    priority="required" if task_tokens & {"when", "peak", "time", "trend", "year"} else "high",
                    required=True,
                    table=primary,
                    fields=[field] + ([primary_measure] if primary_measure else []),
                    answer_kind="maximum",
                )
            )
            questions.append(
                Question(
                    id=f"Q{len(questions)+1:03d}",
                    text=f"How does {metric} change across {field}, and where is the largest adjacent shift?",
                    family="temporal_change",
                    priority="high",
                    required=bool(task_tokens & {"change", "growth", "decline", "trend"}),
                    table=primary,
                    fields=[field] + ([primary_measure] if primary_measure else []),
                    answer_kind="change",
                )
            )

        if categorical:
            field = categorical[0]
            questions.append(
                Question(
                    id=f"Q{len(questions)+1:03d}",
                    text=f"Which {field} group is largest, and what share of the visible total does it represent?",
                    family="category_rank",
                    priority="required" if task_tokens & {"which", "top", "largest", "rank", "compare"} else "high",
                    required=True,
                    table=primary,
                    fields=[field] + ([primary_measure] if primary_measure else []),
                    answer_kind="ranking",
                )
            )
            questions.append(
                Question(
                    id=f"Q{len(questions)+1:03d}",
                    text=f"Is the distribution across {field} concentrated or broadly spread?",
                    family="category_concentration",
                    priority="medium",
                    required=False,
                    table=primary,
                    fields=[field] + ([primary_measure] if primary_measure else []),
                    answer_kind="share",
                )
            )

        if quantitative:
            field = primary_measure or quantitative[0]
            questions.append(
                Question(
                    id=f"Q{len(questions)+1:03d}",
                    text=f"What does the distribution of {field} look like, including its typical range and extremes?",
                    family="distribution",
                    priority="medium",
                    required=False,
                    table=primary,
                    fields=[field],
                    answer_kind="distribution",
                )
            )

        if len(quantitative) >= 2:
            questions.append(
                Question(
                    id=f"Q{len(questions)+1:03d}",
                    text=f"How strongly are {quantitative[0]} and {quantitative[1]} associated?",
                    family="relationship",
                    priority="medium",
                    required=bool(task_tokens & {"relationship", "correlation", "associated", "related"}),
                    table=primary,
                    fields=quantitative[:2],
                    answer_kind="correlation",
                )
            )

        questions.append(
            Question(
                id=f"Q{len(questions)+1:03d}",
                text="Are missing values or duplicate records important enough to affect interpretation?",
                family="quality",
                priority="high",
                required=True,
                table=primary,
                fields=[],
                answer_kind="quality",
            )
        )

    if profile.graphs:
        graph = profile.graphs[0]
        questions.append(
            Question(
                id=f"Q{len(questions)+1:03d}",
                text=f"Which nodes are the most connected in the {graph['name']} graph?",
                family="graph_hubs",
                priority="required",
                required=True,
                table=None,
                fields=[field for field in (graph.get("source_field"), graph.get("target_field")) if field],
                answer_kind="ranking",
            )
        )
        questions.append(
            Question(
                id=f"Q{len(questions)+1:03d}",
                text=f"How concentrated and fragmented is connectivity in the {graph['name']} graph?",
                family="graph_structure",
                priority="high",
                required=False,
                table=None,
                fields=[],
                answer_kind="structure",
            )
        )

    return questions[:12]


def _task_measure(fields: list[str], task_tokens: set[str]) -> str | None:
    """Name the measure the task asks about, or ``None`` to count records.

    Kept in step with the planner: a measure-shaped column name is not on its
    own evidence that the task is about that measure, so questions default to
    record volume unless the task mentions the field.
    """
    if not fields:
        return None
    expanded = set(task_tokens)
    if "sales" in expanded:
        expanded.update({"revenue", "amount", "value"})
    if "volume" in expanded:
        expanded.update({"count", "units", "quantity"})
    scored: list[tuple[int, int, str]] = []
    for index, field in enumerate(fields):
        tokens = set(field.lower().replace(".", " ").replace("_", " ").split())
        if not tokens & expanded:
            continue
        score = 4 * len(tokens & expanded)
        lower = field.lower()
        if any(token in lower for token in ("revenue", "sales", "amount", "value", "total", "count")):
            score += 1
        scored.append((score, -index, field))
    if not scored:
        return None
    scored.sort(reverse=True)
    return scored[0][2]


def _best_fields(table, semantic_type: str) -> list[str]:
    fields = [profile for profile in table.fields.values() if profile.semantic_type == semantic_type]
    fields.sort(
        key=lambda field: (
            field.confidence,
            -field.missing_rate,
            field.cardinality if semantic_type == "categorical" else field.non_null,
        ),
        reverse=True,
    )
    return [field.name for field in fields]
