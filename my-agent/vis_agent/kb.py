from __future__ import annotations

import json
from pathlib import Path

from .models import KnowledgePack, KnowledgeRule, SemanticProfile, TaskSpec
from .utils import tokenize


KB_FILES = (
    "semantic_rules.json",
    "question_templates.json",
    "analysis_recipes.json",
    "chart_rules.json",
    "story_patterns.json",
    "repair_rules.json",
)


def retrieve_knowledge(kb_dir: Path, profile: SemanticProfile, task: TaskSpec, *, limit: int = 30) -> KnowledgePack:
    tags = _derive_tags(profile, task)
    rules: list[KnowledgeRule] = []
    for filename in KB_FILES:
        path = kb_dir / filename
        if not path.exists():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        section = path.stem
        for item in payload if isinstance(payload, list) else []:
            if not isinstance(item, dict):
                continue
            rule_tags = [str(tag) for tag in item.get("tags", [])]
            overlap = set(rule_tags) & set(tags)
            if "always" not in rule_tags and not overlap:
                continue
            rules.append(
                KnowledgeRule(
                    id=str(item.get("id") or f"{section}.{len(rules)+1}"),
                    section=section,
                    text=str(item.get("text") or ""),
                    tags=rule_tags,
                    priority=int(item.get("priority") or 1),
                )
            )
    rules.sort(
        key=lambda rule: (
            rule.priority,
            len(set(rule.tags) & set(tags)),
            "always" in rule.tags,
        ),
        reverse=True,
    )
    return KnowledgePack(tags=sorted(tags), rules=rules[:limit])


def _derive_tags(profile: SemanticProfile, task: TaskSpec) -> set[str]:
    tags = {"always", profile.dataset_kind}
    if len(profile.tables) > 1:
        tags.add("multi_table")
    if profile.graphs:
        tags.add("graph")
    for table in profile.tables.values():
        for field in table.fields.values():
            if field.semantic_type == "temporal":
                tags.add("temporal")
            if field.semantic_type == "quantitative":
                tags.add("quantitative")
                if field.unit == "percentage":
                    tags.add("percentage")
            if field.semantic_type == "categorical":
                tags.add("categorical")
            if field.semantic_type == "identifier":
                tags.add("identifier")
    task_tokens = tokenize(f"{task.title} {task.body}")
    if task_tokens & {"compare", "comparison", "rank", "top", "largest", "smallest"}:
        tags.add("categorical")
    if task_tokens & {"trend", "change", "time", "year", "when", "growth", "decline"}:
        tags.add("temporal")
    if task_tokens & {"network", "graph", "connection", "relationship", "hub"}:
        tags.add("graph")
    return tags
