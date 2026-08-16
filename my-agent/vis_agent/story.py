from __future__ import annotations

import json
import re
from dataclasses import asdict
from typing import Any

from .llm import call_json
from .models import CoverageEntry, Fact, KnowledgePack, Question, StoryPlan, StorySection, TaskSpec
from .utils import json_safe


STORY_SYSTEM_PROMPT = """You plan an evidence-first data story. Return JSON only.
You may choose and order verified fact IDs, but you must not invent values or rewrite facts.
Create at most two compact candidate plans. Each plan should answer required questions early,
use 2–5 sections, avoid repeating the same analysis, and include an exception or limitation
when available. Use only supplied fact IDs.

Output:
{
  "plans": [
    {
      "headline_fact_id": "F001",
      "subtitle_fact_ids": ["F002"],
      "sections": [
        {"title":"...","fact_ids":["F001"],"chart_intent":"trend|rank|distribution|relationship|graph|quality|overview"}
      ],
      "payoff_fact_ids": ["F003"]
    }
  ]
}
"""


def plan_story(
    task: TaskSpec,
    questions: list[Question],
    facts: list[Fact],
    selected_fact_ids: list[str],
    coverage: list[CoverageEntry],
    knowledge: KnowledgePack,
) -> tuple[StoryPlan, list[StoryPlan], dict[str, Any]]:
    fact_map = {fact.id: fact for fact in facts}
    selected = [fact_map[fact_id] for fact_id in selected_fact_ids if fact_id in fact_map]
    deterministic = _deterministic_candidates(selected, questions)

    payload = {
        "task": task.to_dict(),
        "questions": [asdict(question) for question in questions],
        "coverage": [asdict(item) for item in coverage],
        "facts": [
            {
                "id": fact.id,
                "analysis_id": fact.analysis_id,
                "kind": fact.kind,
                "title": fact.title,
                "statement": fact.statement,
                "question_ids": fact.question_ids,
                "score": fact.score,
                "tags": fact.tags,
            }
            for fact in selected
        ],
        "story_rules": [rule.text for rule in knowledge.rules if rule.section == "story_patterns"],
    }
    response, error = call_json(
        purpose="generation-story-planning",
        system_prompt=STORY_SYSTEM_PROMPT,
        user_payload=json.dumps(json_safe(payload), ensure_ascii=False),
        model_env="VIS_AGENT_STORY_MODEL",
    )

    llm_candidates = _validate_llm_plans(response, fact_map)
    candidates = [*llm_candidates, *deterministic]
    if not candidates:
        candidates = [StoryPlan("P001", None, [], [], [], source="fallback")]

    for index, candidate in enumerate(candidates, start=1):
        candidate.id = f"P{index:03d}"
        candidate.score = _score_plan(candidate, fact_map, questions)
    candidates.sort(key=lambda plan: plan.score, reverse=True)
    selected_plan = candidates[0]

    visible_fact_ids = set(selected_plan.subtitle_fact_ids + selected_plan.payoff_fact_ids)
    if selected_plan.headline_fact_id:
        visible_fact_ids.add(selected_plan.headline_fact_id)
    for section in selected_plan.sections:
        visible_fact_ids.update(section.fact_ids)
    for entry in coverage:
        entry.visible = any(fact_id in visible_fact_ids for fact_id in entry.fact_ids)

    metadata = {
        "llm_used": bool(llm_candidates),
        "llm_error": error,
        "candidate_count": len(candidates),
        "selected_plan_id": selected_plan.id,
        "selected_score": selected_plan.score,
    }
    return selected_plan, candidates, metadata


def _deterministic_candidates(selected: list[Fact], questions: list[Question]) -> list[StoryPlan]:
    if not selected:
        return []
    required_ids = {question.id for question in questions if question.required}
    question_first = sorted(
        selected,
        key=lambda fact: (
            bool(required_ids & set(fact.question_ids)),
            fact.kind not in {"quality", "scale"},
            fact.score,
        ),
        reverse=True,
    )
    finding_first = sorted(
        selected,
        key=lambda fact: (fact.kind not in {"scale", "quality"}, fact.score),
        reverse=True,
    )
    return [
        _make_plan("question-first", question_first, source="deterministic-question-first"),
        _make_plan("finding-first", finding_first, source="deterministic-finding-first"),
    ]


def _make_plan(name: str, ordered: list[Fact], *, source: str) -> StoryPlan:
    headline = next((fact for fact in ordered if fact.kind not in {"scale", "quality"}), ordered[0])
    subtitle = [fact.id for fact in ordered if fact.id != headline.id and fact.kind == "scale"][:1]
    if not subtitle:
        subtitle = [fact.id for fact in ordered if fact.id != headline.id][:1]

    sections: list[StorySection] = []
    seen_analysis: set[str] = set()
    for fact in ordered:
        if fact.analysis_id in seen_analysis:
            # Keep a second fact from an analysis in the same section.
            existing = next((section for section in sections if section.id == f"S-{fact.analysis_id}"), None)
            if existing and fact.id not in existing.fact_ids:
                existing.fact_ids.append(fact.id)
            continue
        seen_analysis.add(fact.analysis_id)
        sections.append(
            StorySection(
                id=f"S-{fact.analysis_id}",
                title=_section_title(fact),
                fact_ids=[fact.id],
                chart_intent=_chart_intent(fact),
            )
        )
        if len(sections) >= 5:
            break
    payoff = [fact.id for fact in ordered if "exception" in fact.tags or fact.kind in {"comparison", "quality"}][:2]
    if not payoff:
        payoff = [ordered[-1].id]
    return StoryPlan(
        id=name,
        headline_fact_id=headline.id,
        subtitle_fact_ids=subtitle,
        sections=sections,
        payoff_fact_ids=payoff,
        source=source,
    )


def _validate_llm_plans(response: Any, fact_map: dict[str, Fact]) -> list[StoryPlan]:
    raw_plans = _coerce_plan_list(response)
    if not raw_plans:
        return []
    output: list[StoryPlan] = []
    valid_ids = set(fact_map)
    for raw in raw_plans[:2]:
        if not isinstance(raw, dict):
            continue
        headline = str(raw.get("headline_fact_id") or "")
        if headline not in valid_ids:
            continue
        subtitle = [str(item) for item in raw.get("subtitle_fact_ids", []) if str(item) in valid_ids][:2]
        headline, subtitle = _promote_finding(headline, subtitle, raw, fact_map)
        sections: list[StorySection] = []
        for section_raw in raw.get("sections", [])[:5]:
            if not isinstance(section_raw, dict):
                continue
            fact_ids = [str(item) for item in section_raw.get("fact_ids", []) if str(item) in valid_ids][:3]
            if not fact_ids:
                continue
            title = str(section_raw.get("title") or "Evidence").strip()
            title = re.sub(r"\d+(?:[.,]\d+)*", "", title).strip(" —:-") or "Evidence"
            intent = str(section_raw.get("chart_intent") or "overview")
            if intent not in {"trend", "rank", "distribution", "relationship", "graph", "quality", "overview"}:
                intent = "overview"
            sections.append(
                StorySection(
                    id=f"SL{len(sections)+1:02d}",
                    title=title[:90],
                    fact_ids=fact_ids,
                    chart_intent=intent,
                )
            )
        if not sections:
            continue
        payoff = [str(item) for item in raw.get("payoff_fact_ids", []) if str(item) in valid_ids][:2]
        output.append(
            StoryPlan(
                id="",
                headline_fact_id=headline,
                subtitle_fact_ids=subtitle,
                sections=sections,
                payoff_fact_ids=payoff,
                source="llm",
            )
        )
    return output


def _promote_finding(
    headline: str,
    subtitle: list[str],
    raw: dict[str, Any],
    fact_map: dict[str, Fact],
) -> tuple[str, list[str]]:
    """Keep a row count from becoming the headline of an LLM-authored plan.

    The deterministic plans already skip scale and quality facts when picking a
    headline; models often lead with "N records across M fields" instead. The
    plan's ordering is still worth keeping, so swap in the first real finding it
    cites and demote the scale fact to the subtitle, where it belongs.
    """
    if fact_map[headline].kind not in {"scale", "quality"}:
        return headline, subtitle
    cited = list(subtitle)
    cited.extend(
        str(fact_id)
        for section in raw.get("sections", [])
        if isinstance(section, dict)
        for fact_id in section.get("fact_ids", [])
    )
    cited.extend(str(fact_id) for fact_id in raw.get("payoff_fact_ids", []))
    finding = next(
        (
            fact_id
            for fact_id in dict.fromkeys(cited)
            if fact_id in fact_map and fact_map[fact_id].kind not in {"scale", "quality"}
        ),
        "",
    )
    if not finding:
        return headline, subtitle
    demoted = [headline] + [fact_id for fact_id in subtitle if fact_id != finding]
    return finding, demoted[:2]


def _coerce_plan_list(response: Any) -> list[Any]:
    """Accept the documented ``{"plans": [...]}`` shape and common deviations.

    Models routinely return a bare plan object or a top-level list instead of
    the wrapper, so tolerate both rather than discarding a usable candidate.
    """
    if isinstance(response, list):
        return response
    if not isinstance(response, dict):
        return []
    plans = response.get("plans")
    if isinstance(plans, list):
        return plans
    if isinstance(plans, dict):
        return [plans]
    if "headline_fact_id" in response or "sections" in response:
        return [response]
    return []


def _score_plan(plan: StoryPlan, fact_map: dict[str, Fact], questions: list[Question]) -> float:
    fact_ids = []
    if plan.headline_fact_id:
        fact_ids.append(plan.headline_fact_id)
    fact_ids.extend(plan.subtitle_fact_ids)
    fact_ids.extend(fact_id for section in plan.sections for fact_id in section.fact_ids)
    fact_ids.extend(plan.payoff_fact_ids)
    fact_ids = [fact_id for fact_id in dict.fromkeys(fact_ids) if fact_id in fact_map]
    if not fact_ids:
        return 0.0
    facts = [fact_map[fact_id] for fact_id in fact_ids]
    required = {question.id for question in questions if question.required}
    covered = set().union(*(set(fact.question_ids) for fact in facts)) if facts else set()
    coverage_score = len(required & covered) / max(len(required), 1)
    strength = sum(fact.score for fact in facts) / len(facts)
    diversity = len({fact.kind for fact in facts}) / max(min(len(facts), 5), 1)
    analysis_diversity = len({fact.analysis_id for fact in facts}) / max(len(facts), 1)
    section_fit = 1.0 if 2 <= len(plan.sections) <= 5 else 0.5
    duplicate_penalty = 1.0 - len(set(fact_ids)) / max(len(fact_ids), 1)
    return round(
        0.42 * coverage_score
        + 0.24 * strength
        + 0.14 * diversity
        + 0.1 * analysis_diversity
        + 0.1 * section_fit
        - 0.15 * duplicate_penalty,
        4,
    )


def _section_title(fact: Fact) -> str:
    if fact.kind in {"temporal_peak", "temporal_change", "largest_increase", "largest_decrease", "group_trend"}:
        return "How the pattern changes over time"
    if fact.kind in {"ranking", "comparison", "concentration"}:
        return "Who leads and how concentrated the result is"
    if fact.kind.startswith("distribution"):
        return "What the distribution reveals"
    if fact.kind == "correlation":
        return "How the measures move together"
    if fact.kind.startswith("graph"):
        return "How the network is structured"
    if fact.kind == "quality":
        return "Data quality and interpretation"
    return "Dataset context"


def _chart_intent(fact: Fact) -> str:
    if fact.kind in {"temporal_peak", "temporal_change", "largest_increase", "largest_decrease", "group_trend"}:
        return "trend"
    if fact.kind in {"ranking", "comparison", "concentration"}:
        return "rank"
    if fact.kind.startswith("distribution"):
        return "distribution"
    if fact.kind == "correlation":
        return "relationship"
    if fact.kind.startswith("graph"):
        return "graph"
    if fact.kind == "quality":
        return "quality"
    return "overview"
