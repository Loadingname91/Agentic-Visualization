from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .audit import audit_generated_report, repair_chart_specs
from .charts import build_chart_specs
from .executor import execute_plan
from .inspect import inspect_dataset
from .insights import answered_question_ids, discover_insights
from .kb import retrieve_knowledge
from .models import AnalysisOp, AnalysisResult
from .planner import build_supplemental_plan, plan_analyses
from .questions import build_question_bank
from .render import render_report
from .story import plan_story
from .task import parse_task
from .understand import understand_data
from .utils import json_safe, write_json


VERSION = "2.0.1"


def generate_report(workdir: Path) -> dict[str, Any]:
    workdir = Path(workdir)
    task_path = workdir / "task.md"
    data_dir = workdir / "data"
    source_dir = workdir / "source"
    dist_dir = workdir / "dist"
    source_dir.mkdir(parents=True, exist_ok=True)
    dist_dir.mkdir(parents=True, exist_ok=True)
    if not task_path.exists():
        raise RuntimeError(f"Missing task file: {task_path}")
    if not data_dir.exists():
        raise RuntimeError(f"Missing data directory: {data_dir}")

    # 1. Inspect and normalize.
    task = parse_task(task_path)
    bundle = inspect_dataset(data_dir)

    # 2. Understand semantics, questions, and relevant knowledge.
    profile = understand_data(bundle, task)
    kb_dir = Path(__file__).resolve().parent.parent / "kb"
    knowledge = retrieve_knowledge(kb_dir, profile, task)
    questions = build_question_bank(task, profile)

    # 3. Plan, execute, and verify typed analyses.
    questions, operations, planner_meta = plan_analyses(bundle, profile, task, questions, knowledge)
    results = execute_plan(bundle, profile, operations)

    # 4. Discover facts and measure question coverage.
    facts, selected_fact_ids, coverage = discover_insights(results, questions, profile)
    supplemental_ops: list[AnalysisOp] = []
    missing_required = {
        entry.question_id
        for entry in coverage
        if not entry.answered
        and any(question.id == entry.question_id and question.required for question in questions)
    }
    if missing_required:
        supplemental_ops = build_supplemental_plan(
            profile,
            [question for question in questions if question.id in missing_required],
            answered_question_ids(coverage),
            operations,
        )
        if supplemental_ops:
            supplemental_results = execute_plan(bundle, profile, supplemental_ops)
            # Ensure unique result IDs after the bounded backward pass.
            for index, result in enumerate(supplemental_results, start=len(results) + 1):
                result.id = f"R{index:03d}"
            results.extend(supplemental_results)
            operations.extend(supplemental_ops)
            facts, selected_fact_ids, coverage = discover_insights(results, questions, profile)

    # 5. Generate two grounded story candidates and select the best.
    story, story_candidates, story_meta = plan_story(
        task,
        questions,
        facts,
        selected_fact_ids,
        coverage,
        knowledge,
    )

    # 6. Compile typed chart specs through visualization rules.
    charts = build_chart_specs(story, facts, results, knowledge)

    generation_meta: dict[str, Any] = {
        "version": VERSION,
        "planner": planner_meta,
        "story_planner": story_meta,
        "supplemental_operation_count": len(supplemental_ops),
        "deterministic_execution": True,
        "runtime_assets": "Plotly JavaScript inlined into dist/index.html",
        "repair_limit": 2,
    }

    # 7. Render, audit, and apply at most two presentation-only repairs.
    out_path = dist_dir / "index.html"
    audit_history = []
    previous_signature: tuple[tuple[str, str], ...] | None = None
    for iteration in range(3):
        artifact = render_report(
            task=task,
            bundle=bundle,
            profile=profile,
            questions=questions,
            results=results,
            facts=facts,
            selected_fact_ids=selected_fact_ids,
            coverage=coverage,
            story=story,
            charts=charts,
            generation_meta={**generation_meta, "render_iteration": iteration},
        )
        out_path.write_text(artifact, encoding="utf-8")
        report = audit_generated_report(
            out_path,
            questions=questions,
            coverage=coverage,
            facts=facts,
            charts=charts,
            iteration=iteration,
            screenshot_dir=source_dir / "audit_screenshots",
        )
        audit_history.append(report.to_dict())
        if report.passed or iteration >= 2:
            break
        # A repair that leaves the exact same issues behind will not converge,
        # so stop rather than spending another render + Playwright pass on it.
        signature = tuple(sorted((issue.code, issue.target) for issue in report.issues))
        if signature == previous_signature:
            break
        previous_signature = signature
        if not repair_chart_specs(charts, report.issues):
            break

    final_audit = audit_history[-1] if audit_history else {"passed": False, "issues": []}
    generation_meta["final_audit_passed"] = bool(final_audit.get("passed"))
    generation_meta["render_iterations"] = len(audit_history)

    _write_debug_artifacts(
        source_dir=source_dir,
        task=task,
        bundle=bundle,
        profile=profile,
        knowledge=knowledge,
        questions=questions,
        operations=operations,
        results=results,
        facts=facts,
        selected_fact_ids=selected_fact_ids,
        coverage=coverage,
        story=story,
        story_candidates=story_candidates,
        charts=charts,
        planner_meta=planner_meta,
        story_meta=story_meta,
        audit_history=audit_history,
        generation_meta=generation_meta,
    )

    headline = next((fact.title for fact in facts if fact.id == story.headline_fact_id), task.title)
    return {
        "summary": headline,
        "notes": json.dumps(
            {
                "architecture": "question-grounded-evidence-first-hybrid",
                "version": VERSION,
                "files_loaded": sum(entry.status == "loaded" for entry in bundle.manifest),
                "tables": len(bundle.tables),
                "graphs": len(bundle.graphs),
                "questions": len(questions),
                "answered_questions": sum(item.answered for item in coverage),
                "verified_results": sum(result.verification.get("verified") for result in results),
                "facts": len(facts),
                "charts": len(charts),
                "audit_passed": generation_meta["final_audit_passed"],
                "render_iterations": generation_meta["render_iterations"],
                # Surfaced so a cloud run shows whether the broker was actually
                # reached; without it a failed call is indistinguishable from a
                # deterministic run in the submitted output.
                "llm_planner_used": bool(planner_meta.get("llm_used")),
                "llm_story_used": bool(story_meta.get("llm_used")),
                "llm_error": planner_meta.get("llm_error") or story_meta.get("llm_error"),
            },
            ensure_ascii=False,
        ),
    }


def _write_debug_artifacts(
    *,
    source_dir: Path,
    task,
    bundle,
    profile,
    knowledge,
    questions,
    operations,
    results,
    facts,
    selected_fact_ids,
    coverage,
    story,
    story_candidates,
    charts,
    planner_meta,
    story_meta,
    audit_history,
    generation_meta,
) -> None:
    write_json(source_dir / "01_dataset_bundle.json", bundle.public_dict())
    write_json(source_dir / "02_semantic_profile.json", profile.to_dict())
    write_json(source_dir / "03_knowledge_pack.json", knowledge.to_dict())
    write_json(source_dir / "04_question_bank.json", [asdict(question) for question in questions])
    write_json(source_dir / "05_analysis_plan.json", [asdict(operation) for operation in operations])
    write_json(source_dir / "06_analysis_results.json", [asdict(result) for result in results])
    write_json(
        source_dir / "07_fact_ledger.json",
        {
            "facts": [asdict(fact) for fact in facts],
            "selected_fact_ids": selected_fact_ids,
            "coverage": [asdict(item) for item in coverage],
        },
    )
    write_json(
        source_dir / "08_story_plans.json",
        {
            "selected": asdict(story),
            "candidates": [asdict(candidate) for candidate in story_candidates],
            "metadata": story_meta,
        },
    )
    write_json(source_dir / "09_chart_specs.json", [asdict(chart) for chart in charts])
    write_json(source_dir / "10_audit_history.json", audit_history)
    write_json(
        source_dir / "report_spec.json",
        {
            "task": task.to_dict(),
            "dataset": bundle.public_dict(),
            "semantic_profile": profile.to_dict(),
            "questions": [asdict(question) for question in questions],
            "analysis_plan": [asdict(operation) for operation in operations],
            "analysis_results": [asdict(result) for result in results],
            "facts": [asdict(fact) for fact in facts],
            "coverage": [asdict(item) for item in coverage],
            "story": asdict(story),
            "charts": [asdict(chart) for chart in charts],
            "planner_metadata": planner_meta,
            "generation_metadata": generation_meta,
            "audit_history": audit_history,
        },
    )
