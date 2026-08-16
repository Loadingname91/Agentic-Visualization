"""Drop-in Arena hooks for the Agentic VIS Challenge.

Keep the scaffold's ``agent.py`` unchanged. Replace its example implementation
with this file and include the ``vis_agent/`` and ``kb/`` directories.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from vis_agent.evaluator import evaluate_artifact
from vis_agent.pipeline import VERSION, generate_report
from vis_agent.task import parse_task

AGENT_NAME = "agentic-vis-generalist"


def info() -> dict[str, Any]:
    return {
        "name": AGENT_NAME,
        "version": VERSION,
        "commands": ["generate", "evaluate"],
        "providers": ["deterministic", "openai", "arena-cloud"],
        "notes": (
            "Canonical multi-file data bundle, semantic profiling, question-driven "
            "typed analysis, deterministic execution, fact ledger, Plotly charts, "
            "and bounded Playwright audit/repair."
        ),
    }


def models() -> dict[str, Any]:
    available = [
        model.strip()
        for model in os.environ.get(
            "VIS_ARENA_LLM_MODELS",
            os.environ.get("VIS_ARENA_LOCAL_MODEL", "gpt-4o"),
        ).split(",")
        if model.strip()
    ]
    return {
        "default_model": os.environ.get("VIS_ARENA_LOCAL_MODEL", available[0] if available else "gpt-4o"),
        "available_models": available,
        "select_model": (
            "Set VIS_AGENT_PLANNER_MODEL and VIS_AGENT_STORY_MODEL independently. "
            "Set VIS_AGENT_DISABLE_LLM=1 for a fully deterministic run."
        ),
    }


def generate(workdir: Path) -> dict[str, Any]:
    """Build ``workdir/dist/index.html`` and human-readable debug artifacts."""
    return generate_report(Path(workdir))


def evaluate(workdir: Path, artifact_url: str) -> dict[str, Any]:
    """Evaluate only the rendered artifact URL; do not inspect the raw dataset."""
    task_path = Path(workdir) / "task.md"
    task = parse_task(task_path)
    screenshot_dir = Path(workdir) / "evaluation_screenshots"
    return evaluate_artifact(artifact_url, task, screenshot_dir=screenshot_dir)
