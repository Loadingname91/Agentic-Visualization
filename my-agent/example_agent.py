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

# Cloud submit uses the arena broker (no personal API key). Prefer Sonnet when
# the allow-list includes it; otherwise llm.py falls back through the preference
# list / VIS_ARENA_LLM_MODELS. Override with VIS_AGENT_CLOUD_MODEL if needed.
CLOUD_MODEL = "global.anthropic.claude-sonnet-4-5-20250929-v1:0"


def info() -> dict[str, Any]:
    return {
        "name": AGENT_NAME,
        "version": VERSION,
        "commands": ["generate", "evaluate"],
        "providers": ["deterministic", "openai", "arena-cloud"],
        "notes": (
            "Canonical multi-file data bundle, semantic profiling, question-driven "
            "typed analysis, deterministic execution, fact ledger, Plotly charts, "
            "and bounded Playwright audit/repair. On submit, LLM planning/story "
            "calls route through the arena cloud broker."
        ),
    }


def models() -> dict[str, Any]:
    cloud_job = bool(os.environ.get("VIS_ARENA_API_TOKEN") and os.environ.get("VIS_ARENA_JOB_ID"))
    available = [
        model.strip()
        for model in os.environ.get(
            "VIS_ARENA_LLM_MODELS",
            os.environ.get("VIS_ARENA_LOCAL_MODEL", CLOUD_MODEL if cloud_job else "gpt-4o"),
        ).split(",")
        if model.strip()
    ]
    default = (
        os.environ.get("VIS_AGENT_CLOUD_MODEL")
        or os.environ.get("VIS_AGENT_PLANNER_MODEL")
        or (CLOUD_MODEL if cloud_job or CLOUD_MODEL in available else None)
        or (available[0] if available else "gpt-4o")
    )
    return {
        "default_model": default,
        "available_models": available,
        "select_model": (
            "Cloud submit: arena injects VIS_ARENA_LLM_MODELS; set CLOUD_MODEL in "
            "example_agent.py or VIS_AGENT_CLOUD_MODEL / VIS_AGENT_PLANNER_MODEL / "
            "VIS_AGENT_STORY_MODEL. Local only: OPENAI_API_KEY + gpt-4o. "
            "Do not set VIS_AGENT_DISABLE_LLM for submission."
        ),
    }


def generate(workdir: Path) -> dict[str, Any]:
    """Build ``workdir/dist/index.html`` and human-readable debug artifacts."""
    # Prefer the submission cloud model unless the operator overrode it.
    os.environ.setdefault("VIS_AGENT_CLOUD_MODEL", CLOUD_MODEL)
    return generate_report(Path(workdir))


def evaluate(workdir: Path, artifact_url: str) -> dict[str, Any]:
    """Evaluate only the rendered artifact URL; do not inspect the raw dataset."""
    task_path = Path(workdir) / "task.md"
    task = parse_task(task_path)
    screenshot_dir = Path(workdir) / "evaluation_screenshots"
    return evaluate_artifact(artifact_url, task, screenshot_dir=screenshot_dir)
