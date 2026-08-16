from __future__ import annotations

import os
from typing import Any

from .utils import find_json_object


# Prefer these ids when they appear in the arena allow-list. Submissions run
# through the arena broker; OpenAI gpt-* is local-only unless the arena lists it.
_CLOUD_MODEL_PREFERENCE = (
    "global.anthropic.claude-sonnet-4-5-20250929-v1:0",
    "global.anthropic.claude-haiku-4-5-20251001-v1:0",
    "deepseek.v3.2",
    "moonshotai.kimi-k2.5",
)


def call_json(
    *,
    purpose: str,
    system_prompt: str,
    user_payload: str,
    model_env: str,
) -> tuple[dict[str, Any] | list[Any] | None, str | None]:
    """Call the template's llm_client when credentials are available.

    Generation remains complete without this call. The deterministic fallback
    is the source of truth whenever the client is absent, credentials are not
    configured, or the model returns invalid JSON.

    On arena submit, VIS_ARENA_API_TOKEN + VIS_ARENA_JOB_ID are injected and
    LLM is used. Never set VIS_AGENT_DISABLE_LLM in a submission package.
    """
    if os.environ.get("VIS_AGENT_DISABLE_LLM", "").lower() in {"1", "true", "yes"}:
        return None, "LLM disabled by VIS_AGENT_DISABLE_LLM"
    cloud_available = bool(os.environ.get("VIS_ARENA_API_TOKEN") and os.environ.get("VIS_ARENA_JOB_ID"))
    local_available = bool(os.environ.get("OPENAI_API_KEY"))
    if not (cloud_available or local_available):
        return None, "No LLM credentials available; deterministic fallback used"
    try:
        from llm_client import make_llm_client
    except Exception as exc:
        return None, f"llm_client import failed: {exc}"

    model = _choose_model(model_env=model_env, cloud=cloud_available)
    try:
        client = make_llm_client(purpose)
        response = client.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_payload},
            ],
            tools=[],
            tool_choice=None,
        )
        text = _extract_text(response)
        parsed = find_json_object(text)
        if parsed is None:
            return None, f"Model response did not contain valid JSON (model={model})"
        return parsed, None
    except BaseException as exc:  # catches SystemExit raised by template client when no key exists
        return None, f"LLM call failed ({model}): {exc}"


def _choose_model(*, model_env: str, cloud: bool) -> str:
    explicit = os.environ.get(model_env) or os.environ.get("VIS_AGENT_CLOUD_MODEL")
    if explicit:
        return explicit
    if cloud:
        available = _cloud_allow_list()
        for preferred in _CLOUD_MODEL_PREFERENCE:
            if preferred in available:
                return preferred
        return available[0] if available else _CLOUD_MODEL_PREFERENCE[1]
    return os.environ.get("VIS_ARENA_LOCAL_MODEL", "gpt-4o")


def _cloud_allow_list() -> list[str]:
    return [
        item.strip()
        for item in os.environ.get(
            "VIS_ARENA_LLM_MODELS",
            ",".join(_CLOUD_MODEL_PREFERENCE),
        ).split(",")
        if item.strip()
    ]


def _extract_text(response: Any) -> str:
    if isinstance(response, str):
        return response
    if not isinstance(response, dict):
        return str(response)
    content = response.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                text = block.get("text") or block.get("content")
                if text:
                    parts.append(str(text))
        return "\n".join(parts)
    return str(response.get("text") or response.get("message") or response)
