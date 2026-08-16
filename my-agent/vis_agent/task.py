from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

from .models import TaskSpec
from .utils import compact_text


FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n?", flags=re.S)


def parse_task(path: Path) -> TaskSpec:
    text = path.read_text(encoding="utf-8", errors="replace")
    frontmatter: dict[str, Any] = {}
    body = text
    match = FRONTMATTER_RE.match(text)
    if match:
        try:
            parsed = yaml.safe_load(match.group(1)) or {}
            if isinstance(parsed, dict):
                frontmatter = parsed
        except Exception:
            frontmatter = {}
        body = text[match.end() :]

    title = str(frontmatter.get("title") or "").strip()
    if not title:
        heading = re.search(r"^#\s+(.+)$", body, flags=re.M)
        title = heading.group(1).strip() if heading else "Automated data visualization report"

    task_id = str(frontmatter.get("id") or frontmatter.get("task_id") or "unknown-task")
    return TaskSpec(id=task_id, title=compact_text(title, 160), body=body.strip(), frontmatter=frontmatter)
