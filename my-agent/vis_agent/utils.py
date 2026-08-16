from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, is_dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterable

import pandas as pd


NULL_STRINGS = {"", "na", "n/a", "null", "none", "nan", "missing", "-"}
TOKEN_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9_\-]{1,}")


def slugify(value: str, *, fallback: str = "item") -> str:
    value = re.sub(r"[^a-zA-Z0-9]+", "-", str(value).strip().lower()).strip("-")
    return value or fallback


def unique_name(base: str, existing: Iterable[str]) -> str:
    taken = set(existing)
    if base not in taken:
        return base
    i = 2
    while f"{base}-{i}" in taken:
        i += 1
    return f"{base}-{i}"


def tokenize(text: str) -> set[str]:
    return {m.group(0).lower() for m in TOKEN_RE.finditer(text or "")}


def humanize_field(name: Any) -> str:
    """Render a column name as prose without destroying its capitalisation.

    ``str.title()`` would turn ``CitationCount_CrossRef`` into
    ``Citationcount Crossref``, so split on camelCase and separators instead and
    only capitalise words that are already all lowercase.
    """
    raw = str(name or "").strip()
    if not raw:
        return ""
    spaced = re.sub(r"[_\-.]+", " ", raw)
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", spaced)
    spaced = re.sub(r"(?<=[A-Z])(?=[A-Z][a-z])", " ", spaced)
    words = [word for word in spaced.split() if word]
    return " ".join(word.capitalize() if word.islower() else word for word in words) or raw


def compact_text(text: str, limit: int = 220) -> str:
    value = re.sub(r"\s+", " ", str(text or "")).strip()
    if len(value) <= limit:
        return value
    return value[: max(0, limit - 1)].rstrip() + "…"


def safe_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def safe_number(value: Any, digits: int = 4) -> int | float | None:
    number = safe_float(value)
    if number is None:
        return None
    if abs(number - round(number)) < 10 ** (-(digits + 1)):
        return int(round(number))
    return round(number, digits)


def format_number(value: Any, *, percent: bool = False) -> str:
    number = safe_float(value)
    if number is None:
        return str(value) if value not in (None, "") else "n/a"
    if percent:
        return f"{number:.1%}"
    magnitude = abs(number)
    if magnitude >= 1_000_000_000:
        return f"{number / 1_000_000_000:.2f}B".rstrip("0").rstrip(".")
    if magnitude >= 1_000_000:
        return f"{number / 1_000_000:.2f}M".rstrip("0").rstrip(".")
    if magnitude >= 1_000:
        return f"{number:,.0f}" if abs(number - round(number)) < 1e-9 else f"{number:,.2f}".rstrip("0").rstrip(".")
    if abs(number - round(number)) < 1e-9:
        return f"{int(round(number)):,}"
    return f"{number:.3f}".rstrip("0").rstrip(".")


def normalize_scalar(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, str):
        stripped = value.strip()
        return None if stripped.lower() in NULL_STRINGS else stripped
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    if hasattr(value, "item"):
        try:
            value = value.item()
        except Exception:
            pass
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, float):
        return safe_number(value)
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    return str(value)


def json_safe(value: Any) -> Any:
    if is_dataclass(value):
        return json_safe(asdict(value))
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(v) for v in value]
    if isinstance(value, pd.DataFrame):
        return [json_safe(row) for row in value.where(pd.notna(value), None).to_dict(orient="records")]
    if isinstance(value, pd.Series):
        return [json_safe(v) for v in value.tolist()]
    return normalize_scalar(value)


def stable_hash(value: Any) -> str:
    raw = json.dumps(json_safe(value), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe(value), indent=2, ensure_ascii=False), encoding="utf-8")


def script_json(value: Any) -> str:
    payload = json.dumps(json_safe(value), ensure_ascii=False, separators=(",", ":"))
    # JSON.parse reads \u003c as "<", but an HTML scanner sees no tag at all, so
    # embedded values can neither close the script nor be rewritten as markup.
    return payload.replace("<", "\\u003c")


def find_json_object(text: str) -> dict[str, Any] | list[Any] | None:
    if not text:
        return None
    cleaned = text.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", cleaned, flags=re.S | re.I)
    if fenced:
        cleaned = fenced.group(1).strip()
    for candidate in (cleaned,):
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, (dict, list)):
                return parsed
        except Exception:
            pass
    starts = [i for i, ch in enumerate(cleaned) if ch in "{["]
    for start in starts[:20]:
        opening = cleaned[start]
        closing = "}" if opening == "{" else "]"
        depth = 0
        in_string = False
        escaped = False
        for i in range(start, len(cleaned)):
            ch = cleaned[i]
            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
                continue
            if ch == '"':
                in_string = True
            elif ch == opening:
                depth += 1
            elif ch == closing:
                depth -= 1
                if depth == 0:
                    try:
                        parsed = json.loads(cleaned[start : i + 1])
                        if isinstance(parsed, (dict, list)):
                            return parsed
                    except Exception:
                        break
    return None
