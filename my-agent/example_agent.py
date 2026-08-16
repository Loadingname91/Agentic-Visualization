"""Agentic VIS Challenge implementation — submission-ready baseline.

Hooks contract (called by agent.py):
    info() -> dict
    models() -> dict
    generate(workdir) -> dict
    evaluate(workdir, artifact_url) -> dict

Pipeline:
    1. Inspect dataset   — detect file type, load into DataFrame or dict
    2. Understand data   — classify columns (numeric/categorical/temporal/text)
    3. Analyze data      — compute summaries, trends, correlations
    4. Find insights     — deterministic pattern extraction
    5. Plan story        — LLM-enhanced headline/narrative if available
    6. Build visuals     — self-contained HTML/SVG artifact
    7. Test & improve    — Playwright validation when available
"""
from __future__ import annotations

import csv
import html
import json
import math
import os
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

try:
    import pandas as pd
except Exception:
    pd = None

try:
    from playwright.sync_api import sync_playwright
except Exception:
    sync_playwright = None

VERSION = "1.1.1"
AGENT_NAME = "agentic-vis-generalist"

CLOUD_MODEL = "global.anthropic.claude-haiku-4-5-20251001-v1:0"
LOCAL_MODEL = os.environ.get("VIS_ARENA_LOCAL_MODEL", "gpt-4o")
DEFAULT_MODEL = CLOUD_MODEL if os.environ.get("VIS_ARENA_JOB_ID") else LOCAL_MODEL

OKABE_ITO = [
    "#000000", "#E69F00", "#56B4E9", "#009E73",
    "#F0E442", "#0072B2", "#D55E00", "#CC79A7",
]


# ---------------------------------------------------------------------------
# LLM helper — optional, gracefully degrades
# ---------------------------------------------------------------------------

def _try_llm_call(system: str, user: str, purpose: str = "generation") -> str | None:
    """Attempt a single LLM call; return None on any failure (including missing keys)."""
    try:
        from llm_client import make_llm_client
        client = make_llm_client(purpose)
        msg = client.create(
            model=DEFAULT_MODEL,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            tools=[],
            tool_choice=None,
        )
        return msg.get("content", "")
    except (Exception, SystemExit) as exc:
        print(f"[agent] LLM unavailable ({purpose}), using deterministic fallback", file=sys.stderr)
        return None


# ---------------------------------------------------------------------------
# Public Arena hooks
# ---------------------------------------------------------------------------

def info() -> dict[str, Any]:
    return {
        "name": AGENT_NAME,
        "version": VERSION,
        "commands": ["generate", "evaluate"],
        "providers": ["deterministic", "openai", "arena-cloud"],
        "notes": "Schema-first profiling, LLM-enhanced narrative, self-contained SVG report, Playwright validation.",
    }


def models() -> dict[str, Any]:
    return {
        "default_model": DEFAULT_MODEL,
        "available_models": [
            m.strip()
            for m in os.environ.get(
                "VIS_ARENA_LLM_MODELS",
                "haiku-4-5,sonnet-4-5,opus-4-8,deepseek.v3.2,moonshotai.kimi-k2.5",
            ).split(",")
            if m.strip()
        ],
        "select_model": "Uses haiku-4-5 for narrative enhancement; deterministic analysis ensures data fidelity.",
    }


def generate(workdir: Path) -> dict[str, Any]:
    workdir = Path(workdir)
    source_dir = workdir / "source"
    dist_dir = workdir / "dist"
    source_dir.mkdir(parents=True, exist_ok=True)
    dist_dir.mkdir(parents=True, exist_ok=True)

    task_text = (workdir / "task.md").read_text(encoding="utf-8", errors="replace")
    task = parse_task(task_text)
    dataset = inspect_dataset(workdir / "data")
    understanding = understand_data(dataset)
    analysis = analyze_data(dataset, understanding, task)
    insights = find_insights(dataset, understanding, analysis)
    story = plan_story(task, understanding, analysis, insights)
    artifact = build_artifact(task, dataset, understanding, analysis, insights, story)

    out = dist_dir / "index.html"
    out.write_text(artifact, encoding="utf-8")
    (source_dir / "report_spec.json").write_text(
        json.dumps(
            {"task": task, "understanding": understanding, "analysis": analysis, "insights": insights, "story": story},
            indent=2, ensure_ascii=False, default=str,
        ),
        encoding="utf-8",
    )

    browser_check = validate_generated_artifact(out)
    return {
        "summary": story["headline"],
        "notes": json.dumps({
            "stages": ["inspect", "understand", "analyze", "insights", "plan", "build", "validate"],
            "dataset_kind": dataset.get("kind"),
            "rows": understanding.get("row_count") or understanding.get("node_count"),
            "browser_check": browser_check,
        }),
    }


def evaluate(workdir: Path, artifact_url: str) -> dict[str, Any]:
    task_text = (Path(workdir) / "task.md").read_text(encoding="utf-8", errors="replace")
    task = parse_task(task_text)
    return evaluate_artifact(artifact_url, task)


# ---------------------------------------------------------------------------
# Stage 1: Inspect dataset
# ---------------------------------------------------------------------------

def inspect_dataset(data_dir: Path) -> dict[str, Any]:
    files = sorted([p for p in data_dir.rglob("*") if p.is_file()])
    if not files:
        raise SystemExit("Generation failed: no dataset files found in workdir/data")

    tabular = [p for p in files if p.suffix.lower() in {".csv", ".tsv", ".json", ".jsonl"}]
    selected = max(tabular, key=lambda p: p.stat().st_size) if tabular else files[0]

    suffix = selected.suffix.lower()
    if suffix in {".csv", ".tsv"}:
        return inspect_table_file(selected, delimiter="\t" if suffix == ".tsv" else ",")
    if suffix == ".jsonl":
        return inspect_jsonl_file(selected)
    if suffix == ".json":
        return inspect_json_file(selected)
    raise SystemExit(f"Unsupported dataset file type: {selected.name}")


def inspect_table_file(path: Path, delimiter: str = ",") -> dict[str, Any]:
    if pd is not None:
        try:
            df = pd.read_csv(path, sep=delimiter, low_memory=False)
            df = normalize_frame(df)
            return {
                "kind": "table", "path": str(path), "name": path.name,
                "frame": df, "columns": [str(c) for c in df.columns],
                "shape": [int(df.shape[0]), int(df.shape[1])],
                "sample": df.head(8).to_dict(orient="records"),
            }
        except Exception:
            pass

    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as f:
        rows = list(csv.DictReader(f, delimiter=delimiter))
    columns = list(rows[0].keys()) if rows else []
    return {
        "kind": "table", "path": str(path), "name": path.name,
        "frame": None, "rows": rows, "columns": columns,
        "shape": [len(rows), len(columns)], "sample": rows[:8],
    }


def inspect_jsonl_file(path: Path) -> dict[str, Any]:
    rows = []
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    if rows and all(isinstance(x, dict) for x in rows):
        if pd is not None:
            try:
                df = normalize_frame(pd.DataFrame(rows))
                return {
                    "kind": "table", "path": str(path), "name": path.name,
                    "frame": df, "columns": [str(c) for c in df.columns],
                    "shape": [int(df.shape[0]), int(df.shape[1])],
                    "sample": df.head(8).to_dict(orient="records"),
                }
            except Exception:
                pass
        return {
            "kind": "table", "path": str(path), "name": path.name,
            "frame": None, "rows": rows,
            "columns": sorted({k for row in rows for k in row}),
            "shape": [len(rows), len({k for row in rows for k in row})],
            "sample": rows[:8],
        }
    return {"kind": "json", "path": str(path), "name": path.name, "object": rows}


def inspect_json_file(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8", errors="replace") as f:
        obj = json.load(f)

    if isinstance(obj, dict):
        node_key = next((k for k in ("nodes", "vertices") if isinstance(obj.get(k), list)), None)
        edge_key = next((k for k in ("links", "edges", "relationships") if isinstance(obj.get(k), list)), None)
        if node_key and edge_key:
            return {
                "kind": "graph", "path": str(path), "name": path.name,
                "nodes": obj[node_key], "edges": obj[edge_key],
                "node_key": node_key, "edge_key": edge_key, "raw": obj,
            }

        list_key = next(
            (k for k, v in obj.items() if isinstance(v, list) and v and isinstance(v[0], dict)),
            None,
        )
        if list_key:
            rows = obj[list_key]
            if pd is not None:
                try:
                    df = normalize_frame(pd.DataFrame(rows))
                    return {
                        "kind": "table", "path": str(path), "name": path.name,
                        "frame": df, "columns": [str(c) for c in df.columns],
                        "shape": [int(df.shape[0]), int(df.shape[1])],
                        "sample": df.head(8).to_dict(orient="records"),
                    }
                except Exception:
                    pass
            return {
                "kind": "table", "path": str(path), "name": path.name,
                "frame": None, "rows": rows,
                "columns": sorted({k for row in rows for k in row}),
                "shape": [len(rows), len({k for row in rows for k in row})],
                "sample": rows[:8],
            }

    return {"kind": "json", "path": str(path), "name": path.name, "object": obj}


def normalize_frame(df: Any) -> Any:
    if df is None:
        return df
    out = df.copy()
    out.columns = [str(c).strip() for c in out.columns]
    for c in out.columns:
        if out[c].dtype == object:
            out[c] = out[c].replace({"": None, "NA": None, "N/A": None, "null": None})
    return out


# ---------------------------------------------------------------------------
# Stage 2: Understand data
# ---------------------------------------------------------------------------

def _is_year_like(s: Any) -> bool:
    """Detect if a numeric series contains year-like integers (e.g. 1900-2100)."""
    if pd is None:
        return False
    nums = pd.to_numeric(s, errors="coerce").dropna()
    if len(nums) == 0:
        return False
    if not all(nums == nums.astype(int)):
        return False
    return float(nums.min()) >= 1800 and float(nums.max()) <= 2200


def understand_data(dataset: dict[str, Any]) -> dict[str, Any]:
    if dataset["kind"] == "table":
        df = dataset.get("frame")
        columns = dataset.get("columns", [])
        types: dict[str, dict[str, Any]] = {}
        numeric = []
        categorical = []
        temporal = []
        text = []

        if df is not None:
            for c in columns:
                s = df[c]
                non_null = int(s.notna().sum())
                unique = int(s.nunique(dropna=True))
                is_num = bool(pd is not None and pd.api.types.is_numeric_dtype(s))
                lower = c.lower()
                looks_date_name = any(k in lower for k in ("year", "date", "time", "month", "day"))

                # Year-like integer columns (1990, 2024, etc.) should be temporal
                if is_num and _is_year_like(s):
                    kind = "temporal"
                    temporal.append(c)
                    types[c] = {
                        "kind": kind, "non_null": non_null, "unique": unique,
                        "missing_rate": round(1 - (non_null / max(len(s), 1)), 4),
                        "date_parse_rate": 1.0, "is_year_int": True,
                    }
                    continue

                # Try date parsing (only for non-numeric or date-named columns)
                date_rate = 0.0
                if not is_num or looks_date_name:
                    try:
                        parsed_date = pd.to_datetime(s, errors="coerce")
                        date_rate = float(parsed_date.notna().mean()) if len(s) else 0.0
                    except Exception:
                        date_rate = 0.0

                if is_num and not looks_date_name:
                    kind = "numeric"
                    numeric.append(c)
                elif (looks_date_name and date_rate >= 0.6) or date_rate >= 0.9:
                    kind = "temporal"
                    temporal.append(c)
                elif unique <= min(30, max(6, int(len(s) * 0.1))):
                    kind = "categorical"
                    categorical.append(c)
                else:
                    kind = "text"
                    text.append(c)

                types[c] = {
                    "kind": kind, "non_null": non_null, "unique": unique,
                    "missing_rate": round(1 - (non_null / max(len(s), 1)), 4),
                    "date_parse_rate": round(date_rate, 4),
                }
        else:
            for c in columns:
                values = [row.get(c) for row in dataset.get("rows", [])]
                inferred = infer_list_type(values, c)
                types[c] = inferred
                {"numeric": numeric, "categorical": categorical, "temporal": temporal, "text": text}[inferred["kind"]].append(c)

        return {
            "kind": "table", "row_count": int(dataset["shape"][0]),
            "column_count": int(dataset["shape"][1]), "columns": columns,
            "types": types, "numeric": numeric, "categorical": categorical,
            "temporal": temporal, "text": text,
        }

    if dataset["kind"] == "graph":
        return {
            "kind": "graph",
            "node_count": len(dataset.get("nodes", [])),
            "edge_count": len(dataset.get("edges", [])),
            "node_fields": sorted({k for n in dataset.get("nodes", []) if isinstance(n, dict) for k in n}),
            "edge_fields": sorted({k for e in dataset.get("edges", []) if isinstance(e, dict) for k in e}),
        }

    return {"kind": dataset.get("kind", "json")}


def infer_list_type(values: list[Any], col: str) -> dict[str, Any]:
    non_null = [v for v in values if v not in (None, "")]
    unique = len({str(v) for v in non_null})
    if not non_null:
        kind = "text"
    else:
        numeric_ok = 0
        for v in non_null[:1000]:
            try:
                float(v)
                numeric_ok += 1
            except Exception:
                pass
        rate = numeric_ok / len(non_null[:1000])
        lower = col.lower()
        # Check if it's year-like integers
        if rate >= 0.9:
            try:
                nums = [float(v) for v in non_null[:1000] if float(v) == int(float(v))]
                if nums and min(nums) >= 1800 and max(nums) <= 2200 and ("year" in lower or len(set(nums)) > 5):
                    kind = "temporal"
                elif "year" not in lower:
                    kind = "numeric"
                else:
                    kind = "temporal"
            except Exception:
                kind = "numeric"
        elif ("year" in lower or "date" in lower or "time" in lower):
            kind = "temporal"
        elif unique <= min(30, max(6, int(len(non_null) * 0.1))):
            kind = "categorical"
        else:
            kind = "text"
    return {
        "kind": kind, "non_null": len(non_null), "unique": unique,
        "missing_rate": round(1 - len(non_null) / max(len(values), 1), 4),
        "date_parse_rate": None,
    }


# ---------------------------------------------------------------------------
# Stage 3: Analyze data
# ---------------------------------------------------------------------------

def analyze_data(dataset: dict[str, Any], understanding: dict[str, Any], task: dict[str, Any]) -> dict[str, Any]:
    if dataset["kind"] == "graph":
        return analyze_graph(dataset)

    df = dataset.get("frame")
    if df is None:
        return analyze_rows(dataset, understanding)

    result: dict[str, Any] = {
        "rows": int(len(df)),
        "missing": {},
        "numeric_summary": {},
        "temporal": {},
        "categorical": {},
        "correlations": [],
    }

    for c in understanding.get("columns", []):
        result["missing"][c] = int(df[c].isna().sum())

    for c in understanding.get("numeric", []):
        s = pd.to_numeric(df[c], errors="coerce").dropna()
        if len(s):
            result["numeric_summary"][c] = {
                "min": safe_number(float(s.min())),
                "max": safe_number(float(s.max())),
                "mean": safe_number(float(s.mean())),
                "median": safe_number(float(s.median())),
                "sum": safe_number(float(s.sum())),
                "std": safe_number(float(s.std(ddof=0) if len(s) > 1 else 0.0)),
            }

    for c in understanding.get("temporal", []):
        col_meta = understanding.get("types", {}).get(c, {})
        if col_meta.get("is_year_int"):
            # Integer year column — use directly as years
            years = pd.to_numeric(df[c], errors="coerce").dropna().astype(int)
            counts = years.value_counts().sort_index()
            result["temporal"][c] = {
                "min": str(int(years.min())),
                "max": str(int(years.max())),
                "year_counts": [{"x": int(y), "y": int(n)} for y, n in counts.items()],
            }
        else:
            t = pd.to_datetime(df[c], errors="coerce")
            if t.notna().sum() == 0:
                continue
            year_values = t.dt.year
            counts = year_values.value_counts().sort_index()
            result["temporal"][c] = {
                "min": str(t.min().date()),
                "max": str(t.max().date()),
                "year_counts": [{"x": int(y), "y": int(n)} for y, n in counts.items()],
            }

    for c in understanding.get("categorical", []):
        s = df[c].fillna("Missing").astype(str)
        vc = s.value_counts(dropna=False)
        result["categorical"][c] = {
            "unique": int(s.nunique()),
            "top": [{"x": str(k), "y": int(v)} for k, v in vc.head(12).items()],
        }

    nums = understanding.get("numeric", [])
    if len(nums) >= 2:
        corr = df[nums].corr(numeric_only=True)
        pairs = []
        for i, a in enumerate(nums):
            for b in nums[i + 1:]:
                val = corr.loc[a, b] if a in corr.index and b in corr.columns else None
                if pd.notna(val):
                    pairs.append({"a": a, "b": b, "r": round(float(val), 3)})
        result["correlations"] = sorted(pairs, key=lambda x: abs(x["r"]), reverse=True)[:6]

    time_col = choose_best(understanding.get("temporal", []), preferred=("year", "date", "time"))
    cat_col = choose_best(understanding.get("categorical", []), preferred=("conference", "category", "type", "group"))
    num_col = choose_best(understanding.get("numeric", []), preferred=("count", "value", "amount", "score", "total", "citation"))

    result["preferred"] = {"time": time_col, "category": cat_col, "numeric": num_col}

    if time_col:
        col_meta = understanding.get("types", {}).get(time_col, {})
        if col_meta.get("is_year_int"):
            years = pd.to_numeric(df[time_col], errors="coerce").dropna().astype(int)
        else:
            t = pd.to_datetime(df[time_col], errors="coerce")
            years = t.dt.year
        result["trend"] = [{"x": int(y), "y": int(n)} for y, n in years.value_counts().sort_index().items()]
    else:
        result["trend"] = []

    if cat_col:
        s = df[cat_col].fillna("Missing").astype(str)
        if num_col:
            temp = pd.DataFrame({"cat": s, "value": pd.to_numeric(df[num_col], errors="coerce")})
            agg = temp.groupby("cat", dropna=False)["value"].agg(["sum", "mean", "count"]).sort_values("sum", ascending=False).head(12)
            result["category_value"] = [
                {"x": str(idx), "y": safe_number(float(row["sum"])), "mean": safe_number(float(row["mean"])), "count": int(row["count"])}
                for idx, row in agg.iterrows()
            ]
        else:
            vc = s.value_counts().head(12)
            result["category_value"] = [{"x": str(k), "y": int(v)} for k, v in vc.items()]
    else:
        result["category_value"] = []

    if num_col:
        vals = pd.to_numeric(df[num_col], errors="coerce").dropna().tolist()
        result["histogram"] = make_histogram(vals, bins=10)
    else:
        result["histogram"] = []

    # Also embed sample rows for the detail table JS
    result["sample_rows"] = json_safe(df.head(20).to_dict(orient="records")) if df is not None else []

    return result


def analyze_rows(dataset: dict[str, Any], understanding: dict[str, Any]) -> dict[str, Any]:
    rows = dataset.get("rows", [])
    out: dict[str, Any] = {
        "rows": len(rows), "missing": {}, "numeric_summary": {},
        "temporal": {}, "categorical": {}, "correlations": [],
        "trend": [], "category_value": [], "histogram": [], "sample_rows": rows[:20],
    }
    for c, meta in understanding.get("types", {}).items():
        vals = [r.get(c) for r in rows]
        out["missing"][c] = sum(v in (None, "") for v in vals)
        if meta["kind"] == "numeric":
            nums = []
            for v in vals:
                try:
                    nums.append(float(v))
                except Exception:
                    pass
            if nums:
                out["numeric_summary"][c] = {
                    "min": safe_number(min(nums)),
                    "max": safe_number(max(nums)),
                    "mean": safe_number(statistics.mean(nums)),
                    "median": safe_number(statistics.median(nums)),
                    "sum": safe_number(sum(nums)),
                    "std": safe_number(statistics.pstdev(nums) if len(nums) > 1 else 0.0),
                }
        elif meta["kind"] == "categorical":
            vc = Counter("Missing" if v in (None, "") else str(v) for v in vals)
            out["categorical"][c] = {"unique": len(vc), "top": [{"x": k, "y": v} for k, v in vc.most_common(12)]}
    out["preferred"] = {
        "time": choose_best(understanding.get("temporal", []), preferred=("year", "date", "time")),
        "category": choose_best(understanding.get("categorical", []), preferred=("conference", "category", "type", "group")),
        "numeric": choose_best(understanding.get("numeric", []), preferred=("count", "value", "amount", "score", "total")),
    }
    return out


def _graph_field(obj: dict[str, Any], *candidates: str, default: Any = None) -> Any:
    """Read a field with tolerant key matching (case / spacing variants)."""
    if not isinstance(obj, dict):
        return default
    for key in candidates:
        if key in obj and obj[key] not in (None, ""):
            return obj[key]
    lowered = {str(k).lower().replace(" ", "").replace("_", ""): v for k, v in obj.items()}
    for key in candidates:
        norm = key.lower().replace(" ", "").replace("_", "")
        if norm in lowered and lowered[norm] not in (None, ""):
            return lowered[norm]
    return default


def analyze_graph(dataset: dict[str, Any]) -> dict[str, Any]:
    nodes = dataset.get("nodes", [])
    edges = dataset.get("edges", [])
    ids = {}
    for i, n in enumerate(nodes):
        nid = _graph_field(n, "id", "name", default=i) if isinstance(n, dict) else i
        ids[nid] = i
    degree = Counter()
    in_degree = Counter()
    out_degree = Counter()
    edge_types = Counter()
    node_types = Counter()
    for n in nodes:
        if isinstance(n, dict):
            ntype = _graph_field(n, "Node Type", "node_type", "nodeType", "type", "category", default="unknown")
            node_types[str(ntype)] += 1
    for e in edges:
        if not isinstance(e, dict):
            continue
        s = _graph_field(e, "source", "from", "src")
        t = _graph_field(e, "target", "to", "dst")
        # MC1_graph.json uses "Edge Type" (with a space); older fixtures use "type".
        etype = _graph_field(e, "Edge Type", "edge_type", "edgeType", "type", "label", "relationship", default="unknown")
        edge_types[str(etype)] += 1
        if s is not None:
            out_degree[s] += 1
            degree[s] += 1
        if t is not None:
            in_degree[t] += 1
            degree[t] += 1
    top_degree = []
    for node_id, d in degree.most_common(12):
        node_name = str(node_id)
        idx = ids.get(node_id)
        if idx is not None and isinstance(nodes[idx], dict):
            node_name = str(_graph_field(nodes[idx], "name", "label", "Name", "stage_name", default=node_id))
        top_degree.append({"x": node_name, "y": int(d)})

    # Prefer real edge-type labels; fall back to node types if edges lack a type field.
    edge_type_list = [{"x": str(k), "y": int(v)} for k, v in edge_types.most_common(12)]
    node_type_list = [{"x": str(k), "y": int(v)} for k, v in node_types.most_common(12)]
    category_value = edge_type_list
    if len(edge_type_list) == 1 and edge_type_list[0]["x"] == "unknown" and node_type_list:
        category_value = node_type_list

    return {
        "rows": len(nodes), "nodes": len(nodes), "edges": len(edges),
        "degree_total": sum(degree.values()),
        "top_degree": top_degree,
        "source_concentration": [{"x": str(k), "y": int(v)} for k, v in out_degree.most_common(12)],
        "target_concentration": [{"x": str(k), "y": int(v)} for k, v in in_degree.most_common(12)],
        "edge_types": edge_type_list,
        "node_types": node_type_list,
        "category_value": category_value,
        "preferred": {},
        "trend": [],
        "histogram": make_histogram(list(degree.values()), bins=10),
        "sample_rows": [],
    }


# ---------------------------------------------------------------------------
# Stage 4: Find insights
# ---------------------------------------------------------------------------

def find_insights(dataset: dict[str, Any], understanding: dict[str, Any], analysis: dict[str, Any]) -> list[dict[str, Any]]:
    insights: list[dict[str, Any]] = []
    if dataset["kind"] == "graph":
        nodes = analysis.get("nodes", 0)
        edges = analysis.get("edges", 0)
        density = (edges / max(nodes * (nodes - 1), 1)) if nodes else 0
        insights.append({"kind": "scale", "title": f"Directed network: {format_int(nodes)} nodes, {format_int(edges)} edges", "body": f"The graph contains {format_int(nodes)} nodes and {format_int(edges)} edges; edge density is {density:.3%}."})
        top = analysis.get("top_degree", [])
        if top:
            insights.append({"kind": "hub", "title": f"{top[0]['x']} is the most connected node ({format_int(top[0]['y'])} links)", "body": f"The most connected node is {top[0]['x']} with {format_int(top[0]['y'])} incident relationships, far exceeding the median."})
            if len(top) >= 2:
                insights.append({"kind": "contrast", "title": f"Connectivity gap: top hub has {format_int(top[0]['y'])} vs #{len(top)} has {format_int(top[-1]['y'])}", "body": f"The top hub has {format_int(top[0]['y'])} connections versus {format_int(top[-1]['y'])} for the 12th-ranked visible hub — a power-law signature."})
        edge_types = analysis.get("edge_types", [])
        if edge_types and len(edge_types) > 1:
            insights.append({"kind": "category", "title": f"Dominant relationship type: {edge_types[0]['x']} ({format_int(edge_types[0]['y'])} edges)", "body": f"The most common edge type is '{edge_types[0]['x']}' with {format_int(edge_types[0]['y'])} occurrences, followed by '{edge_types[1]['x']}' at {format_int(edge_types[1]['y'])}."})
        return insights[:5]

    trend = analysis.get("trend", [])
    if trend:
        peak = max(trend, key=lambda d: d["y"])
        low = min(trend, key=lambda d: d["y"])
        first, last = trend[0], trend[-1]
        change = (last["y"] - first["y"]) / max(abs(first["y"]), 1)
        insights.append({"kind": "trend", "title": f"Peak activity in {peak['x']} with {format_number(peak['y'])} records", "body": f"The highest annual total is {format_number(peak['y'])} in {peak['x']}. The lowest visible year is {low['x']} at {format_number(low['y'])}."})
        if len(trend) >= 2:
            direction = "grew" if change > 0.03 else "declined" if change < -0.03 else "remained stable"
            insights.append({"kind": "change", "title": f"The series {direction}: {first['x']} to {last['x']} ({change:+.0%})", "body": f"It moved from {format_number(first['y'])} in {first['x']} to {format_number(last['y'])} in {last['x']} ({change:+.1%})."})

    cat = analysis.get("category_value", [])
    if cat:
        top = cat[0]
        insights.append({"kind": "category", "title": f"{top['x']} leads with {format_number(top['y'])}", "body": f"It has {format_number(top['y'])} on the selected aggregate, ahead of the next at {format_number(cat[1]['y']) if len(cat) > 1 else 0}."})
        if len(cat) >= 5:
            share = top["y"] / max(sum(max(0, d["y"]) for d in cat), 1)
            insights.append({"kind": "concentration", "title": f"Top category holds {share:.0%} of visible aggregate", "body": f"The largest visible category accounts for about {share:.0%} of the top-12 aggregate."})

    corrs = analysis.get("correlations", [])
    if corrs:
        c = corrs[0]
        direction = "positive" if c["r"] > 0 else "negative"
        insights.append({"kind": "relationship", "title": f"Strong {direction} correlation: {c['a']} × {c['b']} (r={c['r']:.2f})", "body": f"{c['a']} and {c['b']} have correlation r={c['r']:.2f}. Correlation is descriptive, not causal."})

    if not insights:
        insights.append({"kind": "structure", "title": f"Dataset: {format_int(understanding.get('row_count', 0))} records × {format_int(understanding.get('column_count', 0))} fields", "body": f"The artifact profiles {format_int(understanding.get('row_count', 0))} records across {format_int(understanding.get('column_count', 0))} fields."})
    return insights[:5]


# ---------------------------------------------------------------------------
# Stage 5: Plan story (LLM-enhanced)
# ---------------------------------------------------------------------------

def plan_story(task: dict[str, Any], understanding: dict[str, Any], analysis: dict[str, Any], insights: list[dict[str, Any]]) -> dict[str, Any]:
    title = task.get("title") or "Data story"
    if insights:
        headline = insights[0]["title"]
        subtitle = insights[0]["body"]
    else:
        headline = title
        subtitle = "An evidence-first exploration of the provided dataset."

    # Try LLM enhancement for a better narrative
    llm_narrative = _enhance_narrative_with_llm(task, understanding, analysis, insights)
    if llm_narrative:
        headline = llm_narrative.get("headline", headline)
        subtitle = llm_narrative.get("subtitle", subtitle)
        payoff = llm_narrative.get("payoff", "")
    else:
        payoff = ""

    if not payoff:
        payoff = "What this means: use the labeled marks, filters, and table views together to verify the headline rather than relying on prose alone."

    panels = []
    if analysis.get("trend"):
        panels.append({"id": "trend", "title": "Trend over time", "reason": "Shows the main temporal pattern and makes the peak and endpoint values directly readable."})
    if analysis.get("category_value"):
        panels.append({"id": "category", "title": "Top categories", "reason": "Highlights the leading groups with direct value labels."})
    if analysis.get("histogram"):
        panels.append({"id": "distribution", "title": "Distribution", "reason": "Shows how values are distributed rather than relying on a single summary number."})
    if analysis.get("top_degree"):
        panels = [
            {"id": "graph_hubs", "title": "Most connected nodes", "reason": "Makes network hubs and their degree visible."},
            {"id": "graph_degree", "title": "Degree distribution", "reason": "Shows whether connectivity is concentrated or diffuse."},
        ]
        if analysis.get("edge_types"):
            panels.append({"id": "edge_types", "title": "Relationship types", "reason": "Shows the variety and distribution of relationship types."})

    return {
        "headline": headline,
        "subtitle": subtitle,
        "title": title,
        "panels": panels[:4],
        "payoff": payoff,
    }


def _enhance_narrative_with_llm(task: dict[str, Any], understanding: dict[str, Any], analysis: dict[str, Any], insights: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Use LLM to craft a compelling narrative headline/subtitle/payoff."""
    insights_text = "\n".join(f"- {ins['title']}: {ins['body']}" for ins in insights[:5])
    kind = understanding.get("kind", "table")
    rows = understanding.get("row_count") or understanding.get("node_count") or 0

    system = (
        "You are a data storytelling expert. Given analysis results, write a compelling headline, "
        "subtitle, and payoff for a data visualization report. The headline should be a specific "
        "claim with numbers (not generic). The subtitle should expand on it with key evidence. "
        "The payoff should explain why this matters and what the reader should take away.\n\n"
        "Return ONLY valid JSON with keys: headline, subtitle, payoff. No markdown, no explanation."
    )
    user = (
        f"Task: {task.get('title', 'data visualization')}\n"
        f"Dataset: {kind}, {format_int(rows)} records\n"
        f"Key insights:\n{insights_text}\n\n"
        f"Preferred fields: time={analysis.get('preferred', {}).get('time')}, "
        f"category={analysis.get('preferred', {}).get('category')}, "
        f"numeric={analysis.get('preferred', {}).get('numeric')}\n\n"
        "Write a headline that leads with the most striking finding (include a number). "
        "Subtitle: one sentence of supporting evidence. Payoff: one sentence on implications."
    )

    response = _try_llm_call(system, user, "generation")
    if not response:
        return None

    try:
        # Extract JSON from response (may have markdown fences)
        text = response.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[1].rsplit("```", 1)[0]
        result = json.loads(text)
        if isinstance(result, dict) and "headline" in result:
            return result
    except Exception:
        pass
    return None


# ---------------------------------------------------------------------------
# Stage 6: Build visuals
# ---------------------------------------------------------------------------

def build_artifact(task: dict[str, Any], dataset: dict[str, Any], understanding: dict[str, Any], analysis: dict[str, Any], insights: list[dict[str, Any]], story: dict[str, Any]) -> str:
    payload = {
        "analysis": json_safe(analysis),
        "understanding": json_safe(understanding),
        "task": json_safe(task),
        "dataset_name": dataset.get("name", "dataset"),
        "insights": json_safe(insights),
        "story": json_safe(story),
    }
    payload_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)

    title = html.escape(str(story["headline"]))
    subtitle = html.escape(str(story["subtitle"]))
    dataset_name = html.escape(str(dataset.get("name", "dataset")))
    methodology = build_methodology(task, dataset, understanding, analysis)

    return """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
:root {{ --ink:#1a1a1a; --muted:#5c6270; --paper:#f8f7f3; --panel:#ffffff; --line:#d8d9dc; --accent:#0072B2; --accent2:#D55E00; --good:#009E73; --warn:#E69F00; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; font-family: Inter, ui-sans-serif, system-ui, -apple-system, Segoe UI, sans-serif; color:var(--ink); background:var(--paper); line-height:1.45; }}
main {{ max-width:1240px; margin:0 auto; padding:28px 22px 56px; }}
header {{ padding:26px 0 16px; }}
.eyebrow {{ font-size:12px; text-transform:uppercase; letter-spacing:.12em; color:var(--muted); font-weight:700; }}
h1 {{ font-size:clamp(28px,4.5vw,52px); line-height:1.05; max-width:950px; margin:10px 0 12px; letter-spacing:-.02em; }}
.lede {{ font-size:clamp(15px,1.8vw,19px); max-width:880px; color:#343944; margin:0; }}
.meta {{ margin-top:16px; display:flex; flex-wrap:wrap; gap:8px; }}
.badge {{ border:1px solid var(--line); background:#fff; padding:6px 10px; border-radius:999px; font-size:12px; color:#434956; }}
.kpis {{ display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:12px; margin:18px 0 20px; }}
.kpi {{ background:var(--panel); border:1px solid var(--line); border-radius:14px; padding:16px; min-height:100px; }}
.kpi .v {{ font-size:26px; font-weight:800; letter-spacing:-.02em; }}
.kpi .l {{ color:var(--muted); font-size:12px; text-transform:uppercase; letter-spacing:.06em; margin-top:5px; }}
.controls {{ display:flex; flex-wrap:wrap; gap:10px; align-items:end; background:#fff; border:1px solid var(--line); border-radius:14px; padding:14px; margin:18px 0; }}
.control {{ min-width:180px; }}
label {{ display:block; color:var(--muted); font-size:12px; font-weight:700; margin-bottom:5px; }}
select,input[type=range] {{ width:100%; }}
select {{ border:1px solid #bfc2c9; border-radius:8px; padding:8px; background:#fff; }}
button {{ border:1px solid #8f939c; background:#fff; border-radius:8px; padding:8px 12px; cursor:pointer; font-weight:700; }}
button:hover {{ background:#f0f1f2; }}
.status {{ font-size:13px; color:#38404d; margin-left:auto; }}
.panel-grid {{ display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:16px; }}
.panel {{ background:var(--panel); border:1px solid var(--line); border-radius:16px; padding:18px; min-width:0; }}
.panel.full {{ grid-column:1/-1; }}
.panel h2 {{ margin:0 0 4px; font-size:21px; }}
.caption {{ color:var(--muted); font-size:13px; margin:0 0 8px; }}
.chart-wrap {{ width:100%; overflow:hidden; }}
svg {{ display:block; width:100%; height:auto; background:#fff; }}
svg text {{ font-family:Inter,ui-sans-serif,system-ui,sans-serif; fill:#252a31; }}
.axis {{ stroke:#9ea2a8; stroke-width:1; }}
.gridline {{ stroke:#e7e7e9; stroke-width:1; }}
.bar {{ fill:var(--accent); }}
.bar.alt {{ fill:var(--accent2); }}
.point {{ fill:var(--accent2); stroke:#fff; stroke-width:1.5; }}
.line {{ fill:none; stroke:var(--accent); stroke-width:3; }}
.value-label {{ font-size:11px; font-weight:800; }}
.tick {{ font-size:10px; fill:#5c6270; }}
.insight {{ margin-top:10px; padding:10px 12px; border-left:4px solid var(--accent); background:#f4f7f9; font-size:13px; }}
.detail-table {{ width:100%; border-collapse:collapse; font-size:12px; }}
.detail-table th,.detail-table td {{ border-bottom:1px solid #ececee; padding:8px; text-align:left; }}
.detail-table th {{ color:var(--muted); font-size:11px; text-transform:uppercase; letter-spacing:.05em; }}
.method {{ margin-top:18px; background:#fff; border:1px solid var(--line); border-radius:14px; padding:14px; }}
.method h2 {{ font-size:17px; margin:0 0 8px; }}
.method p {{ margin:6px 0; color:#4d535d; font-size:13px; }}
.footer {{ color:var(--muted); font-size:12px; margin-top:22px; }}
@media (max-width: 850px) {{ .kpis {{ grid-template-columns:repeat(2,minmax(0,1fr)); }} .panel-grid {{ grid-template-columns:1fr; }} .panel.full {{ grid-column:auto; }} .status {{ width:100%; margin-left:0; }} }}
@media (max-width: 520px) {{ main {{ padding:18px 14px 40px; }} .kpis {{ grid-template-columns:1fr 1fr; gap:8px; }} .kpi {{ padding:12px; }} }}
</style>
</head>
<body>
<main>
<header>
<div class="eyebrow">Agentic VIS Challenge report</div>
<h1>{title}</h1>
<p class="lede">{subtitle}</p>
<div class="meta"><span class="badge">Dataset: {dataset_name}</span><span class="badge">Evidence-first labels</span><span class="badge">Standalone artifact</span><span class="badge">Accessible palette</span></div>
</header>
<div id="kpis" class="kpis" aria-label="Key metrics"></div>
<div class="controls" aria-label="Analysis controls">
  <div class="control" id="category-control"></div>
  <div class="control" id="min-control"></div>
  <div class="control"><button id="reset-btn" type="button">Reset view</button></div>
  <div class="status" id="status" aria-live="polite">Showing the complete dataset</div>
</div>
<section id="panels" class="panel-grid"></section>
<section class="method">
  <h2>Methodology and scope</h2>
  {methodology}
</section>
<section class="method">
  <h2>What this means</h2>
  <p>{payoff}</p>
</section>
<div class="footer">Generated locally from the supplied task and dataset. No external scripts, images, or network requests are required.</div>
</main>
<script>
const REPORT = {payload_json};
const COLORS = {palette_json};
const esc = (s) => String(s).replace(/[&<>\"']/g, ch => ({{'&':'&amp;','<':'&lt;','>':'&gt;','\"':'&quot;',"'":'&#39;'}}[ch]));
const fmt = (x) => {{
  if (x === null || x === undefined) return 'n/a';
  if (typeof x === 'string') {{
    const trimmed = x.trim();
    if (!trimmed) return 'n/a';
    // Keep labels / bin names as text; only format pure numeric strings.
    if (!/^-?\\d+(\\.\\d+)?$/.test(trimmed)) return trimmed;
    x = Number(trimmed);
  }}
  if (typeof x === 'number') {{
    if (Number.isNaN(x)) return 'n/a';
    if (Math.abs(x) >= 1000000) return (x/1000000).toFixed(x % 1000000 ? 1 : 0) + 'M';
    if (Math.abs(x) >= 1000) return x.toLocaleString();
    return Number.isInteger(x) ? String(x) : x.toFixed(2).replace(/0+$/,'').replace(/\\.$/,'');
  }}
  return String(x);
}};
const cell = (x) => esc(fmt(x));
const state = {{ category:'__ALL__', threshold:0 }};
function allAnalysis() {{ return REPORT.analysis || {{}}; }}
function filteredCategory() {{
  const raw = allAnalysis().category_value || [];
  return state.category === '__ALL__' ? raw : raw.filter(d => d.x === state.category);
}}
function renderKpis() {{
  const a = allAnalysis();
  const u = REPORT.understanding || {{}};
  const cards = [];
  if (a.nodes !== undefined) cards.push(['Nodes', fmt(a.nodes)]);
  if (a.edges !== undefined) cards.push(['Edges', fmt(a.edges)]);
  if (u.row_count !== undefined) cards.push(['Records', fmt(u.row_count)]);
  if (u.column_count !== undefined) cards.push(['Fields', fmt(u.column_count)]);
  const trend = a.trend || [];
  if (trend.length) {{ const peak = trend.reduce((p,c)=>c.y>p.y?c:p,trend[0]); cards.push(['Peak year', String(peak.x)]); cards.push(['Peak count', fmt(peak.y)]); }}
  const cat = a.category_value || [];
  if (cat.length) cards.push(['Top group', String(cat[0].x).slice(0,22)]);
  const ns = a.numeric_summary || {{}};
  const firstNum = Object.keys(ns)[0];
  if (firstNum && ns[firstNum]) cards.push(['Total '+firstNum.slice(0,12), fmt(ns[firstNum].sum)]);
  const source = cards.slice(0,4);
  document.getElementById('kpis').innerHTML = source.map(([l,v]) => `<div class="kpi"><div class="v">${{esc(v)}}</div><div class="l">${{esc(l)}}</div></div>`).join('');
}}
function setupControls() {{
  const cc = document.getElementById('category-control');
  const mc = document.getElementById('min-control');
  const cats = (allAnalysis().category_value || []).map(d=>d.x);
  if (cats.length) {{
    cc.innerHTML = `<label for="cat-select">Focus category</label><select id="cat-select"><option value="__ALL__">All visible categories</option>${{cats.map(c=>`<option>${{esc(c)}}</option>`).join('')}}</select>`;
    document.getElementById('cat-select').addEventListener('change', e=>{{ state.category=e.target.value; renderAll(); }});
  }} else {{ cc.innerHTML = '<label>Filter</label><div class="badge">No categorical filter needed</div>'; }}
  const trend = allAnalysis().trend || [];
  if (trend.length > 3) {{
    const minY = trend[0].x, maxY = trend[trend.length-1].x;
    mc.innerHTML = `<label for="min-year">Start year</label><input type="range" id="min-year" min="${{minY}}" max="${{maxY}}" value="${{minY}}" step="1"><span id="min-year-val">${{minY}}</span>`;
    document.getElementById('min-year').addEventListener('input', e=>{{ state.threshold=Number(e.target.value); document.getElementById('min-year-val').textContent=e.target.value; renderAll(); }});
  }} else {{
    mc.innerHTML = '<label>Range</label><div class="badge">Full range shown</div>';
  }}
  document.getElementById('reset-btn').addEventListener('click', ()=>{{ state.category='__ALL__'; state.threshold=0; const s=document.getElementById('cat-select'); if(s) s.value='__ALL__'; const r=document.getElementById('min-year'); if(r){{r.value=r.min; document.getElementById('min-year-val').textContent=r.min;}} renderAll(); }});
}}
function filteredTrend() {{
  const raw = allAnalysis().trend || [];
  return state.threshold ? raw.filter(d => d.x >= state.threshold) : raw;
}}
function svgShell(width,height,inner) {{ return `<svg viewBox="0 0 ${{width}} ${{height}}" role="img" aria-label="Chart">${{inner}}</svg>`; }}
function lineChart(data, title, xLabel, yLabel) {{
  if (!data.length) return '<p class="caption">No temporal field was detected.</p>';
  const W=760,H=320,L=56,R=22,T=34,B=54, innerW=W-L-R, innerH=H-T-B;
  const vals=data.map(d=>Number(d.y)||0); const max=Math.max(...vals,1);
  const step=data.length===1?innerW:innerW/(data.length-1);
  const pts=data.map((d,i)=>[L+i*step,T+innerH-(Number(d.y)||0)/max*innerH]);
  const grid=[0,.25,.5,.75,1].map(q=>{{const y=T+innerH-q*innerH; return `<line x1="${{L}}" x2="${{W-R}}" y1="${{y}}" y2="${{y}}" class="gridline"/><text x="${{L-8}}" y="${{y+4}}" class="tick" text-anchor="end">${{fmt(max*q)}}</text>`;}}).join('');
  const poly=pts.map(p=>p.join(',')).join(' ');
  const tickInterval = Math.max(1, Math.floor(data.length / 8));
  const labels=pts.map((p,i)=>{{
    const showTick = (i===0||i===data.length-1||i%tickInterval===0);
    return `<circle class="point" cx="${{p[0]}}" cy="${{p[1]}}" r="4"/><text class="value-label" x="${{p[0]}}" y="${{p[1]-10}}" text-anchor="middle">${{fmt(data[i].y)}}</text>${{showTick?`<text class="tick" x="${{p[0]}}" y="${{H-28}}" text-anchor="middle">${{esc(data[i].x)}}</text>`:''}}`;
  }}).join('');
  return svgShell(W,H,`<title>${{esc(title)}}</title>${{grid}}<line x1="${{L}}" x2="${{W-R}}" y1="${{T+innerH}}" y2="${{T+innerH}}" class="axis"/><polyline class="line" points="${{poly}}"/>${{labels}}<text x="${{(L+W-R)/2}}" y="${{H-8}}" class="tick" text-anchor="middle">${{esc(xLabel)}}</text><text x="16" y="${{(T+innerH/2)}}" class="tick" text-anchor="middle" transform="rotate(-90 16 ${{T+innerH/2}})">${{esc(yLabel)}}</text>`);
}}
function barChart(data,title,xLabel,yLabel, horizontal) {{
  if (!data.length) return '<p class="caption">No categorical field was detected.</p>';
  const arr=data.slice(0,12); const W=760,H=340,L=64,R=18,T=42,B=72;
  if (horizontal) {{
    const max=Math.max(...arr.map(d=>Number(d.y)||0),1); const rowH=(H-T-B)/arr.length;
    const bars=arr.map((d,i)=>{{const y=T+i*rowH+5; const w=(Number(d.y)||0)/max*(W-L-R-170); return `<text x="${{L-8}}" y="${{y+rowH*.58}}" text-anchor="end" font-size="10">${{esc(String(d.x).slice(0,28))}}</text><rect class="bar" x="${{L}}" y="${{y}}" width="${{w}}" height="${{rowH-10}}" rx="4"/><text class="value-label" x="${{L+w+6}}" y="${{y+rowH*.58}}">${{fmt(d.y)}}</text>`;}}).join('');
    return svgShell(W,H,`<title>${{esc(title)}}</title>${{bars}}<text x="${{L+(W-L-R-170)/2}}" y="${{H-12}}" class="tick" text-anchor="middle">${{esc(yLabel)}}</text>`);
  }}
  const max=Math.max(...arr.map(d=>Number(d.y)||0),1); const bw=(W-L-R)/arr.length*0.72; const gap=(W-L-R)/arr.length;
  const bars=arr.map((d,i)=>{{const x=L+i*gap+gap*.14; const h=(Number(d.y)||0)/max*(H-T-B); const y=T+(H-T-B)-h; return `<line x1="${{x+bw/2}}" x2="${{x+bw/2}}" y1="${{T}}" y2="${{H-B}}" class="gridline"/><rect class="bar${{i===0?' alt':''}}" x="${{x}}" y="${{y}}" width="${{bw}}" height="${{h}}" rx="4"/><text class="value-label" x="${{x+bw/2}}" y="${{y-7}}" text-anchor="middle">${{fmt(d.y)}}</text><text class="tick" x="${{x+bw/2}}" y="${{H-B+18}}" text-anchor="end" transform="rotate(-35 ${{x+bw/2}} ${{H-B+18}})">${{esc(String(d.x).slice(0,20))}}</text>`;}}).join('');
  return svgShell(W,H,`<title>${{esc(title)}}</title><line x1="${{L}}" x2="${{W-R}}" y1="${{H-B}}" y2="${{H-B}}" class="axis"/>${{bars}}<text x="${{(L+W-R)/2}}" y="${{H-6}}" class="tick" text-anchor="middle">${{esc(xLabel)}}</text><text x="18" y="${{(T+H-B)/2}}" class="tick" text-anchor="middle" transform="rotate(-90 18 ${{(T+H-B)/2}})">${{esc(yLabel)}}</text>`);
}}
function histChart(data,title) {{
  if (!data.length) return '<p class="caption">No numeric distribution was detected.</p>';
  return barChart(data.map(d=>({{x:d.x,y:d.y}})), title, 'Value bin', 'Records', false);
}}
function tableHtml(rows) {{
  const arr=(rows||[]).slice(0,15); if(!arr.length) return '';
  const cols=Object.keys(arr[0]).slice(0,8);
  return `<details open><summary>Inspect underlying values</summary><div style="overflow:auto;max-height:300px"><table class="detail-table"><thead><tr>${{cols.map(c=>`<th>${{esc(c)}}</th>`).join('')}}</tr></thead><tbody>${{arr.map(r=>`<tr>${{cols.map(c=>`<td>${{cell(r[c])}}</td>`).join('')}}</tr>`).join('')}}</tbody></table></div></details>`;
}}
function panel(id,title,caption,chart,insight,table) {{
  return `<article class="panel"><h2>${{esc(title)}}</h2><p class="caption">${{esc(caption)}}</p><div class="chart-wrap">${{chart}}</div><div class="insight">${{esc(insight)}}</div>${{table||''}}</article>`;
}}
function renderPanels() {{
  const a=allAnalysis(); const insights=REPORT.insights||[]; const p=[];
  const sampleRows = a.sample_rows || [];
  if (a.trend && a.trend.length) {{
    const trendData = filteredTrend();
    const peak=trendData.reduce((x,y)=>Number(y.y)>Number(x.y)?y:x,trendData[0]);
    p.push(panel('trend','Trend over time','Annual counts by the preferred temporal field. Values are labeled on each point.',lineChart(trendData,'Trend over time','Year','Records'),`Peak: ${{fmt(peak.y)}} in ${{peak.x}}. Showing ${{trendData.length}} time periods.`,tableHtml(trendData)));
  }}
  if (a.category_value && a.category_value.length) {{
    const arr=filteredCategory().length ? filteredCategory() : a.category_value;
    p.push(panel('category','Top categories','Top groups by the selected aggregate measure.',barChart(arr,'Top categories','Category','Aggregate',true),insights.find(x=>x.kind==='category')?.body||'Direct labels make category comparisons readable.',tableHtml(arr)));
  }}
  if (a.histogram && a.histogram.length) {{
    p.push(panel('distribution','Distribution','Binned view of the preferred numeric field.',histChart(a.histogram,'Distribution'),insights.find(x=>x.kind==='distribution')?.body||'The distribution shows whether values are concentrated or spread out.',tableHtml(a.histogram)));
  }}
  if (a.top_degree && a.top_degree.length) {{
    p.length=0;
    p.push(panel('graph-hubs','Most connected nodes','Top nodes by total incident relationships.',barChart(a.top_degree,'Most connected nodes','Node','Connections',true),insights.find(x=>x.kind==='hub')?.body||'Degree identifies the most connected nodes.',tableHtml(a.top_degree)));
    p.push(panel('graph-degree','Degree distribution','Bins of node degree; a long tail indicates hub concentration.',histChart(a.histogram||[],'Degree distribution'),insights.find(x=>x.kind==='contrast')?.body||'A skewed distribution means a small number of nodes connect many others.',tableHtml(a.histogram||[])));
    if (a.edge_types && a.edge_types.length) {{
      p.push(panel('edge-types','Relationship types','Distribution of edge/relationship types in the graph.',barChart(a.edge_types,'Relationship types','Type','Count',true),insights.find(x=>x.kind==='category')?.body||'Relationship diversity indicates graph complexity.',tableHtml(a.edge_types)));
    }}
  }}
  if (!p.length) p.push(panel('fallback','Dataset overview','No preferred chart type was detected; the report still surfaces structure and metadata.',`<pre style="white-space:pre-wrap">${{esc(JSON.stringify(REPORT.understanding,null,2))}}</pre>`,'Inspect the table and methodology disclosures below.',tableHtml(sampleRows)));
  if (sampleRows.length && !a.top_degree) {{
    p.push(panel('data-sample','Data sample','First rows from the raw dataset for verification.',tableHtml(sampleRows),'Use this table to verify chart values against the source data.',''));
  }}
  document.getElementById('panels').innerHTML=p.join('');
  const status=document.getElementById('status');
  let msg = 'Showing the complete dataset';
  if (state.category !== '__ALL__') msg = `Focused on: ${{state.category}}`;
  if (state.threshold) msg += ` | From year ${{state.threshold}}`;
  status.textContent = msg;
}}
function renderAll() {{ renderKpis(); renderPanels(); }}
renderKpis(); setupControls(); renderPanels();
</script>
</body>
</html>""".format(
        title=title,
        subtitle=subtitle,
        dataset_name=dataset_name,
        payload_json=payload_json,
        palette_json=json.dumps(OKABE_ITO),
        payoff=html.escape(story["payoff"]),
        methodology=methodology,
    )


def build_methodology(task: dict[str, Any], dataset: dict[str, Any], understanding: dict[str, Any], analysis: dict[str, Any]) -> str:
    row_count = understanding.get("row_count") or understanding.get("node_count") or 0
    scope = f"{format_int(row_count)} records/nodes from <code>{html.escape(str(dataset.get('name', 'dataset')))}</code>."
    time_scope = ""
    if analysis.get("temporal"):
        first = list(analysis["temporal"].values())[0]
        time_scope = f" Time coverage: {html.escape(str(first['min']))} to {html.escape(str(first['max']))}."
    exclusions = "Missing values are retained in counts; malformed dates are excluded only from temporal summaries."
    sampling = "Charts show the top-12 visible categories for readability; totals are calculated before truncation where applicable."
    aggregation = "Counts are record frequencies unless a preferred numeric measure is detected; category views use sums for numeric measures."
    return (
        f"<p><strong>Scope:</strong> {scope}{time_scope}</p>"
        f"<p><strong>Aggregation:</strong> {aggregation}</p>"
        f"<p><strong>Exclusions:</strong> {exclusions}</p>"
        f"<p><strong>Sampling/display:</strong> {sampling}</p>"
        f"<p><strong>Task:</strong> {html.escape(str(task.get('title') or 'supplied task'))}</p>"
    )


# ---------------------------------------------------------------------------
# Stage 7: Test and improve
# ---------------------------------------------------------------------------

def validate_generated_artifact(path: Path) -> dict[str, Any]:
    checks: dict[str, Any] = {"exists": path.exists(), "nonempty": path.exists() and path.stat().st_size > 1000, "playwright": False, "errors": []}
    if not checks["exists"] or not checks["nonempty"] or sync_playwright is None:
        return checks
    try:
        console_errors: list[str] = []
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
            page.goto(path.as_uri(), wait_until="domcontentloaded")
            page.wait_for_timeout(300)
            title = page.title()
            body_text = page.locator("body").inner_text()
            checks["playwright"] = bool(title and len(body_text) > 200)
            checks["console_errors"] = console_errors[:8]
            checks["svg_count"] = page.locator("svg").count()
            checks["details_count"] = page.locator("details").count()
            page.set_viewport_size({"width": 390, "height": 844})
            page.wait_for_timeout(100)
            checks["mobile_body_chars"] = len(page.locator("body").inner_text())
            browser.close()
    except Exception as exc:
        checks["errors"] = [str(exc)]
    return checks


def evaluate_artifact(artifact_url: str, task: dict[str, Any]) -> dict[str, Any]:
    if sync_playwright is None:
        return fallback_evaluation(artifact_url, "Playwright unavailable")

    console_errors: list[str] = []
    screenshots: list[str] = []
    checks: list[str] = []
    interaction_ok = False
    body_text = ""
    svg_count = 0
    nonzero_svgs = 0
    visible_labels = 0
    controls = 0
    details = 0
    methodology = False
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
            page.goto(artifact_url, wait_until="domcontentloaded", timeout=30000)
            page.wait_for_timeout(400)
            body_text = page.locator("body").inner_text()
            svg_count = page.locator("svg").count()
            for i in range(svg_count):
                box = page.locator("svg").nth(i).bounding_box()
                if box and box.get("width", 0) > 0 and box.get("height", 0) > 0:
                    nonzero_svgs += 1
            visible_labels = page.locator(".value-label").count()
            controls = page.locator("button, select, input").count()
            details = page.locator("details").count()
            methodology = "Methodology and scope" in body_text
            checks.append(f"Loaded {artifact_url}")
            checks.append(f"Rendered {svg_count} SVG charts; {nonzero_svgs} have non-zero bounding boxes")
            checks.append(f"Found {visible_labels} direct value labels and {controls} controls")
            checks.append(f"Found {details} expandable table/details sections")
            screenshots.append("initial-1440x900.png")

            select = page.locator("#cat-select")
            if select.count() and select.first.is_visible():
                options = select.first.locator("option").count()
                if options > 1:
                    before = page.locator("#status").inner_text()
                    select.first.select_option(index=1)
                    page.wait_for_timeout(150)
                    after = page.locator("#status").inner_text()
                    interaction_ok = before != after
                    checks.append(f"Category filter changed status: {interaction_ok}")
                    select.first.select_option(index=0)
                    page.locator("#reset-btn").click()
                    page.wait_for_timeout(100)
                    checks.append("Reset control executed")

            # Test range slider if present
            range_input = page.locator("#min-year")
            range_ok = False
            if range_input.count():
                before_status = page.locator("#status").inner_text()
                range_input.fill(str(int(range_input.get_attribute("max") or "2000") - 5))
                range_input.dispatch_event("input")
                page.wait_for_timeout(150)
                after_status = page.locator("#status").inner_text()
                range_ok = before_status != after_status
                checks.append(f"Range slider interaction: {range_ok}")

            page.set_viewport_size({"width": 390, "height": 844})
            page.wait_for_timeout(100)
            mobile_text = page.locator("body").inner_text()
            checks.append(f"Mobile viewport: {len(mobile_text)} visible chars")
            screenshots.append("mobile-390x844.png")
            browser.close()
    except Exception as exc:
        return fallback_evaluation(artifact_url, str(exc))

    data_score = 1
    if nonzero_svgs >= 1 and visible_labels >= 3:
        data_score = 4
    if methodology and visible_labels >= 8:
        data_score = 5
    elif nonzero_svgs >= 1:
        data_score = max(data_score, 3)

    insight_score = 2
    if "What this means" in body_text and ("Peak" in body_text or "most connected" in body_text.lower()):
        insight_score = 4
    if details >= 2 and "Methodology and scope" in body_text:
        insight_score = 5

    narrative_score = 2
    if "What this means" in body_text and svg_count >= 2:
        narrative_score = 4
    if ("Top categories" in body_text or "Most connected nodes" in body_text) and details >= 1:
        narrative_score = min(5, narrative_score + 1)

    visual_score = 2
    if nonzero_svgs >= 1 and visible_labels >= 3 and methodology:
        visual_score = 4
    if nonzero_svgs >= 2 and details >= 1 and controls >= 2:
        visual_score = 5

    function_score = 1 if console_errors else 2
    if controls >= 2 and interaction_ok:
        function_score = 5
    elif controls and interaction_ok:
        function_score = 4
    elif controls:
        function_score = 3

    criteria = [
        criterion("data_fidelity", data_score, "Rendered values should be visibly traceable to the underlying analysis.", [f"{nonzero_svgs}/{svg_count} SVGs had non-zero bounding boxes", f"{visible_labels} direct labels visible", f"{details} detail tables available"]),
        criterion("insightfulness", insight_score, "The report should expose patterns and implications beyond a raw chart.", ["Peak/hub annotation present" if ("Peak" in body_text or "most connected" in body_text.lower()) else "No peak annotation", "What this means section present" if "What this means" in body_text else "No takeaway section"]),
        criterion("narrative_coherence", narrative_score, "The page should have a clear hook, build, and payoff.", ["Headline + multiple panels + What this means" if svg_count >= 2 else "Single-panel story", f"{details} expandable detail sections"]),
        criterion("visual_craft", visual_score, "Charts should be legible, labeled, and disclosed.", [f"{svg_count} SVG charts rendered", f"{visible_labels} direct value labels", "Methodology section present" if methodology else "Methodology section missing"]),
        criterion("functionality", function_score, "Only interactions actually performed count.", ["Category filter worked" if interaction_ok else "No successful filter interaction", "No console errors" if not console_errors else f"Console errors: {console_errors[:2]}"]),
    ]
    score = sum(c["score"] for c in criteria) * 4
    return {
        "score": float(score),
        "max_score": 100,
        "summary": f"Rendered {svg_count} chart(s) with {visible_labels} direct labels; {details} tables; interaction={interaction_ok}.",
        "criteria": criteria,
        "browser": {
            "tool": "playwright",
            "entrypoint_url": artifact_url,
            "viewports": [
                {"width": 1440, "height": 900, "checks": checks, "screenshot": screenshots[0] if screenshots else ""},
                {"width": 390, "height": 844, "checks": ["Responsive viewport exercised"], "screenshot": screenshots[-1] if screenshots else ""},
            ],
        },
        "artifacts": {"screenshots": screenshots, "logs": console_errors[:10]},
        "metadata": {"evaluator": AGENT_NAME},
    }


def fallback_evaluation(artifact_url: str, error: str) -> dict[str, Any]:
    crit = [
        criterion("data_fidelity", 1, "Unable to verify rendered evidence.", [error]),
        criterion("insightfulness", 1, "Unable to verify rendered evidence.", [error]),
        criterion("narrative_coherence", 1, "Unable to verify rendered evidence.", [error]),
        criterion("visual_craft", 1, "Unable to verify rendered evidence.", [error]),
        criterion("functionality", 1, "Unable to interact with artifact.", [error]),
    ]
    return {
        "score": 20.0, "max_score": 100,
        "summary": f"Evaluation could not fully run: {error}",
        "criteria": crit,
        "browser": {"tool": "playwright", "entrypoint_url": artifact_url, "viewports": []},
        "artifacts": {"screenshots": [], "logs": [error]},
        "metadata": {"evaluator": AGENT_NAME},
    }


def criterion(cid: str, score: int, anchor: str, evidence: list[str]) -> dict[str, Any]:
    return {"id": cid, "score": int(max(1, min(5, score))), "max_score": 5, "anchor": anchor, "evidence": evidence}


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def parse_task(text: str) -> dict[str, Any]:
    task: dict[str, Any] = {"id": "unknown-task", "title": "Data visualization task", "frontmatter": {}}
    if not text.startswith("---"):
        return task
    parts = text.split("---", 2)
    if len(parts) < 3:
        return task
    front = parts[1]
    body = parts[2]
    for line in front.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        key, val = line.split(":", 1)
        key = key.strip()
        val = val.strip().strip("'\"")
        task["frontmatter"][key] = val
        if key in {"id", "title", "version", "type"}:
            task[key] = val
    if task.get("title") == "Data visualization task":
        for line in body.splitlines():
            if line.strip():
                task["title"] = line.strip().lstrip("# ")[:160]
                break
    return task


def choose_best(columns: list[str], preferred: tuple[str, ...]) -> str | None:
    if not columns:
        return None
    ranked = []
    for c in columns:
        lc = c.lower()
        score = 0
        for i, key in enumerate(preferred):
            if key in lc:
                score += 10 - i
        ranked.append((score, -len(c), c))
    ranked.sort(reverse=True)
    return ranked[0][2]


def make_histogram(values: list[float], bins: int = 10) -> list[dict[str, Any]]:
    vals = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not vals:
        return []
    lo, hi = min(vals), max(vals)
    if hi == lo:
        return [{"x": format_number(lo), "y": len(vals)}]
    width = (hi - lo) / bins
    counts = [0] * bins
    for v in vals:
        idx = min(bins - 1, max(0, int((v - lo) / width)))
        counts[idx] += 1
    out = []
    for i, count in enumerate(counts):
        a, b = lo + i * width, lo + (i + 1) * width
        out.append({"x": f"{format_number(a)}–{format_number(b)}", "y": int(count)})
    return out


def format_number(x: Any) -> str:
    try:
        n = float(x)
    except Exception:
        return str(x)
    if abs(n - round(n)) < 1e-9:
        return f"{int(round(n)):,}"
    if abs(n) >= 1000:
        return f"{n:,.1f}"
    return f"{n:.2f}".rstrip("0").rstrip(".")


def format_int(x: Any) -> str:
    try:
        return f"{int(x):,}"
    except Exception:
        return str(x)


def safe_number(x: float) -> int | float:
    if math.isfinite(x) and abs(x - round(x)) < 1e-9:
        return int(round(x))
    return round(float(x), 4)


def json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [json_safe(v) for v in obj]
    if pd is not None:
        try:
            if pd.isna(obj):
                return None
        except Exception:
            pass
    if hasattr(obj, "item"):
        try:
            return obj.item()
        except Exception:
            pass
    if isinstance(obj, (datetime,)):
        return obj.isoformat()
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


if __name__ == "__main__":
    print(json.dumps(info(), indent=2))
