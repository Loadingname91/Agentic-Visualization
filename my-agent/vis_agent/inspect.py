from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from .models import DatasetBundle, FileManifestEntry, GraphAsset, TableAsset
from .utils import normalize_scalar, slugify, unique_name


SUPPORTED_EXTENSIONS = {".csv", ".tsv", ".json", ".jsonl", ".ndjson"}
# Prose files describe fields and domain meaning. They are read as context only.
DOCUMENT_EXTENSIONS = {".md", ".markdown", ".txt", ".rst"}


def inspect_dataset(data_dir: Path) -> DatasetBundle:
    """Load every supported input into a canonical DatasetBundle.

    The rest of the pipeline only sees tables, graphs, provenance, and a file
    manifest. It does not need to know whether an input started as CSV, JSON,
    JSONL, or a graph-shaped JSON document.
    """
    data_dir = Path(data_dir)
    files = sorted(path for path in data_dir.rglob("*") if path.is_file())
    if not files:
        raise RuntimeError(f"No dataset files found under {data_dir}")

    bundle = DatasetBundle(data_root=str(data_dir.resolve()))
    for path in files:
        suffix = path.suffix.lower()
        entry = FileManifestEntry(
            path=str(path.relative_to(data_dir)),
            media_type=_media_type(suffix),
            size_bytes=int(path.stat().st_size),
        )
        bundle.manifest.append(entry)
        if suffix in DOCUMENT_EXTENSIONS:
            try:
                text = path.read_text(encoding="utf-8", errors="replace").strip()
            except Exception as exc:
                entry.status = "error"
                entry.notes.append(str(exc))
                continue
            if text:
                bundle.documents[str(path.relative_to(data_dir))] = text
                entry.status = "context"
                entry.notes.append("Read as domain context; not analysed as a table.")
            else:
                entry.status = "ignored"
                entry.notes.append("Empty document.")
            continue
        if suffix not in SUPPORTED_EXTENSIONS:
            entry.status = "ignored"
            entry.notes.append(f"Unsupported extension: {suffix or '(none)'}")
            continue
        try:
            if suffix in {".csv", ".tsv"}:
                _load_delimited(path, bundle, delimiter="\t" if suffix == ".tsv" else ",")
            elif suffix in {".jsonl", ".ndjson"}:
                _load_jsonl(path, bundle)
            elif suffix == ".json":
                _load_json(path, bundle)
        except Exception as exc:
            entry.status = "error"
            entry.notes.append(str(exc))
            bundle.warnings.append(f"Could not load {path.name}: {exc}")

    if not bundle.tables and not bundle.graphs:
        problems = "; ".join(bundle.warnings) or "no supported records were found"
        raise RuntimeError(f"No usable dataset could be created: {problems}")
    return bundle


def _media_type(suffix: str) -> str:
    return {
        ".csv": "text/csv",
        ".tsv": "text/tab-separated-values",
        ".json": "application/json",
        ".jsonl": "application/x-ndjson",
        ".ndjson": "application/x-ndjson",
        ".md": "text/markdown",
        ".markdown": "text/markdown",
        ".txt": "text/plain",
        ".rst": "text/x-rst",
    }.get(suffix, "application/octet-stream")


def _load_delimited(path: Path, bundle: DatasetBundle, *, delimiter: str) -> None:
    frame = pd.read_csv(path, sep=delimiter, low_memory=False)
    frame, column_map = _normalize_frame(frame)
    name = unique_name(slugify(path.stem, fallback="table"), bundle.tables)
    bundle.tables[name] = TableAsset(
        name=name,
        source_path=str(path),
        source_format="tsv" if delimiter == "\t" else "csv",
        frame=frame,
        provenance={"original_columns": column_map, "json_path": None},
    )


def _load_jsonl(path: Path, bundle: DatasetBundle) -> None:
    records: list[Any] = []
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                bundle.warnings.append(f"{path.name}:{line_number}: invalid JSON line ({exc})")
    if records and all(isinstance(item, dict) for item in records):
        frame = pd.json_normalize(records, sep=".")
        frame, column_map = _normalize_frame(frame)
        name = unique_name(slugify(path.stem, fallback="records"), bundle.tables)
        bundle.tables[name] = TableAsset(
            name=name,
            source_path=str(path),
            source_format="jsonl",
            frame=frame,
            provenance={"original_columns": column_map, "json_path": "$"},
        )
    else:
        name = unique_name(slugify(path.stem, fallback="values"), bundle.tables)
        frame, column_map = _normalize_frame(pd.DataFrame({"value": records}))
        bundle.tables[name] = TableAsset(
            name=name,
            source_path=str(path),
            source_format="jsonl",
            frame=frame,
            provenance={"original_columns": column_map, "json_path": "$"},
        )


def _load_json(path: Path, bundle: DatasetBundle) -> None:
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        obj = json.load(handle)

    graph = _find_graph(obj)
    consumed_paths: set[str] = set()
    if graph is not None:
        graph_path, nodes, edges = graph
        graph_name = unique_name(slugify(path.stem, fallback="graph"), bundle.graphs)
        nodes_frame, node_map = _normalize_frame(pd.json_normalize(nodes, sep="."))
        edges_frame, edge_map = _normalize_frame(pd.json_normalize(edges, sep="."))
        bundle.graphs[graph_name] = GraphAsset(
            name=graph_name,
            source_path=str(path),
            nodes=nodes_frame,
            edges=edges_frame,
            provenance={
                "json_path": graph_path,
                "node_columns": node_map,
                "edge_columns": edge_map,
            },
        )
        consumed_paths.update({f"{graph_path}.nodes", f"{graph_path}.vertices", f"{graph_path}.edges", f"{graph_path}.links", f"{graph_path}.relationships"})

        # Publish graph components as canonical tables too. This lets the typed
        # executor answer tabular questions about node and edge attributes.
        node_table_name = unique_name(f"{graph_name}-nodes", bundle.tables)
        edge_table_name = unique_name(f"{graph_name}-edges", bundle.tables)
        bundle.tables[node_table_name] = TableAsset(
            name=node_table_name,
            source_path=str(path),
            source_format="json-graph-nodes",
            frame=nodes_frame.copy(),
            provenance={"original_columns": node_map, "json_path": f"{graph_path}.nodes"},
        )
        bundle.tables[edge_table_name] = TableAsset(
            name=edge_table_name,
            source_path=str(path),
            source_format="json-graph-edges",
            frame=edges_frame.copy(),
            provenance={"original_columns": edge_map, "json_path": f"{graph_path}.edges"},
        )

    record_lists = list(_walk_record_lists(obj))
    if isinstance(obj, list) and (not obj or all(isinstance(x, dict) for x in obj)):
        record_lists.insert(0, ("$", obj))

    seen_fingerprints: set[tuple[str, int, tuple[str, ...]]] = set()
    for json_path, records in record_lists:
        if not records:
            continue
        if any(json_path.startswith(path_prefix) for path_prefix in consumed_paths):
            continue
        first_keys = tuple(sorted(str(k) for k in records[0].keys())) if isinstance(records[0], dict) else ()
        fingerprint = (json_path, len(records), first_keys)
        if fingerprint in seen_fingerprints:
            continue
        seen_fingerprints.add(fingerprint)
        frame = pd.json_normalize(records, sep=".")
        frame, column_map = _normalize_frame(frame)
        suffix = slugify(json_path.replace("$", "root"), fallback="records")
        base = slugify(f"{path.stem}-{suffix}", fallback="records")
        name = unique_name(base, bundle.tables)
        bundle.tables[name] = TableAsset(
            name=name,
            source_path=str(path),
            source_format="json-records",
            frame=frame,
            provenance={"original_columns": column_map, "json_path": json_path},
        )

    if not record_lists and graph is None:
        if isinstance(obj, dict):
            frame, column_map = _normalize_frame(pd.json_normalize([obj], sep="."))
        elif isinstance(obj, list):
            frame, column_map = _normalize_frame(pd.DataFrame({"value": obj}))
        else:
            frame, column_map = _normalize_frame(pd.DataFrame({"value": [obj]}))
        name = unique_name(slugify(path.stem, fallback="json"), bundle.tables)
        bundle.tables[name] = TableAsset(
            name=name,
            source_path=str(path),
            source_format="json-object",
            frame=frame,
            provenance={"original_columns": column_map, "json_path": "$"},
        )


def _walk_record_lists(value: Any, path: str = "$") -> Iterable[tuple[str, list[dict[str, Any]]]]:
    if isinstance(value, dict):
        for key, child in value.items():
            child_path = f"{path}.{key}"
            if isinstance(child, list) and child and all(isinstance(item, dict) for item in child):
                yield child_path, child
            if isinstance(child, (dict, list)):
                yield from _walk_record_lists(child, child_path)
    elif isinstance(value, list):
        for index, child in enumerate(value[:100]):
            if isinstance(child, (dict, list)):
                yield from _walk_record_lists(child, f"{path}[{index}]")


def _find_graph(obj: Any, path: str = "$") -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]] | None:
    if isinstance(obj, dict):
        node_key = next((key for key in ("nodes", "vertices") if isinstance(obj.get(key), list)), None)
        edge_key = next((key for key in ("edges", "links", "relationships") if isinstance(obj.get(key), list)), None)
        if node_key and edge_key:
            nodes = [item for item in obj[node_key] if isinstance(item, dict)]
            edges = [item for item in obj[edge_key] if isinstance(item, dict)]
            if nodes or edges:
                return path, nodes, edges
        for key, child in obj.items():
            if isinstance(child, (dict, list)):
                found = _find_graph(child, f"{path}.{key}")
                if found:
                    return found
    elif isinstance(obj, list):
        for index, child in enumerate(obj[:100]):
            if isinstance(child, (dict, list)):
                found = _find_graph(child, f"{path}[{index}]")
                if found:
                    return found
    return None


def _normalize_frame(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    frame = frame.copy()
    original = [str(column) for column in frame.columns]
    normalized: list[str] = []
    seen: set[str] = set()
    for column in original:
        base = column.strip() or "unnamed"
        candidate = base
        index = 2
        while candidate in seen:
            candidate = f"{base}_{index}"
            index += 1
        normalized.append(candidate)
        seen.add(candidate)
    frame.columns = normalized
    for column in frame.columns:
        if pd.api.types.is_object_dtype(frame[column]) or pd.api.types.is_string_dtype(frame[column]):
            frame[column] = frame[column].map(normalize_scalar)
    return frame, dict(zip(normalized, original))
