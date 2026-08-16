from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass(slots=True)
class TaskSpec:
    id: str
    title: str
    body: str
    frontmatter: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class FileManifestEntry:
    path: str
    media_type: str
    size_bytes: int
    status: str = "loaded"
    notes: list[str] = field(default_factory=list)


@dataclass(slots=True)
class TableAsset:
    name: str
    source_path: str
    source_format: str
    frame: pd.DataFrame
    provenance: dict[str, Any] = field(default_factory=dict)

    @property
    def row_count(self) -> int:
        return int(self.frame.shape[0])

    @property
    def column_count(self) -> int:
        return int(self.frame.shape[1])

    def public_dict(self, *, sample_rows: int = 5) -> dict[str, Any]:
        return {
            "name": self.name,
            "source_path": self.source_path,
            "source_format": self.source_format,
            "row_count": self.row_count,
            "column_count": self.column_count,
            "columns": [str(c) for c in self.frame.columns],
            "sample": self.frame.head(sample_rows).where(pd.notna(self.frame), None).to_dict(orient="records"),
            "provenance": self.provenance,
        }


@dataclass(slots=True)
class GraphAsset:
    name: str
    source_path: str
    nodes: pd.DataFrame
    edges: pd.DataFrame
    provenance: dict[str, Any] = field(default_factory=dict)

    def public_dict(self, *, sample_rows: int = 5) -> dict[str, Any]:
        return {
            "name": self.name,
            "source_path": self.source_path,
            "node_count": int(len(self.nodes)),
            "edge_count": int(len(self.edges)),
            "node_columns": [str(c) for c in self.nodes.columns],
            "edge_columns": [str(c) for c in self.edges.columns],
            "node_sample": self.nodes.head(sample_rows).where(pd.notna(self.nodes), None).to_dict(orient="records"),
            "edge_sample": self.edges.head(sample_rows).where(pd.notna(self.edges), None).to_dict(orient="records"),
            "provenance": self.provenance,
        }


@dataclass(slots=True)
class DatasetBundle:
    data_root: str
    tables: dict[str, TableAsset] = field(default_factory=dict)
    graphs: dict[str, GraphAsset] = field(default_factory=dict)
    manifest: list[FileManifestEntry] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    # Prose shipped alongside the data (data dictionaries, README notes). These
    # are never analysed as tables; they only supply naming and domain context.
    documents: dict[str, str] = field(default_factory=dict)

    def context_text(self, *, limit: int = 6000) -> str:
        return "\n\n".join(f"# {name}\n{text}" for name, text in self.documents.items())[:limit]

    def public_dict(self) -> dict[str, Any]:
        return {
            "data_root": self.data_root,
            "tables": {k: v.public_dict() for k, v in self.tables.items()},
            "graphs": {k: v.public_dict() for k, v in self.graphs.items()},
            "manifest": [asdict(x) for x in self.manifest],
            "warnings": list(self.warnings),
            "documents": {name: text[:1200] for name, text in self.documents.items()},
        }


@dataclass(slots=True)
class FieldProfile:
    name: str
    physical_type: str
    semantic_type: str
    role: str
    unit: str | None
    non_null: int
    cardinality: int
    unique_ratio: float
    missing_rate: float
    numeric_parse_rate: float
    date_parse_rate: float
    confidence: float
    examples: list[Any] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass(slots=True)
class TableProfile:
    name: str
    row_count: int
    column_count: int
    fields: dict[str, FieldProfile]
    candidate_keys: list[str] = field(default_factory=list)
    quality_warnings: list[str] = field(default_factory=list)
    task_relevance_score: float = 0.0


@dataclass(slots=True)
class RelationshipProfile:
    left_table: str
    left_field: str
    right_table: str
    right_field: str
    left_unique: bool
    right_unique: bool
    overlap_count: int
    coverage: float
    confidence: float


@dataclass(slots=True)
class SemanticProfile:
    tables: dict[str, TableProfile]
    relationships: list[RelationshipProfile]
    graphs: list[dict[str, Any]]
    primary_table: str | None
    dataset_kind: str
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tables": {
                table_name: {
                    "name": table.name,
                    "row_count": table.row_count,
                    "column_count": table.column_count,
                    "fields": {name: asdict(field_profile) for name, field_profile in table.fields.items()},
                    "candidate_keys": table.candidate_keys,
                    "quality_warnings": table.quality_warnings,
                    "task_relevance_score": table.task_relevance_score,
                }
                for table_name, table in self.tables.items()
            },
            "relationships": [asdict(x) for x in self.relationships],
            "graphs": self.graphs,
            "primary_table": self.primary_table,
            "dataset_kind": self.dataset_kind,
            "warnings": self.warnings,
        }


@dataclass(slots=True)
class Question:
    id: str
    text: str
    family: str
    priority: str
    required: bool
    table: str | None = None
    fields: list[str] = field(default_factory=list)
    answer_kind: str = "fact"
    source: str = "deterministic"


@dataclass(slots=True)
class KnowledgeRule:
    id: str
    section: str
    text: str
    tags: list[str]
    priority: int = 1


@dataclass(slots=True)
class KnowledgePack:
    tags: list[str]
    rules: list[KnowledgeRule]

    def to_dict(self) -> dict[str, Any]:
        return {"tags": self.tags, "rules": [asdict(x) for x in self.rules]}


@dataclass(slots=True)
class AnalysisOp:
    id: str
    op: str
    table: str | None
    question_ids: list[str]
    params: dict[str, Any]
    source: str = "deterministic"


@dataclass(slots=True)
class AnalysisResult:
    id: str
    op_id: str
    op: str
    table: str | None
    question_ids: list[str]
    status: str
    rows: list[dict[str, Any]] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)
    verification: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


@dataclass(slots=True)
class Fact:
    id: str
    analysis_id: str
    question_ids: list[str]
    kind: str
    title: str
    statement: str
    value: Any
    unit: str | None
    subject: str | None
    scope: str | None
    fields: list[str]
    score: float
    confidence: float
    supporting_rows: list[dict[str, Any]] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)


@dataclass(slots=True)
class CoverageEntry:
    question_id: str
    answered: bool
    fact_ids: list[str]
    visible: bool = False
    note: str = ""


@dataclass(slots=True)
class StorySection:
    id: str
    title: str
    fact_ids: list[str]
    chart_intent: str
    transition: str = ""


@dataclass(slots=True)
class StoryPlan:
    id: str
    headline_fact_id: str | None
    subtitle_fact_ids: list[str]
    sections: list[StorySection]
    payoff_fact_ids: list[str]
    score: float = 0.0
    source: str = "deterministic"


@dataclass(slots=True)
class ChartSpec:
    id: str
    title: str
    subtitle: str
    chart_type: str
    analysis_id: str
    fact_ids: list[str]
    question_ids: list[str]
    rows: list[dict[str, Any]]
    x: str | None = None
    y: str | None = None
    color: str | None = None
    orientation: str = "vertical"
    show_values: bool = True
    top_k: int | None = None
    disclosure: str = ""
    figure: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class AuditIssue:
    code: str
    severity: str
    target: str
    message: str
    allowed_patch: str | None = None
    evidence: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class AuditReport:
    passed: bool
    iteration: int
    issues: list[AuditIssue]
    browser: dict[str, Any]
    checks: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "iteration": self.iteration,
            "issues": [asdict(x) for x in self.issues],
            "browser": self.browser,
            "checks": self.checks,
        }


def relative_path(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except Exception:
        return str(path)
