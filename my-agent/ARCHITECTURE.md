# Architecture-to-Code Map

## 1. Inspect dataset

**Files:** `vis_agent/inspect.py`, `vis_agent/models.py`

- Loads every supported CSV, TSV, JSON, JSONL, and NDJSON file.
- Preserves separate tables instead of flattening unrelated entities.
- Normalizes graph JSON into node/edge tables plus a graph asset.
- Produces `DatasetBundle`, manifest, provenance, and warnings.

## 2. Understand data

**Files:** `vis_agent/understand.py`, `vis_agent/questions.py`, `vis_agent/kb.py`, `kb/*.json`

- Separates physical dtype from semantic type and analytical role.
- Keeps year integers as years.
- Detects identifiers, measures, dimensions, units, keys, relationships, and graph endpoints.
- Generates required, coverage, discovery, and quality questions.
- Retrieves only the relevant KB rules for the current task and schema.

## 3. Analyze data

**Files:** `vis_agent/planner.py`, `vis_agent/executor.py`, `vis_agent/llm.py`

- The optional LLM emits typed operations, never Python/SQL or values.
- A deterministic safety plan is always present.
- Pandas/NetworkX execute allowed operations.
- The executor validates fields, join grain, aggregations, denominators, non-empty results, and graph invariants.
- One bounded supplemental pass can cover a required unanswered question.

## 4. Find insights

**File:** `vis_agent/insights.py`

- Specialist handlers cover scale, quality, ranking, concentration, time, change, distributions, correlations, and graphs.
- Every finding receives a Fact ID and analysis provenance.
- Required questions get first claim on evidence.
- A diversity-aware selector avoids filling the story with repeated facts.

## 5. Plan story

**File:** `vis_agent/story.py`

- Builds question-first and finding-first candidates.
- Optional LLM plans may only reference supplied Fact IDs.
- Deterministic scoring considers required-question coverage, fact strength, diversity, and section fit.
- Narrative numbers are inserted from facts, not invented in prose.

## 6. Build visuals

**Files:** `vis_agent/charts.py`, `vis_agent/render.py`

- Compiles verified results into typed `ChartSpec` objects.
- Uses Plotly for standard statistical graphics.
- Inlines Plotly JavaScript into the final HTML; no CDN or runtime fetch.
- Adds direct labels, hover values, chart reset/top-k controls, question cards, evidence tables, methodology, and JSON fact/question blocks.

## 7. Test and improve

**File:** `vis_agent/audit.py`

- Verifies question visibility and fact links.
- Cross-checks plotted values against verified chart rows.
- Runs exact HTML in Playwright at desktop and mobile widths.
- Detects console errors, remote requests, missing charts, overflow, zero-sized charts, likely overlaps, and broken interactions.
- Applies at most two presentation-only repairs; facts and calculations are immutable.

## Artifact-agnostic judge

**File:** `vis_agent/evaluator.py`

- Receives only `artifact_url` and the task.
- Discovers generic charts/tables/controls rather than requiring this generator's CSS classes.
- Exercises controls and scores data fidelity, insightfulness, narrative coherence, visual craft, and functionality on the rendered artifact.
