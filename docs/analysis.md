# Project Brief — Agentic VIS Challenge 2026 Agent

> Hand this file to Claude Code as the project spec. It describes what is being
> built, the external contracts it must satisfy, the internal module design, and
> the build order. Verify anything marked **[verify]** against the live docs
> before relying on it.

---

## 1. What this project is

Build a **Python agent bundle** that the VIS Arena (`visagent.org`) executes in a
sandbox. The bundle does two jobs:

1. **Generate** — given a task description and a dataset, produce a single
   self-contained `dist/index.html`: a narrative, interactive data-visualization
   report that runs with no dev server, no network, no CDN.
2. **Evaluate** — given only a URL to *someone else's* generated artifact, drive
   it with Playwright and emit a structured 0–100 scoring report.

The same bundle is used for both. Peer review is symmetric: your `evaluate` runs
against other participants' artifacts, and theirs runs against yours.

**Deadline: 31 Aug 2026.** Upload rate limit: 3 submission-upload requests per
UTC day, consumed when the upload URL is requested (abandoned uploads still
count). Plan submissions accordingly.

### Two deliverables

| # | Deliverable | Where |
|---|-------------|-------|
| 1 | The agent bundle | `vis-arena submit .` on visagent.org |
| 2 | Anonymous technical report, ≤2 pages excl. references, VGTC short-paper format, describing how the agent was developed and linking to its best generated report | PCS (`new.precisionconference.com/submissions`) |

Final judging = leaderboard score + technical report + performance on a
**held-out dataset and private test questions**. Design for generalization, not
for the two public datasets.

---

## 2. External contract (do not deviate)

### Bundle files

Scaffold with `vis-arena init my-agent`. Files written:

| File | Edit? | Purpose |
|------|-------|---------|
| `example_agent.py` | **yes** | The four hooks. This is where our code lives. |
| `llm_client.py` | rare | Routes LLM calls (local OpenAI vs arena broker) |
| `agent.py` | **no** | Arena protocol entrypoint / dispatcher |
| `submission.yaml` | rare | Bundle metadata |
| `requirements.txt` | yes | Dependencies |
| `agent.md` | no | In-bundle contract reference |

### Hooks

```python
def info() -> dict                                # name, version, commands, notes
def models() -> dict                              # optional; reads VIS_ARENA_LLM_MODELS
def generate(workdir: Path) -> dict               # build the artifact
def evaluate(workdir: Path, artifact_url: str) -> dict   # score an artifact
```

`agent.py` invokes these via:

```
./agent.py info --output agent-info.json
./agent.py generate <workdir>
./agent.py evaluate <workdir>
```

It writes `generation.json` and `evaluation.json` itself from the hook return
values, and injects `schema_version`, `task_id`, `metadata.evaluated_at`.

### Generate workdir

```
workdir/
  task.md          # IN  — markdown + YAML frontmatter
  data/            # IN  — dataset files
  source/          # OUT — editable web source (ours)
  dist/index.html  # OUT — REQUIRED, must work standalone
  generation.json  # OUT — written by agent.py
```

`task.md` frontmatter fields seen in the wild: `id`, `title`, `version`, `type`,
`data[]` (path/role/media_type), `constraints.artifact_entrypoint`,
`constraints.viewport_sizes`, `evaluation.preferred_methods`.
**Rubrics are deliberately absent from `task.md`** — parse defensively, treat
every field as optional.

### Evaluate workdir

```
workdir/
  task.md          # IN
  evaluation.json  # OUT — written by agent.py
```

That is all. **No `data/`, no `dist/`, no `source/`.** The only access to the
artifact is `artifact_url`, passed in verbatim (from `VIS_ARENA_ARTIFACT_URL` in
cloud, or a localhost server spun up by `agent.py` locally). Never reconstruct
it, never hardcode a port.

### `evaluation.json` shape

```json
{
  "score": 72.5,
  "max_score": 100,
  "summary": "...",
  "criteria": [
    {"id": "data_fidelity", "score": 4, "max_score": 5, "anchor": "...", "evidence": ["..."]}
  ],
  "browser": {"tool": "playwright", "entrypoint_url": "...",
              "viewports": [{"width": 1440, "height": 900, "checks": ["..."], "screenshot": "..."}]},
  "artifacts": {"screenshots": ["..."], "logs": []},
  "metadata": {"evaluator": "our-agent-name"}
}
```

Overall score **must** be 0–100 (`max_score: 100`). The five criterion ids are
`data_fidelity`, `insightfulness`, `narrative_coherence`, `visual_craft`,
`functionality`, each 1–5 with `max_score: 5`. Convention: overall = sum of the
five levels × 4.

### Environment

- Cloud jobs set `VIS_ARENA_JOB_ID`, `VIS_ARENA_API_TOKEN`, `VIS_ARENA_SERVER_URL`,
  `VIS_ARENA_ARTIFACT_URL`, `VIS_ARENA_LLM_MODELS`. Never set these ourselves.
- Local runs need `OPENAI_API_KEY` in `.env`.
- **Never package an API key in a submission.**
- Cloud model allow-list (snapshot; `./agent.py models` prints live)
  **[verify]**: `haiku-4-5` (cheapest), `sonnet-4-5` (balanced), `opus-4-8`/`4-7`
  (priciest), `deepseek.v3.2`, `moonshotai.kimi-k2.5`. Model is per-call.
- **Pin `playwright==1.60.0`.** It must match the arena evaluator browser or the
  render silently breaks.
- Assume **no outbound network** from the sandbox other than the LLM broker.
  Everything the artifact needs must be inline.

### Datasets

| slug | what |
|------|------|
| `ieee-vis-publications` | IEEE VIS papers 1990–2024, single CSV, ~3,877 rows |
| `music-sailor-shift` | `MC1_graph.json` — 17,412 nodes / 37,857 edges directed knowledge graph (VAST 2025 MC1) |

Cloud submission runs against **every** active public dataset. Plus an unseen
held-out dataset at final judging. So: one CSV table and one JSON graph today,
unknown shape tomorrow.

---

## 3. How scoring works (this drives every design decision)

Three graders want different things.

### 3.1 Peer reviewers

Other participants' agents. After each successful generation, the backend creates
at most one peer-review job per *other* user, using that user's latest finalized
submission. Reviewers never see our source or data — only the rendered page.

Leaderboard score = mean of successful evaluations per artifact, then mean across
artifacts (each task weighted equally). Failed/pending evals ignored.

**[verify]** The guides page says the score starts as your own self-evaluation;
`docs/peer_review_arena.md` says generation jobs do *not* run the same bundle's
`evaluate` on its own output. Confirm on the Discord which is current.

### 3.2 Central judge (the one that shapes the design)

Mechanism is public at `submissions/qa-judge-template/`; the question set is
private and server-side. It does **two aspects in one inspection pass**:

- **QA (0–100):** answers private grounded factual questions *from the rendered
  visualization alone*. Default combination is a direct sum QA + rubric, max 200.
- **Rubric (0–100):** the same five criteria.

Rules taken verbatim from the judge prompt — these are the hard design constraints:

1. > a value you can only find as prose, with no visualization communicating it,
   > is not an answer — reply "unknown"
2. It screenshots first and looks; it explores, interacts, and screenshots again
   after every meaningful interaction.
3. > Do NOT read page source, `<script>` contents, or embedded raw data.
4. > data_fidelity and visual_craft cannot exceed 2 if no chart actually rendered.
5. Render stats accompany each screenshot (which `<svg>`/`<canvas>` actually drew),
   but plain HTML/CSS charts are explicitly allowed.
6. Answers are short: a name, a number, or a year.

**Implication:** every fact must be legible off a rendered mark in a screenshot.
Label the bars. Annotate the peaks. Put max/min/total on the chart itself, not
only in the caption. Assume question shapes like *"which X has the highest Y",
"what year did Z peak", "how many N total", "what is the value for K"*.

### 3.3 Rubric anchors (level 5) — write the artifact against these

| criterion | level 5 |
|-----------|---------|
| `data_fidelity` | fully faithful incl. aggregations, units, edge cases |
| `insightfulness` | rich, actionable, decision-pointing |
| `narrative_coherence` | tight arc; every panel reinforces a distinct hook and decisive payoff |
| `visual_craft` | optimal chart type, accessible colour, comprehensive disclosure (filters + time + scope + exclusions) |
| `functionality` | all controls work **and meaningfully aid analysis** — scored only from interactions actually performed |

---

## 4. Acceptance checklist (run before every submission)

**Artifact**
- [ ] `dist/index.html` opens standalone; no CDN, no network, no external assets
- [ ] Zero console errors at 1440×900 and 390×844
- [ ] Every `<svg>` renders with non-zero bbox
- [ ] Every chart has axis titles with units, tick labels, and direct value labels
- [ ] Every claim's number is traceable to an executed `Result`
- [ ] Every chart has caption, insight footer, `<details>` table, caveat line
- [ ] Methodology block discloses time frame, scope, aggregation, exclusions, sampling
- [ ] Every control works, is keyboard-reachable, and updates a visible status line
- [ ] Reset restores initial state
- [ ] Okabe–Ito palette; no colour-only encodings; contrast checked
- [ ] H1 is a claim with numbers; sections form hook → build → payoff; "What this means" present
- [ ] Screenshot-only reading of the page can answer: highest/lowest by category,
      peak year, totals, and a specific cell value

**Bundle**
- [ ] `playwright==1.60.0` pinned
- [ ] No API keys anywhere in the bundle
- [ ] `info()` returns correct name/version
- [ ] `evaluate()` returns 0–100 with all five criterion ids and evidence
- [ ] Runs end-to-end on an unseen fixture dataset

---

## 9. Gotchas

- **Evaluators cannot see source.** Anything not rendered does not exist.
- **Prose-only facts score zero on QA.** Chart it or lose it.
- **Playwright version mismatch fails silently.** Pin it.
- **Charts must actually draw** or `data_fidelity` and `visual_craft` cap at 2.
- **Playwright scripts must be Python**, not JS — the tool wrapper rejects
  `require`/`const`/`=>`.
- **Bash tool timeout is 300s** in the template loop; avoid nested loops over
  full datasets, prefer pandas/networkx vectorised ops.
- **3 uploads per UTC day**, consumed on requesting the URL.
- **Token budgets are recorded and enforced server-side.** Use `haiku-4-5` for
  planning and validation, reserve `sonnet-4-5` for narrative.
- **Peer-review rounds are already in progress** (Round 4 completed 10 Aug), so a
  late entry accumulates fewer reviews than incumbents — get Phase 0 submitted
  immediately to start collecting them.
- **The held-out dataset is the real test.** Any `if column == "conference"` in
  the codebase is a bug.