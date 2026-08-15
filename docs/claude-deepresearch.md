```table-of-contents
```
The below document summarizes the deep research conducted on claude based on the task of vis generation , treat recommendation and other aspects of the report as advisory not as a guideline the project has undertaken


**Date:** 2026-08-14
**Tags:** #vis #datachallenge 

---
# Multi-Agent LLM Architectures for Automated Data Visualization & Storytelling: A Design Review for the Agentic VIS Challenge 2026

## TL;DR
- The dominant, best-performing pattern in 2024–2026 is exactly what you've converged on: <mark style="background: #5CB86BA6;">a **sequential hybrid pipeline** that externalizes statistical "truth" and chart-design logic to deterministic modules and confines the LLM to planning + narration — this is literally the architecture that **won the 2025 Agentic VIS Challenge** (Gyarmati et al., "A Composable Agentic System for Automated Visual Data Reporting," 1st place).</mark>
- Across the literature the single most consistently validated add-on is a **feedback/critic loop** — but the versions that<mark style="background: #5CB86BA6;"> reliably help are **grounded critics** (execution results, numeric checkers, vision-model visual feedback, rule-based design solvers)</mark>, not free-floating "LLM debate." Pure LLM self-critique without external grounding often fails to improve or degrades output.
- **Recommendation:** Add ONE narrowly-scoped critic role — a **rubric-and-QA-anticipating "report auditor"** that runs after narration and checks (1) every narrative claim against the executor's computed values, (2) chart-encoding sanity against a Draco-style rubric, and (3) whether the report actually answers the guiding questions. Skip multi-agent debate, blackboard, and heavy ReAct loops; they add cost and nondeterminism without matching your challenge constraints.

## Key Findings

**1. Your instincts match the winning design.** The 2025 challenge winner deliberately rejected the monolithic LLM chart-designer, externalized statistics to a deterministic "Dataset Profiler," and used<mark style="background: #5CB86BA6;"> the rule-based **Draco** solver for chart design</mark> — reserving the LLM for<mark style="background: #5CB86BA6;"> insight planning (in a ReAct loop) and narration</mark>. This is the strongest single existence-proof that a deterministic-pipeline philosophy wins this specific competition.

**2. Role decomposition has converged on ~4 canonical roles:** (a) profiler/understanding, (b) planner, (c) coder/executor, (d) narrator — with an optional (e) critic/verifier. Nearly every 2024–2026 system (LIDA, nvAgent, CoDA, PlotGen, DataNarrative, Data-to-Dashboard) is some permutation of these.

**3. The critic role, when grounded, is well-supported empirically.** MatPlotAgent, PlotGen, nvAgent, CoDA, and DataNarrative all report gains from adding a verification/feedback stage. But the effective ones are grounded in something external (code execution, rendered image, numeric recomputation, rubric constraints), consistent with the broader "generator–verifier" literature. <mark style="background: #5CB86BA6;">PlotGen's ablation is the sharpest evidence: removing its Visual Feedback agent caused "a severe performance drop (10–15%) across all code LLMs."</mark>

**4. Pure self-refinement is a documented trap.** Self-Refine (Madaan et al., NeurIPS 2023) reports "improving by ~20% absolute on average in task performance" across 7 tasks — but its gains are concentrated in subjective/stylistic tasks (e.g., Sentiment Reversal rose 3.8→36.2 for GPT-4) and are far more modest on reasoning (~5% even with an external correctness signal). Follow-up work (SELF-[IN]CORRECT, arXiv:2404.04298) found "models prefer self-refined generations only around 54% of the time," and LLM-as-judge is biased and inconsistent — directly relevant because the challenge is scored partly by peer LLM judges.

## Details

### A. Academic papers & systems for LLM/agentic visualization generation

**LIDA (Microsoft, ACL 2023).** Grammar-agnostic viz+infographic generation posed as a multi-stage LLM pipeline: **Summarizer → Goal Explorer → VisGenerator → (self-evaluate/repair)**. Introduced the visualization error rate (VER, <3.5%) and self-evaluated visualization quality (SEVQ) metrics. *Relevance:* its summarizer-grounded-by-ground-truth-data idea is exactly your profiler; its optional self-repair is a lightweight critic. Not multi-agent in the cooperative sense — it's a staged single pipeline.

**Chat2VIS (IEEE Access 2023).** Prompt-engineering approach: free-form NL → code → chart via a single LLM call. *Relevance:* baseline for "monolithic" generation; demonstrates prompt engineering alone is brittle on underspecified queries — motivates your typed-spec planner.

**Data Formulator / Data Formulator 2 (Microsoft, CHI 2025).** Concept-driven UI+NL tool that separates **data transformation** (delegated to LLM code-gen) from **chart specification** (Vega-Lite). Notably, the newer 0.7-alpha release consolidated four specialized agents into a **unified DataAgent** plus recommendation/insight agents — a real-world signal that role-splitting has diminishing returns past a point. *Relevance:* validates your profiler→executor separation; the consolidation trend supports keeping your agent count low.

**NL4DV / DracoGPT / VisEval (evaluation & knowledge).** **DracoGPT** (Wang, Gordon, Battle & Heer, IEEE VIS/TVCG 2024, arXiv:2408.06845) extracts LLM viz-design preferences into Draco constraints and finds that "DracoGPT-Rank and DracoGPT-Recommend moderately agree with each other, but both substantially diverge from guidelines drawn from human subjects experiments" — the core empirical argument for NOT letting an LLM freehand chart design, and for using a rule-based (Draco) or server-rendered approach like yours. **VisEval** (Microsoft, IEEE VIS 2024) is a 2,524-query NL2VIS benchmark scoring **validity, legality, and readability** via heterogeneous automated checkers — a template for how you might build your own internal QA checks.

**MatPlotAgent (ACL Findings 2024).** Three modules: **query understanding → code generation w/ iterative debugging → visual feedback agent** (a multimodal LLM "looks" at the rendered chart and suggests fixes). *Relevance:* the visual-feedback agent is the canonical grounded critic. But it requires rendering + a vision model each iteration — feasible for you via Playwright screenshots, but adds latency/nondeterminism.

**PlotGen (WWW 2025 Companion, arXiv:2502.00988).** Extends MatPlotAgent to **five agents**: Query Planning, Code Generation, and three feedback agents — **Numeric, Lexical, and Visual** — each doing multimodal self-reflection. Reports "a 4–6 percent improvement on the MatPlotBench dataset," with 40.5% of outputs rated "Completely Accurate"; its ablation shows removing the Visual Feedback agent causes "a severe performance drop (10–15%) across all code LLMs." *Relevance:* the **Numeric Feedback Agent** is almost exactly your proposed narrator-vs-executed-results validator; PlotGen shows splitting feedback by concern (numbers/text/visuals) helps, and that the grounded visual check is the highest-value critic.

**nvAgent (ACL 2025).** Three-agent "divide-and-conquer" for NL2VIS: **processor** (schema/context filtering) → **composer** (plan) → **validator** (code translation + output verification). +7.88% single-table / +9.23% multi-table over SOTA on VisEval. *Relevance:* directly supports a dedicated validator role; important because it handles multi-table reasoning — relevant if the challenge's knowledge-graph JSON input requires cross-entity joins.

**CoDA (Google Research, ICLR 2026, arXiv:2510.03194).** Eight specialized agents in four phases — **Understanding → Planning → Generation → Self-Reflection** — with a **metadata-centric** design (never ingests raw data tables, dodging context limits) and **quality-driven iterative refinement until explicit thresholds are met**. On MatplotBench, CoDA scores 79.5% Overall vs. MatPlotAgent's 55.0% (+24.5 points absolute), 89.0% on Qwen Code Interpreter, 39.0% on DA-Code (~2× prior SOTA), and reached Elo 1701 in human expert evaluation. *Relevance:* the metadata-only approach mirrors your "narrator only sees aggregated results"; validates the explicit quality-threshold loop.

**DataNarrative (EMNLP 2024).** Two-agent data storytelling: a **generator** (reflection → outline → narration) and a **critic/verifier** that checks each intermediate step; generator revises on feedback. Agentic version beats non-agentic on coherence + factual consistency. *Relevance:* the most direct academic precedent for adding a critic to a *narrative* pipeline like yours — and the closest analog to the report you must produce.

**Data-to-Dashboard (KDD/SIGKDD 2025).** Modular LLM agents for **domain detection → concept extraction → multi-perspective analysis → iterative self-reflection**; shows domain-knowledge grounding reduces hallucination and improves insightfulness vs. a single-prompt GPT-4o baseline. *Relevance:* the "domain identification grounds insights and fends off hallucination" finding is worth borrowing as a cheap early-pipeline step.

**InsightPilot (Microsoft, EMNLP 2023).** LLM iteratively issues typed "IQueries" (understand/summarize/explain) to a deterministic insight engine (QuickInsight), then generates a report. *Relevance:* a very close philosophical match to your "LLM planner emits typed analysis specs → deterministic executor" — strong prior art that typed-action interfaces between an LLM and a deterministic engine work well.

**Multi-Agent Data Visualization and Narrative Generation (Wolter et al., arXiv Sep 2025).** A **lightweight hybrid multi-agent** system, data-exploration → visual-narrative, explicitly "externalizing critical logic from LLMs to improve transparency and reliability," with "granular, modular outputs that enable surgical modifications without full regeneration." Evaluated on 4 datasets. *Relevance:* essentially an independent reinvention of your exact philosophy; confirms the design generalizes.

**Challenge-specific prior work.** The **2025 mini-challenge** produced at least two published technical reports:
- **(i) Gyarmati et al., "A Composable Agentic System for Automated Visual Data Reporting"** (1st place; arXiv:2509.05721). Eleven specialized agents orchestrated via **DSPy**, coordinated by an Orchestrator that logs traces to Langfuse. Pipeline: Data Understanding (Field Refiner → Dataset Describer → Field Expander [web-search augmented] → deterministic **Dataset Profiler**) → Analysis (Insight Planner in a **ReAct loop** grounded by a profile-query tool → Dataset Deriver drafts/repairs DuckDB SQL → programmatic Dataset Publisher) → **Visualization via the rule-based Draco solver** (LLM supplies only semantic roles + task; Draco decides encodings) → Reporting (a vision-language Report Narrator writes per-chart descriptions; Dataset Reporter assembles a **dual output**: interactive Observable/Mosaic report + executable Marimo notebooks). It uses a "right-size model" strategy — Gemini 2.5 Flash for most tasks, 2.5 Pro reserved for complex SQL and narrative authoring — and explicitly argues against "monolithic LLM-based chart design… whose recommendations only moderately align with human preferences," citing DracoGPT.
- **(ii) Meng, Guo, Xie & Xu, "What Happened to Automated Visualization? An Agentic Analysis" / "AgenticInsight."** An agentic workflow adapting the visual-analytics process model: planning → data transformation → visualization generation → analysis code generation → knowledge extraction.

The 2025 challenge **template itself** (Vis4Sense/agentic-vis-2025) ships a **LangGraph / LangGraph Studio** ReAct-style single-agent baseline producing an HTML/PDF report — i.e., the "template" you're being asked to beat is a single-agent loop. It ran on an evaluation server with organizer-injected **Azure OpenAI (gpt-4o)** credentials.

### B. Multi-agent architectures for analysis, critique & self-refinement (broader)

- **Self-Refine (Madaan et al., NeurIPS 2023, arXiv:2303.17651):** single LLM as generator+critic+refiner, ~20% absolute average improvement across 7 tasks, no training. Foundational but *intrinsic* — and its gains are skewed to stylistic tasks, not reasoning/factuality.
- **Reflexion, CRITIC, RCI, N-Critics:** variants adding memory, external tools, or ensembles of critics.
- **The grounding caveat (critical for you):** multiple 2024–2026 studies find intrinsic self-correction without external signals often *degrades* performance and that reliable self-correction rarely holds under fair evaluation — motivating **verifier-guided** approaches that separate generation from evaluation and ground the verifier in tools/execution (execution-feedback self-debugging, generator-verifier for reasoning). SELF-[IN]CORRECT found models prefer their own self-refined outputs only ~54% of the time.
- **Multi-agent debate (Du et al. 2023; ChatEval, ICLR 2024, arXiv:2308.07201):** multiple agents critique each other to improve factuality; "the multi-agent-based method improves the accuracy by 6.2% for ChatGPT and 2.5% for GPT-4." Note ChatEval also found "utilizing the same role description in the prompts can lead to a degradation" — diverse personas are required, adding design burden. Real gains on reasoning/eval — but expensive (N× calls, multiple rounds) and nondeterministic.
- **LLM-as-judge reliability:** surveys document position bias, verbosity bias, self-enhancement bias (evaluators favor their own generations), and poor test–retest reliability. This matters twice for you: the challenge uses **peer LLM judges**, and you might be tempted to use an LLM critic internally.

### C. Open-source GitHub projects with explicit role decompositions
- **microsoft/lida** — summarizer/goal/visgen/eval-repair pipeline.
- **thunlp/MatPlotAgent** — query/code/visual-feedback agents.
- **geliang0114/nvAgent** — processor/composer/validator.
- **google-research/agentic-visualization (CoDA)** — 8 agents, 4 phases, quality-threshold reflection loop.
- **microsoft/data-formulator** — concept-driven transform/spec separation.
- **microsoft/VisEval** — automated validity/legality/readability checkers you can repurpose as an internal critic.
- **madaan/self-refine** — reference self-critique loop.
- **peter-gy/VISxGenAI-2025** — the winning 11-agent hybrid system (Draco/Mosaic/Marimo), the single most directly transferable codebase for this challenge.

### D. Architectural pattern comparison for THIS challenge

| Pattern                                  | Example systems                                | Pros for challenge                                                                                             | Cons for challenge                                                                  |
| ---------------------------------------- | ---------------------------------------------- | -------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------- |
| **Sequential hybrid pipeline (yours)**   | 2025 winner, CoDA, Wolter et al., InsightPilot | Deterministic, auditable, cheap, robust to repeated sandbox eval, generalizes to held-out data                 | No global backtracking; a bad early plan propagates                                 |
| **Generator + grounded critic loop**     | MatPlotAgent, PlotGen, DataNarrative, nvAgent  | Empirically improves fidelity + narrative coherence (PlotGen: −10–15% without it); catches hallucinated claims | Adds latency/cost; must cap iterations for determinism                              |
| **Multi-agent debate**                   | Du et al., ChatEval                            | Can improve factuality on hard reasoning (+2–6%)                                                               | N× cost, nondeterministic, weak fit for artifact generation, needs diverse personas |
| **Blackboard / shared-state**            | classic MAS                                    | Flexible collaboration                                                                                         | Overkill; hard to make reproducible                                                 |
| **Hierarchical planner-executor-critic** | AutoGen-style                                  | Handles complex tasks                                                                                          | Framework overhead you've correctly rejected                                        |
| **ReAct single-agent w/ tools**          | Challenge template                             | Simple, flexible                                                                                               | Brittle, nondeterministic — the baseline you must beat                              |

### E. On anticipating rubric + grounded-QA scoring
The challenge judges on **two automated axes**: an LLM/peer rubric AND a private grounded-question test on a held-out dataset (guiding questions "adapted from past VAST Challenges"), plus human review of the 2-page technical report. Two design implications: (1) because grounded-QA rewards *factual answerability*, your report should explicitly surface the computed values that answer likely questions (tables/annotations/hidden data blocks the grounded-QA grader can read); and (2) because LLM-judge rubrics reward coherence/craft and are bias-prone (position, verbosity, self-preference), a critic that enforces a clean narrative structure and design conventions can lift rubric scores. *Note:* the exact named criteria of the rubric could **not** be verified — the visagent.org guides/archive pages are JavaScript-rendered and not fetchable — so the "data fidelity / insightfulness / narrative coherence / visual craft / functionality" breakdown should be treated as your working assumption, not confirmed fact. Confirmed official statements: judging uses "automated feedback, including benchmark metrics and agent-based peer evaluation," plus "performance on a held-out dataset and test questions."

## Recommendations

**Stage 1 — Add one grounded critic, not a debate.** Insert a single **"Report Auditor" agent** that runs once after narration, before the Playwright self-check. Give it three grounded checks: (a) **numeric claim verification** — every quantitative statement in the narrative must match a value in the executor's aggregated results (you already have the structured results; this is deterministic number/string matching, using an LLM only to *locate* claims, not to *judge* truth); (b) **design-rubric check** — validate each chart's encoding against a small Draco-style ruleset (the 2025 winner and DracoGPT both argue this beats LLM freehand design); (c) **task-coverage check** — confirm the report answers each guiding question, emitting a fix-list. This mirrors PlotGen's numeric/lexical split and DataNarrative's generator-critic loop while staying deterministic where it matters. Given PlotGen's −10–15% drop when its grounded visual critic is removed, this is the highest-expected-value single addition.

**Stage 2 — Cap and ground the loop.** Allow at most 1–2 repair iterations, driven only by the auditor's concrete fix-list, to preserve determinism for repeated sandboxed evaluation. Never let an ungrounded LLM critique rewrite numbers (per Self-Refine's failure modes and the ~54% self-preference finding).

**Stage 3 — Instrument for the grounded-QA test.** Emit a machine-readable "facts" block (or a hidden/linked data table, à la the Mosaic-linked tables in the winning entry) so the private grounded-QA grader can extract answers directly from the artifact; this targets the second scoring axis rather than leaving answers implicit in prose.

**What NOT to add:** multi-agent debate, blackboard architectures, a persona-swapped "committee," or an internal LLM-as-judge that assigns numeric scores (bias/inconsistency make it unreliable and nondeterministic). Keep your no-d3, no-heavy-framework decisions — both are corroborated by the winning entry (deterministic Draco design; DSPy over LangGraph for orchestration) and the DracoGPT finding.

**Benchmarks / thresholds that would change this advice:**
- If ablations show your existing numeric validator already catches >90% of hallucinated claims, the separate auditor adds little — fold check (a) into the narrator's post-step and keep only (b) and (c).
- If the held-out set includes multi-table/knowledge-graph joins, prioritize an **nvAgent-style validator that verifies join/aggregation correctness** over narrative critique (nvAgent's biggest gains, +9.23%, were multi-table).
- If per-run latency/cost budgets on the arena are tight, drop any vision-model visual-feedback step first — it's the most expensive and least deterministic critic; keep the cheap deterministic numeric + rubric checks.

## Caveats
- **Rubric unverified:** The exact 5-criterion rubric and the precise grounded-QA generation/scoring mechanism could not be confirmed from official sources (visagent.org guides/archive pages are JS-rendered and unfetchable). Treat the five named criteria as your assumption. The knowledge-graph JSON input format and the "self-contained HTML / no external CDN" constraint likewise could not be confirmed on official 2026 pages — the 2025 template used CSV input and HTML/PDF output. Confirm via the challenge Discord or organizers before locking your design to these assumptions.
- **Date conflict:** The VISxGenAI workshop page lists an Aug 15, 2026 submission deadline while the challenge homepage says the two deliverables are due Aug 31 — verify before relying on either.
- **Reported gains are benchmark-specific:** CoDA's +24.5-point MatplotBench jump, nvAgent's +7–9%, PlotGen's +4–6%, and ChatEval's +2–6% are on MatPlotBench/VisEval/eval benchmarks, NOT on this challenge's rubric+QA scoring — treat as directional, not predictive of your leaderboard delta.
- **Some cited works are very recent** (2025–2026 arXiv preprints, e.g., CoDA, Wolter et al., the 2025 winner's report) and may not be fully peer-reviewed in final form.
- **Self-correction literature is contested:** the balance of evidence favors grounded verifiers over intrinsic self-critique, but individual results vary by task and model; your own held-out ablation should be the tiebreaker.# Multi-Agent LLM Architectures for Automated Data Visualization & Storytelling: A Design Review for the Agentic VIS Challenge 2026
