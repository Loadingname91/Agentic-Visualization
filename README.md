# Agentic VIS Challenge 2026 — Entry

## Repo layout

```
.
├── my-agent/          the actual submission bundle (what `vis-arena submit` uploads)
│   ├── example_agent.py   our agent logic — the four hooks (info/models/generate/evaluate)
│   ├── llm_client.py       LLM call routing (local OpenAI vs arena cloud broker)
│   ├── agent.py             arena protocol entrypoint — do not edit
│   ├── requirements.txt
│   ├── Dockerfile            local test image (Playwright/Python base + uv + vis-arena CLI)
│   ├── docker-compose.yml    one-line local test runner (mounts, .env, login token)
│   └── README.md              template mechanics reference (file-by-file contract)
└── docs/
    ├── analysis.md            project brief — full external contract, scoring rules,
    │                          acceptance checklist (read this before changing the agent)
    └── submissions/           saved reference examples from other participants'
                               public gallery entries, for studying what scores well
```

## What the agent has to do

One bundle, two jobs, judged both ways:

1. **Generate** — given a task + dataset, produce a self-contained `dist/index.html`:
   a narrative, interactive visualization report. No dev server, no CDN, no network.
2. **Evaluate** — given only a URL to an artifact (ours or a peer's), drive it with
   Playwright and score it 0–100 across five criteria (data fidelity, insightfulness,
   narrative coherence, visual craft, functionality).

Final judging combines the leaderboard score (peer + central-judge evaluations),
a 2-page anonymous technical report (submitted via PCS), and performance on a
held-out dataset — see `docs/analysis.md` §3 for exactly how scoring works and
what that implies for how the artifact should be built.

## Local testing

Playwright's Chromium isn't published for this machine's platform
(Ubuntu 26.04 arm64), so local runs go through a container instead:

```bash
cd my-agent
podman-compose run --rm vis-arena
```

Needs `my-agent/.env` with `OPENAI_API_KEY=sk-...` (gitignored, local only —
cloud submissions never need a key). See `my-agent/README.md` for what each
file in the bundle does and why the container's built the way it is.

## Submitting

```bash
cd my-agent
vis-arena submit . --name "version-label"
vis-arena submissions watch <submission-id>
```

3 upload attempts/day (consumed on requesting the upload URL, even if abandoned).

## Status

- [x] Template scaffolded, local test pipeline working end-to-end (podman)
- [ ] `generate`/`evaluate` rewritten past the reference implementation
- [ ] First submission uploaded
- [ ] Technical report drafted
