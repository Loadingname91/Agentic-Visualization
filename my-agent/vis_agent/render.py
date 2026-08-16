from __future__ import annotations

import html
import json
from dataclasses import asdict
from typing import Any

from plotly.offline import get_plotlyjs

from .models import (
    AnalysisResult,
    ChartSpec,
    CoverageEntry,
    DatasetBundle,
    Fact,
    Question,
    SemanticProfile,
    StoryPlan,
    TaskSpec,
)
from .utils import compact_text, format_number, json_safe, script_json


def render_report(
    *,
    task: TaskSpec,
    bundle: DatasetBundle,
    profile: SemanticProfile,
    questions: list[Question],
    results: list[AnalysisResult],
    facts: list[Fact],
    selected_fact_ids: list[str],
    coverage: list[CoverageEntry],
    story: StoryPlan,
    charts: list[ChartSpec],
    generation_meta: dict[str, Any],
) -> str:
    fact_map = {fact.id: fact for fact in facts}
    headline_fact = fact_map.get(story.headline_fact_id or "")
    headline = headline_fact.title if headline_fact else task.title
    subtitle_facts = [fact_map[fact_id] for fact_id in story.subtitle_fact_ids if fact_id in fact_map]
    subtitle = " ".join(fact.statement for fact in subtitle_facts) or (
        headline_fact.statement if headline_fact else "A deterministic, evidence-first report generated from the supplied data."
    )

    report_payload = {
        "task": task.to_dict(),
        "questions": [asdict(question) for question in questions],
        "coverage": [asdict(item) for item in coverage],
        "facts": [asdict(fact) for fact in facts],
        "selected_fact_ids": selected_fact_ids,
        "story": asdict(story),
        "charts": [asdict(chart) for chart in charts],
        "generation": generation_meta,
    }

    replacements = {
        "%%PAGE_TITLE%%": html.escape(compact_text(headline, 120)),
        "%%HEADLINE%%": html.escape(headline),
        "%%SUBTITLE%%": html.escape(subtitle),
        "%%BADGES%%": _badges(bundle, profile),
        "%%KPI_CARDS%%": _kpi_cards(facts, selected_fact_ids, story),
        "%%QUESTION_OPTIONS%%": _question_options(questions, coverage),
        "%%QUESTION_CARDS%%": _question_cards(questions, coverage, fact_map, charts),
        "%%CHART_PANELS%%": _chart_panels(charts, fact_map),
        "%%PAYOFF%%": _payoff(story, fact_map),
        "%%METHODOLOGY%%": _methodology(bundle, profile, results, generation_meta),
        "%%FACT_TABLE%%": _fact_table(facts),
        "%%PLOTLY_JS%%": get_plotlyjs(),
        "%%REPORT_JSON%%": script_json(report_payload),
        "%%CHARTS_JSON%%": script_json([asdict(chart) for chart in charts]),
        "%%FACT_LEDGER_JSON%%": script_json({"facts": [asdict(fact) for fact in facts]}),
        "%%QUESTION_BANK_JSON%%": script_json({"questions": [asdict(question) for question in questions], "coverage": [asdict(item) for item in coverage]}),
    }
    output = HTML_TEMPLATE
    for key, value in replacements.items():
        output = output.replace(key, value)
    return output


def _badges(bundle: DatasetBundle, profile: SemanticProfile) -> str:
    items = [
        f"{len(bundle.tables)} table{'s' if len(bundle.tables) != 1 else ''}",
        f"{len(bundle.graphs)} graph{'s' if len(bundle.graphs) != 1 else ''}",
        profile.dataset_kind.replace("_", " "),
        "offline and self-contained",
        "verified facts",
    ]
    return "".join(f'<span class="badge">{html.escape(item)}</span>' for item in items)


def _kpi_cards(facts: list[Fact], selected_ids: list[str], story: StoryPlan) -> str:
    preferred_ids = []
    if story.headline_fact_id:
        preferred_ids.append(story.headline_fact_id)
    preferred_ids.extend(selected_ids)
    ordered = [fact for fact_id in dict.fromkeys(preferred_ids) for fact in facts if fact.id == fact_id]
    cards = []
    for fact in ordered:
        if fact.kind not in {"scale", "ranking", "temporal_peak", "graph_hub", "quality", "correlation"}:
            continue
        cards.append(
            f'<article class="kpi" data-fact-id="{html.escape(fact.id)}">'
            f'<div class="kpi-value">{html.escape(_fact_value(fact))}</div>'
            f'<div class="kpi-label">{html.escape(fact.title)}</div>'
            f'<div class="kpi-source">Fact {html.escape(fact.id)}</div>'
            "</article>"
        )
        if len(cards) >= 4:
            break
    if not cards:
        cards.append('<article class="kpi"><div class="kpi-value">Verified</div><div class="kpi-label">Evidence-first analysis</div></article>')
    return "".join(cards)


def _fact_value(fact: Fact) -> str:
    value = fact.value
    if isinstance(value, dict):
        for key in ("records", "absolute_change", "median", "components", "duplicate_rows"):
            if key in value:
                return format_number(value[key])
        return str(next(iter(value.values()), "Verified"))
    if isinstance(value, (int, float)):
        if fact.unit == "share":
            return format_number(value, percent=True)
        return format_number(value)
    return compact_text(str(value), 24)


def _question_options(questions: list[Question], coverage: list[CoverageEntry]) -> str:
    coverage_map = {item.question_id: item for item in coverage}
    options = ['<option value="">Jump to a question…</option>']
    for question in questions:
        status = "✓" if coverage_map.get(question.id) and coverage_map[question.id].answered else "—"
        options.append(
            f'<option value="question-{html.escape(question.id)}">{status} {html.escape(compact_text(question.text, 100))}</option>'
        )
    return "".join(options)


def _question_cards(
    questions: list[Question],
    coverage: list[CoverageEntry],
    fact_map: dict[str, Fact],
    charts: list[ChartSpec],
) -> str:
    coverage_map = {item.question_id: item for item in coverage}
    chart_for_question: dict[str, str] = {}
    for chart in charts:
        for question_id in chart.question_ids:
            chart_for_question.setdefault(question_id, chart.id)

    cards = []
    ordered = sorted(questions, key=lambda question: (question.required, question.priority == "high"), reverse=True)
    for question in ordered:
        item = coverage_map.get(question.id)
        answer_facts = [fact_map[fact_id] for fact_id in (item.fact_ids if item else []) if fact_id in fact_map]
        if answer_facts:
            answer = answer_facts[0].statement
            status = "Answered with verified evidence"
            fact_links = " ".join(f'<span class="fact-chip">{html.escape(fact.id)}</span>' for fact in answer_facts[:3])
        else:
            answer = "The supplied data and verified analysis did not produce a defensible answer to this question."
            status = "Not answerable from verified results"
            fact_links = ""
        target = chart_for_question.get(question.id)
        chart_link = f'<a class="small-link" href="#panel-{html.escape(target)}">Open supporting chart</a>' if target else ""
        cards.append(
            f'<article class="question-card {"answered" if answer_facts else "unanswered"}" id="question-{html.escape(question.id)}">'
            f'<div class="question-meta"><span>{html.escape(question.id)}</span><span>{html.escape(status)}</span></div>'
            f'<h3>{html.escape(question.text)}</h3>'
            f'<p>{html.escape(answer)}</p>'
            f'<div class="question-links">{fact_links}{chart_link}</div>'
            "</article>"
        )
    return "".join(cards)


def _chart_panels(charts: list[ChartSpec], fact_map: dict[str, Fact]) -> str:
    panels = []
    for chart in charts:
        facts = [fact_map[fact_id] for fact_id in chart.fact_ids if fact_id in fact_map]
        callouts = "".join(
            f'<li><span class="fact-chip">{html.escape(fact.id)}</span>{html.escape(fact.statement)}</li>'
            for fact in facts
        )
        if not callouts:
            callouts = '<li>Values are derived from the verified analysis result linked to this panel.</li>'
        limit_control = ""
        if chart.chart_type in {"bar", "change_bar"} and len(chart.rows) > 5:
            initial = min(chart.top_k or 15, len(chart.rows))
            options = []
            for value in (5, 10, 15, len(chart.rows)):
                if value > len(chart.rows) or value in [int(option.split('"')[1]) for option in options if 'value="' in option]:
                    continue
                label = "All" if value == len(chart.rows) else f"Top {value}"
                selected = " selected" if value == initial else ""
                options.append(f'<option value="{value}"{selected}>{label}</option>')
            limit_control = (
                f'<label class="mini-control">Visible items '
                f'<select class="chart-limit" data-chart="{html.escape(chart.id)}">{"".join(options)}</select></label>'
            )
        disclosure = f'<p class="disclosure">{html.escape(chart.disclosure)}</p>' if chart.disclosure else ""
        panels.append(
            f'<article class="panel" id="panel-{html.escape(chart.id)}" data-chart-panel="{html.escape(chart.id)}">'
            f'<div class="panel-heading"><div><div class="eyebrow">Evidence panel · {html.escape(chart.id)}</div>'
            f'<h2>{html.escape(chart.title)}</h2><p class="caption">{html.escape(chart.subtitle)}</p></div>'
            f'<div class="panel-controls">{limit_control}<button type="button" class="reset-chart" data-chart="{html.escape(chart.id)}">Reset chart</button></div></div>'
            f'<div class="chart" id="chart-{html.escape(chart.id)}" role="img" aria-label="{html.escape(chart.title)}"></div>'
            f'{disclosure}'
            f'<div class="insight"><strong>Verified findings</strong><ul>{callouts}</ul></div>'
            f'<details><summary>Inspect values and provenance</summary>{_rows_table(chart.rows)}'
            f'<p class="provenance">Analysis {html.escape(chart.analysis_id)} · Facts {html.escape(", ".join(chart.fact_ids) or "none")}</p></details>'
            "</article>"
        )
    if not panels:
        return '<article class="panel"><h2>Dataset overview</h2><p>No chart specification passed validation. Verified facts remain available below.</p></article>'
    return "".join(panels)


def _rows_table(rows: list[dict[str, Any]], limit: int = 25) -> str:
    shown = rows[:limit]
    if not shown:
        return "<p>No rows available.</p>"
    columns = list(shown[0].keys())[:8]
    head = "".join(f"<th>{html.escape(str(column))}</th>" for column in columns)
    body = []
    for row in shown:
        cells = []
        for column in columns:
            value = row.get(column)
            if isinstance(value, float) and 0 <= value <= 1 and ("rate" in column or "share" in column or "pct" in column):
                text = format_number(value, percent=True)
            else:
                text = format_number(value) if isinstance(value, (int, float)) else str(value if value is not None else "")
            cells.append(f"<td>{html.escape(text)}</td>")
        body.append(f"<tr>{''.join(cells)}</tr>")
    note = f'<p class="table-note">Showing {len(shown)} of {len(rows)} rows.</p>' if len(rows) > len(shown) else ""
    return f'<div class="table-wrap"><table class="detail-table"><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>{note}'


def _payoff(story: StoryPlan, fact_map: dict[str, Fact]) -> str:
    facts = [fact_map[fact_id] for fact_id in story.payoff_fact_ids if fact_id in fact_map]
    if not facts and story.headline_fact_id in fact_map:
        facts = [fact_map[story.headline_fact_id]]
    return "".join(f'<p><span class="fact-chip">{html.escape(fact.id)}</span>{html.escape(fact.statement)}</p>' for fact in facts)


def _methodology(
    bundle: DatasetBundle,
    profile: SemanticProfile,
    results: list[AnalysisResult],
    generation_meta: dict[str, Any],
) -> str:
    files = [entry for entry in bundle.manifest if entry.status == "loaded"]
    verified = sum(result.status in {"ok", "warning"} and result.verification.get("verified") for result in results)
    failed = sum(result.status == "error" for result in results)
    relations = len(profile.relationships)
    warnings = [*bundle.warnings, *profile.warnings]
    warning_html = "".join(f"<li>{html.escape(warning)}</li>" for warning in warnings[:8]) or "<li>No bundle-level warnings.</li>"
    file_rows = [
        {
            "file": entry.path,
            "media_type": entry.media_type,
            "size_bytes": entry.size_bytes,
            "status": entry.status,
        }
        for entry in bundle.manifest
    ]
    return (
        f'<div class="method-grid">'
        f'<div><h3>Scope</h3><p>{len(files)} supported file(s) were normalized into {len(bundle.tables)} table(s) and {len(bundle.graphs)} graph(s). '
        f'The primary table is <code>{html.escape(profile.primary_table or "none")}</code>; {relations} high-confidence cross-table relationship(s) were inferred.'
        f'{_context_note(bundle)}</p></div>'
        f'<div><h3>Execution</h3><p>{verified} typed analyses passed deterministic verification and {failed} failed safely. '
        f'The LLM, when available, selected operations and story order but did not calculate chart values.</p></div>'
        f'<div><h3>Display</h3><p>Charts are rendered with a locally inlined Plotly runtime. Category views may use top-k for readability; disclosures state when data are truncated. Hover, zoom, range selection, reset controls, and evidence tables remain available offline.</p></div>'
        f'<div><h3>Warnings</h3><ul>{warning_html}</ul></div>'
        f'</div><details><summary>Input file manifest</summary>{_rows_table(file_rows, limit=50)}</details>'
    )


def _context_note(bundle: DatasetBundle) -> str:
    if not bundle.documents:
        return ""
    names = ", ".join(html.escape(name) for name in sorted(bundle.documents)[:4])
    return f' Field meanings were read from {names}, which informed naming and analysis choices but supplied no computed values.'


def _fact_table(facts: list[Fact]) -> str:
    rows = [
        {
            "fact_id": fact.id,
            "kind": fact.kind,
            "statement": fact.statement,
            "analysis_id": fact.analysis_id,
            "questions": ", ".join(fact.question_ids),
            "confidence": fact.confidence,
        }
        for fact in facts
    ]
    return _rows_table(rows, limit=100)


HTML_TEMPLATE = r'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light">
<title>%%PAGE_TITLE%%</title>
<style>
:root{--ink:#1f2530;--muted:#5f6673;--line:#dfe3ea;--paper:#f5f6f8;--panel:#fff;--accent:#0072b2;--accent2:#e69f00;--good:#087f5b;--warn:#9a6700;--bad:#b42318;--shadow:0 14px 35px rgba(35,42,55,.08)}
*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:var(--paper);color:var(--ink);font-family:Inter,ui-sans-serif,system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;line-height:1.5}main{max-width:1240px;margin:0 auto;padding:34px 24px 64px}header{background:linear-gradient(135deg,#fff 0%,#eef5fb 100%);border:1px solid var(--line);border-radius:24px;padding:34px;box-shadow:var(--shadow)}h1{font-size:clamp(2rem,4.6vw,4.6rem);line-height:1.02;letter-spacing:-.045em;margin:8px 0 16px;max-width:1000px}h2{letter-spacing:-.02em}.lede{font-size:clamp(1rem,1.6vw,1.25rem);color:var(--muted);max-width:920px;margin:0}.eyebrow{color:var(--accent);font-size:.75rem;font-weight:800;letter-spacing:.12em;text-transform:uppercase}.badges{display:flex;gap:8px;flex-wrap:wrap;margin-top:20px}.badge,.fact-chip{display:inline-flex;align-items:center;border:1px solid #bfd4e4;background:#f7fbfe;border-radius:999px;padding:4px 9px;font-size:.72rem;font-weight:750;color:#24506b}.fact-chip{margin-right:7px;padding:2px 7px}.toolbar{position:sticky;top:0;z-index:20;display:flex;align-items:center;gap:10px;flex-wrap:wrap;background:rgba(245,246,248,.94);backdrop-filter:blur(10px);border-bottom:1px solid var(--line);padding:12px 0;margin:18px 0}.toolbar label{font-size:.78rem;font-weight:750;color:var(--muted)}select,button{font:inherit}select{border:1px solid #b8c0cc;border-radius:9px;padding:8px 10px;background:#fff;color:var(--ink);max-width:min(520px,85vw)}button{border:1px solid #aeb8c6;background:#fff;border-radius:9px;padding:8px 12px;font-weight:750;cursor:pointer}button:hover{background:#edf4f8}.kpis{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:14px;margin:18px 0}.kpi{background:#fff;border:1px solid var(--line);border-radius:16px;padding:18px;min-width:0}.kpi-value{font-size:clamp(1.35rem,2.8vw,2.3rem);font-weight:850;letter-spacing:-.035em}.kpi-label{font-size:.83rem;color:var(--muted);font-weight:700;margin-top:4px}.kpi-source{font-size:.68rem;color:#7a8290;margin-top:8px}h1,h2,h3,p,li,.kpi-value,.kpi-label,.kpi-source,.badge,.caption,.disclosure,.provenance,.table-note,.insight,summary{overflow-wrap:anywhere}.section-heading{display:flex;justify-content:space-between;align-items:end;gap:20px;margin:34px 0 12px}.section-heading h2{font-size:1.55rem;margin:0}.section-heading p{margin:0;color:var(--muted);max-width:680px}.question-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}.question-card{background:#fff;border:1px solid var(--line);border-left:5px solid var(--good);border-radius:14px;padding:16px;scroll-margin-top:78px}.question-card.unanswered{border-left-color:var(--warn)}.question-card h3{font-size:1rem;margin:8px 0}.question-card p{font-size:.9rem;color:#3e4652;margin:0}.question-meta{display:flex;justify-content:space-between;gap:12px;color:var(--muted);font-size:.7rem;font-weight:750;text-transform:uppercase;letter-spacing:.05em}.question-links{display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-top:12px}.small-link{font-size:.75rem;font-weight:750;color:var(--accent)}.panels{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}.panel{background:var(--panel);border:1px solid var(--line);border-radius:18px;padding:20px;min-width:0;box-shadow:0 8px 24px rgba(35,42,55,.045);scroll-margin-top:78px}.panel:nth-child(3n+1){grid-column:1/-1}.panel-heading{display:flex;justify-content:space-between;align-items:start;gap:16px}.panel h2{font-size:1.35rem;margin:3px 0 4px}.caption{color:var(--muted);font-size:.86rem;margin:0;max-width:780px}.panel-controls{display:flex;align-items:end;gap:8px;flex-wrap:wrap;justify-content:flex-end}.mini-control{display:flex;flex-direction:column;font-size:.68rem;font-weight:750;color:var(--muted)}.mini-control select{padding:5px 7px;min-width:90px}.reset-chart{font-size:.75rem;padding:6px 9px}.chart{width:100%;min-height:330px;margin-top:10px}.disclosure,.provenance,.table-note{font-size:.74rem;color:var(--muted)}.insight{border-left:4px solid var(--accent);background:#f3f8fb;padding:12px 14px;margin-top:9px;border-radius:0 10px 10px 0;font-size:.86rem}.insight ul{margin:7px 0 0;padding-left:18px}.insight li+li{margin-top:6px}details{margin-top:12px;border-top:1px solid var(--line);padding-top:10px}summary{cursor:pointer;font-weight:750;color:#3a4655}.table-wrap{width:100%;overflow:auto;margin-top:10px}.detail-table{border-collapse:collapse;width:100%;min-width:680px;font-size:.76rem}.detail-table th,.detail-table td{border-bottom:1px solid #e7e9ee;padding:8px;text-align:left;vertical-align:top}.detail-table th{font-size:.67rem;text-transform:uppercase;letter-spacing:.04em;color:var(--muted);position:sticky;top:0;background:#fff}.method,.payoff,.evidence{background:#fff;border:1px solid var(--line);border-radius:18px;padding:22px;margin-top:18px}.method-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}.method-grid>div{background:#f8f9fb;border-radius:12px;padding:14px}.method-grid h3{margin:0 0 6px;font-size:.95rem}.method-grid p,.method-grid li{font-size:.83rem;color:#4d5664}.payoff{border-top:6px solid var(--accent2)}.payoff h2,.method h2,.evidence h2{margin-top:0}.footer{margin-top:24px;color:var(--muted);font-size:.75rem;text-align:center}.js-error{display:none;background:#fff1f0;color:var(--bad);border:1px solid #ffc9c5;border-radius:12px;padding:12px;margin:12px 0}
@media(max-width:900px){main{padding:22px 16px 48px}header{padding:25px}.kpis{grid-template-columns:repeat(2,minmax(0,1fr))}.panels,.question-grid,.method-grid{grid-template-columns:1fr}.panel:nth-child(3n+1){grid-column:auto}.panel-heading{display:block}.panel-controls{justify-content:flex-start;margin-top:10px}.chart{min-height:300px}}
@media(max-width:520px){main{padding:14px 10px 36px}header{padding:20px;border-radius:18px}.kpis{gap:8px}.kpi{padding:12px}.toolbar{padding-inline:4px}.panel,.method,.payoff,.evidence{padding:14px;border-radius:14px}.chart{min-height:270px}.question-meta{display:block}}
</style>
</head>
<body>
<main>
<header>
<div class="eyebrow">Question-grounded · evidence-first visualization report</div>
<h1>%%HEADLINE%%</h1>
<p class="lede">%%SUBTITLE%%</p>
<div class="badges">%%BADGES%%</div>
</header>
<div class="toolbar" aria-label="Report navigation and reset controls">
<label for="question-jump">Questions</label><select id="question-jump">%%QUESTION_OPTIONS%%</select>
<button type="button" id="reset-all">Reset all charts</button>
<span id="report-status" aria-live="polite">All evidence panels are ready.</span>
</div>
<div id="js-error" class="js-error"></div>
<section class="kpis" aria-label="Key metrics">%%KPI_CARDS%%</section>
<section aria-labelledby="questions-heading">
<div class="section-heading"><div><div class="eyebrow">Question coverage</div><h2 id="questions-heading">Answers the report makes directly available</h2></div><p>Each answer points to a verified fact and, where possible, a supporting chart or evidence table.</p></div>
<div class="question-grid">%%QUESTION_CARDS%%</div>
</section>
<section aria-labelledby="evidence-heading">
<div class="section-heading"><div><div class="eyebrow">Visual evidence</div><h2 id="evidence-heading">Charts selected from typed analysis results</h2></div><p>Hover for exact values, use the range and top-k controls, and inspect the underlying rows below each panel.</p></div>
<div class="panels">%%CHART_PANELS%%</div>
</section>
<section class="payoff"><div class="eyebrow">What this means</div><h2>Evidence-backed takeaway</h2>%%PAYOFF%%</section>
<section class="method"><div class="eyebrow">Methodology</div><h2>How the report was produced</h2>%%METHODOLOGY%%</section>
<section class="evidence"><div class="eyebrow">Fact ledger</div><h2>Verified claims and their provenance</h2><p class="caption">Every quantitative narrative claim in this artifact is linked to an analysis result below.</p>%%FACT_TABLE%%</section>
<div class="footer">Generated from the supplied task and dataset. No CDN, remote font, runtime fetch, or external asset is required.</div>
</main>
<script>%%PLOTLY_JS%%</script>
<script type="application/json" id="fact-ledger">%%FACT_LEDGER_JSON%%</script>
<script type="application/json" id="question-bank">%%QUESTION_BANK_JSON%%</script>
<script type="application/json" id="report-data">%%REPORT_JSON%%</script>
<script>
const CHARTS = %%CHARTS_JSON%%;
const CHART_MAP = Object.fromEntries(CHARTS.map(chart => [chart.id, chart]));
const PLOT_CONFIG = {responsive:true,displaylogo:false,scrollZoom:false,modeBarButtonsToRemove:['lasso2d','select2d']};
function fmt(value, field=''){
  const n=Number(value); if(!Number.isFinite(n)) return String(value ?? '');
  if((field.includes('share')||field.includes('rate')||field.includes('pct'))&&n>=0&&n<=1) return new Intl.NumberFormat(undefined,{style:'percent',maximumFractionDigits:1}).format(n);
  return new Intl.NumberFormat(undefined,{maximumFractionDigits:3}).format(n);
}
function limitedRows(chart, limit){
  const rows=[...(chart.rows||[])];
  if(chart.chart_type==='change_bar') return rows.sort((a,b)=>Math.abs(Number(b.change||0))-Math.abs(Number(a.change||0))).slice(0,limit).reverse();
  return rows.slice(0,limit).reverse();
}
function figureForLimit(chart, limit){
  const fig=structuredClone(chart.figure); const rows=limitedRows(chart,limit); if(!fig.data?.length) return fig;
  const trace=fig.data[0];
  if(chart.orientation==='horizontal'){
    trace.x=rows.map(r=>r[chart.x]);
    trace.y=rows.map(r=>chart.chart_type==='change_bar'?`${r.group?`${r.group} · `:''}${r.period}`:r[chart.y]);
    trace.text=trace.x.map(v=>fmt(v,chart.x||''));
    if(chart.y==='category') trace.customdata=rows.map(r=>[r.share,r.count]);
    if(chart.y==='node') trace.customdata=rows.map(r=>[r.in_degree,r.out_degree]);
  }else{
    trace.x=rows.map(r=>r[chart.x]); trace.y=rows.map(r=>r[chart.y]); trace.text=trace.y.map(v=>fmt(v,chart.y||''));
  }
  fig.layout.height=Math.max(330,chart.orientation==='horizontal'?rows.length*28+105:360);
  return fig;
}
async function renderChart(chart, limit=null){
  const element=document.getElementById(`chart-${chart.id}`); if(!element) return;
  const fig=limit?figureForLimit(chart,limit):chart.figure;
  await Plotly.react(element,fig.data||[],fig.layout||{},PLOT_CONFIG);
}
async function renderAll(){
  try{
    await Promise.all(CHARTS.map(chart=>renderChart(chart)));
    window.__VIS_READY__=true;
    document.getElementById('report-status').textContent=`${CHARTS.length} evidence panel${CHARTS.length===1?'':'s'} ready.`;
  }catch(error){
    const box=document.getElementById('js-error'); box.style.display='block'; box.textContent=`Chart rendering error: ${error}`; console.error(error);
  }
}
document.querySelectorAll('.chart-limit').forEach(select=>select.addEventListener('change',async event=>{
  const chart=CHART_MAP[event.target.dataset.chart]; await renderChart(chart,Number(event.target.value));
  document.getElementById('report-status').textContent=`Updated ${chart.title}.`;
}));
document.querySelectorAll('.reset-chart').forEach(button=>button.addEventListener('click',async event=>{
  const chart=CHART_MAP[event.target.dataset.chart]; const select=document.querySelector(`.chart-limit[data-chart="${chart.id}"]`);
  if(select){const initial=Math.min(chart.top_k||15,chart.rows.length); select.value=String(initial); await renderChart(chart,initial);}else{await renderChart(chart);}
  document.getElementById('report-status').textContent=`Reset ${chart.title}.`;
}));
document.getElementById('reset-all').addEventListener('click',async()=>{
  for(const chart of CHARTS){const select=document.querySelector(`.chart-limit[data-chart="${chart.id}"]`);if(select){const initial=Math.min(chart.top_k||15,chart.rows.length);select.value=String(initial);await renderChart(chart,initial);}else await renderChart(chart);}
  document.getElementById('report-status').textContent='All charts reset.';
});
document.getElementById('question-jump').addEventListener('change',event=>{if(event.target.value)document.getElementById(event.target.value)?.scrollIntoView({behavior:'smooth',block:'start'});});
renderAll();
</script>
</body>
</html>'''
