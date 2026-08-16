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
        "%%QUESTION_CARDS%%": _question_cards(questions, coverage, fact_map, charts),
        "%%CHART_PANELS%%": _chart_panels(charts, fact_map),
        "%%PAYOFF%%": _payoff(story, fact_map, questions, coverage),
        "%%METHODOLOGY%%": _methodology(bundle, profile, results, generation_meta),
        "%%FACT_TABLE%%": _fact_table(facts),
        "%%PLOTLY_JS%%": _inline_js(get_plotlyjs()),
        "%%REPORT_JSON%%": script_json(report_payload),
        "%%CHARTS_JSON%%": script_json([asdict(chart) for chart in charts]),
        "%%FACT_LEDGER_JSON%%": script_json({"facts": [asdict(fact) for fact in facts]}),
        "%%QUESTION_BANK_JSON%%": script_json({"questions": [asdict(question) for question in questions], "coverage": [asdict(item) for item in coverage]}),
    }
    output = HTML_TEMPLATE
    for key, value in replacements.items():
        output = output.replace(key, value)
    return output


def _inline_js(source: str) -> str:
    """Hide tag-like text in inlined JavaScript from anything that parses HTML.

    Plotly's bundle carries the literal ``<a href=`` inside string and regex
    literals. A host that rewrites anchor hrefs treats that as real markup and
    percent-encodes the rest of the "attribute", which corrupts the bundle and
    leaves ``Plotly`` undefined. ``\\x3c`` is the same character to a JavaScript
    parser and is legal in both string and regex literals.
    """
    for opener in ("<a href=", "<script", "</script", "<!--"):
        source = source.replace(opener, "\\x3c" + opener[1:])
    return source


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
        chart_link = (
            f'<button type="button" class="small-link" data-scroll-to="panel-{html.escape(target)}">Open supporting chart</button>'
            if target
            else ""
        )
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
        share_control = ""
        if chart.metadata.get("supports_share") and any(row.get("share") is not None for row in chart.rows[:3]):
            share_control = (
                f'<div class="mode-toggle" role="group" aria-label="Value mode">'
                f'<button type="button" class="mode-btn is-active" data-chart="{html.escape(chart.id)}" data-mode="counts">Counts</button>'
                f'<button type="button" class="mode-btn" data-chart="{html.escape(chart.id)}" data-mode="share">Share (%)</button>'
                f"</div>"
            )
        disclosure = f'<p class="disclosure">{html.escape(chart.disclosure)}</p>' if chart.disclosure else ""
        panels.append(
            f'<article class="panel" id="panel-{html.escape(chart.id)}" data-chart-panel="{html.escape(chart.id)}">'
            f'<div class="panel-heading"><div><div class="eyebrow">Evidence · {html.escape(chart.id)}</div>'
            f'<h2>{html.escape(chart.title)}</h2><p class="caption">{html.escape(chart.subtitle)}</p></div>'
            f'<div class="panel-controls">{share_control}{limit_control}'
            f'<button type="button" class="reset-chart" data-chart="{html.escape(chart.id)}">Reset chart</button></div></div>'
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


def _payoff(
    story: StoryPlan,
    fact_map: dict[str, Fact],
    questions: list[Question] | None = None,
    coverage: list[CoverageEntry] | None = None,
) -> str:
    questions = questions or []
    coverage_map = {item.question_id: item for item in (coverage or [])}
    blocks: list[str] = []
    ordered = sorted(questions, key=lambda question: (question.required, question.priority == "high"), reverse=True)
    for index, question in enumerate(ordered[:6], start=1):
        item = coverage_map.get(question.id)
        answer_facts = [fact_map[fact_id] for fact_id in (item.fact_ids if item else []) if fact_id in fact_map]
        if not answer_facts:
            continue
        statement = answer_facts[0].statement
        blocks.append(
            f'<div class="takeaway-item">'
            f'<div class="takeaway-index">{index}</div>'
            f'<div><strong>{html.escape(question.text)}</strong>'
            f'<p><span class="fact-chip">{html.escape(answer_facts[0].id)}</span>{html.escape(statement)}</p></div>'
            f"</div>"
        )
    payoff_facts = [fact_map[fact_id] for fact_id in story.payoff_fact_ids if fact_id in fact_map]
    if not payoff_facts and story.headline_fact_id in fact_map:
        payoff_facts = [fact_map[story.headline_fact_id]]
    bottom = "".join(
        f'<p class="bottom-line"><span class="fact-chip">{html.escape(fact.id)}</span>{html.escape(fact.statement)}</p>'
        for fact in payoff_facts[:3]
    )
    if not blocks and not bottom:
        return "<p>Verified findings are listed in the fact ledger below.</p>"
    body = "".join(blocks) or "".join(
        f'<p><span class="fact-chip">{html.escape(fact.id)}</span>{html.escape(fact.statement)}</p>' for fact in payoff_facts
    )
    closer = f'<p class="bottom-label">Bottom line</p>{bottom}' if bottom and blocks else bottom
    return f'<div class="takeaway-list">{body}</div>{closer}'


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
<meta name="color-scheme" content="light dark">
<title>%%PAGE_TITLE%%</title>
<style>
:root{
  --ink:#18212b;--muted:#5b6875;--line:rgba(24,33,43,.12);--paper:#eef2f5;--panel:rgba(255,255,255,.88);
  --accent:#0b6e99;--accent-soft:#d7ebf4;--accent2:#c97816;--good:#0f7a5a;--warn:#9a6700;--bad:#b42318;
  --shadow:0 18px 40px rgba(24,33,43,.08);--nav:rgba(238,242,245,.92);--hero-a:#f7fafc;--hero-b:#dceaf3;
  --chip:#e8f3f8;--chip-ink:#0b5475;--insight:#f2f8fb;--font-display:"Iowan Old Style","Palatino Linotype",Palatino,"Book Antiqua",Georgia,serif;
  --font-body:"Avenir Next","Segoe UI",Candara,Calibri,sans-serif;
}
html[data-theme="dark"]{
  --ink:#e8eef4;--muted:#9aabba;--line:rgba(232,238,244,.14);--paper:#101820;--panel:rgba(22,32,42,.92);
  --accent:#5eb6df;--accent-soft:#1a3342;--accent2:#e0a24a;--good:#4fd1a5;--warn:#e0b45a;--bad:#f08078;
  --shadow:0 18px 40px rgba(0,0,0,.35);--nav:rgba(16,24,32,.92);--hero-a:#15202b;--hero-b:#1a3140;
  --chip:#1c3342;--chip-ink:#b7dceb;--insight:#172633;
}
*{box-sizing:border-box}
html{scroll-behavior:smooth}
body{
  margin:0;background:
    radial-gradient(1200px 520px at 8% -10%,rgba(11,110,153,.16),transparent 55%),
    radial-gradient(900px 480px at 100% 0%,rgba(201,120,22,.10),transparent 50%),
    linear-gradient(180deg,var(--paper),var(--paper));
  color:var(--ink);font-family:var(--font-body);line-height:1.55;
}
a{color:var(--accent)}
main{max-width:1180px;margin:0 auto;padding:28px 22px 72px}
.skip{position:absolute;left:-999px;top:auto} .skip:focus{left:16px;top:12px;z-index:50;background:#fff;padding:8px 12px;border-radius:8px}
.topbar{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;margin-bottom:18px}
.brand{font-size:.72rem;font-weight:800;letter-spacing:.14em;text-transform:uppercase;color:var(--accent)}
.actions{display:flex;gap:8px;flex-wrap:wrap}
.actions button,.reset-chart,.mode-btn{
  font:inherit;border:1px solid var(--line);background:var(--panel);color:var(--ink);border-radius:999px;
  padding:8px 13px;font-weight:700;cursor:pointer;backdrop-filter:blur(8px)
}
.actions button:hover,.reset-chart:hover,.mode-btn:hover{border-color:var(--accent);color:var(--accent)}
.mode-toggle{display:inline-flex;border:1px solid var(--line);border-radius:999px;overflow:hidden;background:var(--panel)}
.mode-btn{border:0;border-radius:0;padding:7px 11px;font-size:.74rem}
.mode-btn.is-active{background:var(--accent);color:#fff}
header{
  background:linear-gradient(145deg,var(--hero-a),var(--hero-b));
  border:1px solid var(--line);border-radius:28px;padding:34px 34px 30px;box-shadow:var(--shadow);
  position:relative;overflow:hidden
}
header::after{
  content:"";position:absolute;inset:auto -10% -40% 45%;height:180px;
  background:radial-gradient(circle,rgba(11,110,153,.18),transparent 70%);pointer-events:none
}
.eyebrow{color:var(--accent);font-size:.72rem;font-weight:800;letter-spacing:.14em;text-transform:uppercase}
h1{font-family:var(--font-display);font-size:clamp(2.1rem,4.8vw,3.8rem);line-height:1.05;letter-spacing:-.03em;margin:10px 0 14px;max-width:980px;font-weight:700}
h2{font-family:var(--font-display);letter-spacing:-.02em;font-weight:700}
.lede{font-size:clamp(1.02rem,1.5vw,1.22rem);color:var(--muted);max-width:860px;margin:0;line-height:1.55}
.badges{display:flex;gap:8px;flex-wrap:wrap;margin-top:22px}
.badge,.fact-chip{display:inline-flex;align-items:center;border:1px solid var(--line);background:var(--chip);border-radius:999px;padding:4px 10px;font-size:.72rem;font-weight:750;color:var(--chip-ink)}
.fact-chip{margin-right:7px;padding:2px 8px}
.section-nav{
  position:sticky;top:0;z-index:30;display:flex;gap:6px;flex-wrap:wrap;align-items:center;
  background:var(--nav);backdrop-filter:blur(12px);border:1px solid var(--line);border-radius:999px;
  padding:8px;margin:18px 0 8px;box-shadow:0 8px 24px rgba(24,33,43,.05)
}
.section-nav a,.section-nav .nav-link,.small-link{
  text-decoration:none;color:var(--muted);font-size:.78rem;font-weight:750;padding:8px 12px;border-radius:999px;
  border:0;background:transparent;cursor:pointer;font:inherit
}
.section-nav a:hover,.section-nav a.is-active,.section-nav .nav-link:hover,.section-nav .nav-link.is-active{background:var(--accent);color:#fff}
.small-link{font-size:.75rem;font-weight:750;color:var(--accent);padding:0;border-radius:0}
.status-bar{display:flex;align-items:center;gap:10px;flex-wrap:wrap;padding:4px 4px 0;margin-bottom:4px}
select{font:inherit;border:1px solid var(--line);border-radius:10px;padding:8px 10px;background:var(--panel);color:var(--ink);max-width:min(520px,85vw)}
#report-status{font-size:.78rem;color:var(--muted)}
.kpis{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin:16px 0 8px}
.kpi{background:var(--panel);border:1px solid var(--line);border-radius:18px;padding:16px 18px;min-width:0;backdrop-filter:blur(6px)}
.kpi-value{font-family:var(--font-display);font-size:clamp(1.4rem,2.6vw,2.15rem);font-weight:700;letter-spacing:-.03em}
.kpi-label{font-size:.84rem;color:var(--muted);font-weight:700;margin-top:4px}
.kpi-source{font-size:.68rem;color:var(--muted);opacity:.85;margin-top:8px}
h1,h2,h3,p,li,.kpi-value,.kpi-label,.kpi-source,.badge,.caption,.disclosure,.provenance,.table-note,.insight,summary{overflow-wrap:anywhere}
.section-heading{display:flex;justify-content:space-between;align-items:end;gap:20px;margin:36px 0 14px}
.section-heading h2{font-size:1.55rem;margin:0}
.section-heading p{margin:0;color:var(--muted);max-width:640px}
.question-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}
.question-card{
  background:var(--panel);border:1px solid var(--line);border-left:4px solid var(--good);
  border-radius:16px;padding:16px 18px;scroll-margin-top:86px
}
.question-card.unanswered{border-left-color:var(--warn)}
.question-card h3{font-size:1rem;margin:8px 0;font-family:var(--font-display)}
.question-card p{font-size:.9rem;color:var(--muted);margin:0}
.question-meta{display:flex;justify-content:space-between;gap:12px;color:var(--muted);font-size:.68rem;font-weight:750;text-transform:uppercase;letter-spacing:.05em}
.question-links{display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-top:12px}
.panels{display:grid;grid-template-columns:1fr;gap:18px}
.panel{
  background:var(--panel);border:1px solid var(--line);border-radius:22px;padding:22px;
  min-width:0;box-shadow:var(--shadow);scroll-margin-top:86px
}
.panel-heading{display:flex;justify-content:space-between;align-items:start;gap:16px}
.panel h2{font-size:1.4rem;margin:4px 0 6px}
.caption{color:var(--muted);font-size:.88rem;margin:0;max-width:820px}
.panel-controls{display:flex;align-items:end;gap:8px;flex-wrap:wrap;justify-content:flex-end}
.mini-control{display:flex;flex-direction:column;font-size:.68rem;font-weight:750;color:var(--muted);gap:4px}
.mini-control select{padding:6px 8px;min-width:90px;border-radius:8px}
.reset-chart{font-size:.75rem;padding:7px 11px}
.chart{width:100%;min-height:360px;margin-top:8px}
.disclosure,.provenance,.table-note{font-size:.74rem;color:var(--muted)}
.insight{border-left:3px solid var(--accent);background:var(--insight);padding:12px 14px;margin-top:10px;border-radius:0 12px 12px 0;font-size:.86rem}
.insight ul{margin:7px 0 0;padding-left:18px}
.insight li+li{margin-top:6px}
details{margin-top:12px;border-top:1px solid var(--line);padding-top:10px}
summary{cursor:pointer;font-weight:750;color:var(--muted)}
.table-wrap{width:100%;overflow:auto;margin-top:10px}
.detail-table{border-collapse:collapse;width:100%;min-width:680px;font-size:.76rem}
.detail-table th,.detail-table td{border-bottom:1px solid var(--line);padding:8px;text-align:left;vertical-align:top}
.detail-table th{font-size:.67rem;text-transform:uppercase;letter-spacing:.04em;color:var(--muted);position:sticky;top:0;background:var(--panel)}
.method,.payoff,.evidence{background:var(--panel);border:1px solid var(--line);border-radius:22px;padding:24px;margin-top:18px;box-shadow:var(--shadow);scroll-margin-top:86px}
.method-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}
.method-grid>div{background:var(--insight);border-radius:14px;padding:14px}
.method-grid h3{margin:0 0 6px;font-size:.95rem;font-family:var(--font-display)}
.method-grid p,.method-grid li{font-size:.83rem;color:var(--muted)}
.payoff{border-top:5px solid var(--accent2)}
.payoff h2,.method h2,.evidence h2{margin-top:0}
.takeaway-list{display:grid;gap:14px;margin:8px 0 18px}
.takeaway-item{display:grid;grid-template-columns:42px 1fr;gap:12px;align-items:start}
.takeaway-index{
  width:36px;height:36px;border-radius:50%;display:grid;place-items:center;
  background:var(--accent);color:#fff;font-weight:800;font-size:.9rem
}
.takeaway-item strong{display:block;margin-bottom:4px;font-family:var(--font-display)}
.takeaway-item p{margin:0;color:var(--muted)}
.bottom-label{font-size:.72rem;font-weight:800;letter-spacing:.12em;text-transform:uppercase;color:var(--accent2);margin:18px 0 6px}
.bottom-line{font-size:1.05rem;margin:0 0 8px}
.footer{margin-top:28px;color:var(--muted);font-size:.75rem;text-align:center}
.js-error{display:none;background:#fff1f0;color:var(--bad);border:1px solid #ffc9c5;border-radius:12px;padding:12px;margin:12px 0}
@media(max-width:900px){
  main{padding:18px 14px 52px}header{padding:24px}.kpis{grid-template-columns:repeat(2,minmax(0,1fr))}
  .panels,.question-grid,.method-grid{grid-template-columns:1fr}.panel-heading{display:block}
  .panel-controls{justify-content:flex-start;margin-top:10px}.chart{min-height:300px}
  .section-nav{border-radius:18px}
}
@media(max-width:520px){
  main{padding:12px 10px 40px}header{padding:18px;border-radius:20px}.kpis{gap:8px}.kpi{padding:12px}
  .panel,.method,.payoff,.evidence{padding:14px;border-radius:16px}.chart{min-height:270px}
  .question-meta{display:block}.takeaway-item{grid-template-columns:32px 1fr}
}
</style>
</head>
<body>
<a class="skip" data-scroll-to="main">Skip to main content</a>
<main id="main">
<div class="topbar">
  <div class="brand">Evidence explorer</div>
  <div class="actions">
    <button type="button" id="theme-toggle" aria-pressed="false">Dark mode</button>
    <button type="button" id="export-csv">Export CSV</button>
    <button type="button" id="reset-all">Reset charts</button>
  </div>
</div>
<header id="overview">
<div class="eyebrow">Question-grounded · evidence-first visualization report</div>
<h1>%%HEADLINE%%</h1>
<p class="lede">%%SUBTITLE%%</p>
<div class="badges">%%BADGES%%</div>
</header>
<nav class="section-nav" aria-label="Report sections">
  <button type="button" class="nav-link is-active" data-scroll-to="overview">Overview</button>
  <button type="button" class="nav-link" data-scroll-to="findings">Findings</button>
  <button type="button" class="nav-link" data-scroll-to="visuals">Charts</button>
  <button type="button" class="nav-link" data-scroll-to="takeaway">Takeaway</button>
  <button type="button" class="nav-link" data-scroll-to="methods">Methods</button>
  <button type="button" class="nav-link" data-scroll-to="ledger">Ledger</button>
</nav>
<div class="status-bar" aria-live="polite">
<span id="report-status">All evidence panels are ready.</span>
</div>
<div id="js-error" class="js-error"></div>
<section class="kpis" aria-label="Key metrics">%%KPI_CARDS%%</section>
<section id="findings" aria-labelledby="questions-heading">
<div class="section-heading"><div><div class="eyebrow">Findings</div><h2 id="questions-heading">Answers the report makes directly available</h2></div><p>Each answer points to a verified fact and, where possible, a supporting chart or evidence table.</p></div>
<div class="question-grid">%%QUESTION_CARDS%%</div>
</section>
<section id="visuals" aria-labelledby="evidence-heading">
<div class="section-heading"><div><div class="eyebrow">Visual evidence</div><h2 id="evidence-heading">Charts selected from typed analysis results</h2></div><p>Hover for exact values. Use Counts / Share, top-k, and reset controls. Inspect underlying rows under each panel.</p></div>
<div class="panels">%%CHART_PANELS%%</div>
</section>
<section class="payoff" id="takeaway"><div class="eyebrow">Analyst takeaway</div><h2>What this means</h2>%%PAYOFF%%</section>
<section class="method" id="methods"><div class="eyebrow">Methodology</div><h2>How the report was produced</h2>%%METHODOLOGY%%</section>
<section class="evidence" id="ledger"><div class="eyebrow">Fact ledger</div><h2>Verified claims and their provenance</h2><p class="caption">Every quantitative narrative claim in this artifact is linked to an analysis result below.</p>%%FACT_TABLE%%</section>
<div class="footer">Generated from the supplied task and dataset. No CDN, remote font, runtime fetch, or external asset is required. Press ? for shortcuts.</div>
</main>
<script>%%PLOTLY_JS%%</script>
<script type="application/json" id="fact-ledger">%%FACT_LEDGER_JSON%%</script>
<script type="application/json" id="question-bank">%%QUESTION_BANK_JSON%%</script>
<script type="application/json" id="report-data">%%REPORT_JSON%%</script>
<script>
const CHARTS = %%CHARTS_JSON%%;
const CHART_MAP = Object.fromEntries(CHARTS.map(chart => [chart.id, chart]));
const CHART_MODE = Object.fromEntries(CHARTS.map(chart => [chart.id, 'counts']));
const PLOT_CONFIG = {responsive:true,displaylogo:false,scrollZoom:false,modeBarButtonsToRemove:['lasso2d','select2d']};
let STATUS_TICK = 0;
function setStatus(message){
  STATUS_TICK += 1;
  const node=document.getElementById('report-status');
  if(node) node.textContent=`${message} · ${STATUS_TICK}`;
}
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
  const shareMode = CHART_MODE[chart.id]==='share' && chart.y==='category';
  if(chart.orientation==='horizontal'){
    if(shareMode){
      trace.x=rows.map(r=>Number(r.share||0));
      trace.text=trace.x.map(v=>fmt(v,'share'));
      if(fig.layout?.xaxis){ fig.layout.xaxis.title={text:'Share'}; fig.layout.xaxis.tickformat='.0%'; }
    }else{
      trace.x=rows.map(r=>r[chart.x]);
      trace.text=trace.x.map(v=>fmt(v,chart.x||''));
      if(fig.layout?.xaxis){ fig.layout.xaxis.title={text:chart.figure?.layout?.xaxis?.title?.text||'Value'}; delete fig.layout.xaxis.tickformat; }
    }
    trace.y=rows.map(r=>chart.chart_type==='change_bar'?`${r.group?`${r.group} · `:''}${r.period}`:r[chart.y]);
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
  const fig=limit?figureForLimit(chart,limit):(CHART_MODE[chart.id]==='share'?figureForLimit(chart, Math.min(chart.top_k||15, chart.rows.length)):chart.figure);
  await Plotly.react(element,fig.data||[],fig.layout||{},PLOT_CONFIG);
}
async function renderAll(){
  try{
    await Promise.all(CHARTS.map(chart=>renderChart(chart)));
    window.__VIS_READY__=true;
    setStatus(`${CHARTS.length} evidence panel${CHARTS.length===1?'':'s'} ready`);
  }catch(error){
    const box=document.getElementById('js-error'); box.style.display='block'; box.textContent=`Chart rendering error: ${error}`; console.error(error);
  }
}
document.querySelectorAll('.chart-limit').forEach(select=>select.addEventListener('change',async event=>{
  const chart=CHART_MAP[event.target.dataset.chart]; await renderChart(chart,Number(event.target.value));
  setStatus(`Updated ${chart.title}`);
}));
document.querySelectorAll('.mode-btn').forEach(button=>button.addEventListener('click',async event=>{
  const chartId=event.target.dataset.chart; const mode=event.target.dataset.mode; const chart=CHART_MAP[chartId];
  CHART_MODE[chartId]=mode;
  document.querySelectorAll(`.mode-btn[data-chart="${chartId}"]`).forEach(btn=>btn.classList.toggle('is-active', btn.dataset.mode===mode));
  const select=document.querySelector(`.chart-limit[data-chart="${chartId}"]`);
  const limit=select?Number(select.value):Math.min(chart.top_k||15, chart.rows.length);
  await renderChart(chart, limit);
  setStatus(`Showing ${mode} for ${chart.title}`);
}));
document.querySelectorAll('.reset-chart').forEach(button=>button.addEventListener('click',async event=>{
  const chart=CHART_MAP[event.target.dataset.chart]; const select=document.querySelector(`.chart-limit[data-chart="${chart.id}"]`);
  CHART_MODE[chart.id]='counts';
  document.querySelectorAll(`.mode-btn[data-chart="${chart.id}"]`).forEach(btn=>btn.classList.toggle('is-active', btn.dataset.mode==='counts'));
  if(select){const initial=Math.min(chart.top_k||15,chart.rows.length); select.value=String(initial); await renderChart(chart,initial);}else{await renderChart(chart);}
  setStatus(`Reset ${chart.title}`);
}));
document.getElementById('reset-all').addEventListener('click',async()=>{
  for(const chart of CHARTS){
    CHART_MODE[chart.id]='counts';
    document.querySelectorAll(`.mode-btn[data-chart="${chart.id}"]`).forEach(btn=>btn.classList.toggle('is-active', btn.dataset.mode==='counts'));
    const select=document.querySelector(`.chart-limit[data-chart="${chart.id}"]`);
    if(select){const initial=Math.min(chart.top_k||15,chart.rows.length);select.value=String(initial);await renderChart(chart,initial);}else await renderChart(chart);
  }
  setStatus('All charts reset');
});
document.getElementById('theme-toggle').addEventListener('click',()=>{
  const dark=document.documentElement.getAttribute('data-theme')==='dark';
  document.documentElement.setAttribute('data-theme', dark?'':'dark');
  document.getElementById('theme-toggle').setAttribute('aria-pressed', String(!dark));
  document.getElementById('theme-toggle').textContent=dark?'Dark mode':'Light mode';
  setStatus(dark?'Light mode on':'Dark mode on');
});
document.getElementById('export-csv').addEventListener('click',()=>{
  try{
    const payload=JSON.parse(document.getElementById('fact-ledger').textContent||'{}');
    const facts=payload.facts||[];
    const header=['fact_id','kind','statement','analysis_id','confidence'];
    const lines=[header.join(',')].concat(facts.map(f=>header.map(k=>`"${String(f[k]??'').replaceAll('"','""')}"`).join(',')));
    const blob=new Blob([lines.join('\n')],{type:'text/csv'});
    const url=URL.createObjectURL(blob); const a=document.createElement('a'); a.href=url; a.download='fact-ledger.csv'; a.click(); URL.revokeObjectURL(url);
    setStatus('Exported fact ledger CSV');
  }catch(error){ setStatus(`Export failed: ${error}`); }
});
function scrollToId(id){
  const el=document.getElementById(id); if(!el) return;
  el.scrollIntoView({behavior:'smooth',block:'start'});
  setStatus(`Viewing ${id}`);
}
document.querySelectorAll('[data-scroll-to]').forEach(node=>{
  node.addEventListener('click',event=>{
    event.preventDefault();
    scrollToId(node.getAttribute('data-scroll-to'));
  });
});
const navLinks=[...document.querySelectorAll('.section-nav .nav-link')];
const sections=navLinks.map(btn=>document.getElementById(btn.getAttribute('data-scroll-to'))).filter(Boolean);
const observer=new IntersectionObserver(entries=>{
  const visible=entries.filter(e=>e.isIntersecting).sort((a,b)=>b.intersectionRatio-a.intersectionRatio)[0];
  if(!visible) return;
  navLinks.forEach(btn=>btn.classList.toggle('is-active', btn.getAttribute('data-scroll-to')===visible.target.id));
},{rootMargin:'-20% 0px -55% 0px', threshold:[0.15,0.4]});
sections.forEach(section=>observer.observe(section));
document.addEventListener('keydown',event=>{
  if(event.key==='?' && !event.metaKey && !event.ctrlKey && !event.altKey){
    event.preventDefault();
    alert('Shortcuts:\\n? help\\nEsc dismiss\\nTab navigate\\nDark mode / Export CSV / Reset in the top bar');
  }
});
renderAll();
</script>
</body>
</html>'''
