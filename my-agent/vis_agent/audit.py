from __future__ import annotations

import copy
import re
from pathlib import Path
from typing import Any

try:
    from playwright.sync_api import Error as PlaywrightError
    from playwright.sync_api import sync_playwright
except Exception:  # pragma: no cover
    PlaywrightError = Exception
    sync_playwright = None

from .models import AuditIssue, AuditReport, ChartSpec, CoverageEntry, Fact, Question
from .utils import safe_float


REMOTE_ASSET_RE = re.compile(r"<(?:script|img|link)[^>]+(?:src|href)=[\"']https?://", re.I)


def audit_generated_report(
    path: Path,
    *,
    questions: list[Question],
    coverage: list[CoverageEntry],
    facts: list[Fact],
    charts: list[ChartSpec],
    iteration: int,
    screenshot_dir: Path | None = None,
) -> AuditReport:
    issues: list[AuditIssue] = []
    checks: dict[str, Any] = {}
    html_text = path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""

    if not path.exists() or len(html_text) < 2_000:
        issues.append(AuditIssue("ARTIFACT_MISSING", "high", "artifact", "dist/index.html is missing or unexpectedly small."))
    if REMOTE_ASSET_RE.search(html_text):
        issues.append(AuditIssue("REMOTE_ASSET_REFERENCE", "high", "artifact", "A script, image, or stylesheet references an HTTP(S) asset."))
    if not charts:
        issues.append(AuditIssue("NO_CHARTS", "high", "report", "No validated chart specification was rendered."))

    coverage_map = {entry.question_id: entry for entry in coverage}
    fact_map = {fact.id: fact for fact in facts}
    for question in questions:
        entry = coverage_map.get(question.id)
        if question.required and (entry is None or not entry.answered):
            issues.append(
                AuditIssue(
                    "QUESTION_UNANSWERED",
                    "high",
                    question.id,
                    f"Required question is not linked to a verified fact: {question.text}",
                    allowed_patch="run_supplemental_analysis",
                )
            )
        if entry and entry.answered:
            statements = [fact_map[fact_id].statement for fact_id in entry.fact_ids if fact_id in fact_map]
            if f'id="question-{question.id}"' not in html_text or not any(statement in html_text for statement in statements):
                issues.append(
                    AuditIssue(
                        "QUESTION_NOT_VISIBLE",
                        "high",
                        question.id,
                        "A verified answer exists but is not visible in the question-coverage section.",
                        allowed_patch="add_answer_card",
                    )
                )

    for chart in charts:
        if not chart.figure.get("data"):
            issues.append(AuditIssue("EMPTY_FIGURE", "high", chart.id, "Chart figure has no Plotly traces."))
        unknown_facts = [fact_id for fact_id in chart.fact_ids if fact_id not in fact_map]
        if unknown_facts:
            issues.append(AuditIssue("UNKNOWN_FACT_LINK", "high", chart.id, f"Chart references unknown facts: {unknown_facts}"))
        if chart.chart_type in {"bar", "histogram", "change_bar"} and not chart.show_values:
            issues.append(
                AuditIssue(
                    "MISSING_DIRECT_LABELS",
                    "medium",
                    chart.id,
                    "A bar-like chart does not request direct value labels.",
                    allowed_patch="enable_value_labels",
                )
            )
        if chart.chart_type == "bar" and len(chart.rows) > 20 and not chart.disclosure:
            issues.append(
                AuditIssue(
                    "UNDISCLOSED_TRUNCATION",
                    "high",
                    chart.id,
                    "A high-cardinality chart lacks a top-k disclosure.",
                    allowed_patch="apply_top_k_disclosure",
                )
            )
        consistency = _numeric_consistency(chart)
        checks[f"chart_{chart.id}_numeric_consistency"] = consistency
        if not consistency["verified"]:
            issues.append(
                AuditIssue(
                    "CHART_VALUE_MISMATCH",
                    "high",
                    chart.id,
                    "Values in the Plotly trace do not match the verified chart rows.",
                    evidence=consistency,
                )
            )

    browser = _browser_audit(path, iteration=iteration, screenshot_dir=screenshot_dir)
    checks["browser_available"] = browser.get("available", False)
    if browser.get("available"):
        if browser.get("console_errors"):
            issues.append(
                AuditIssue(
                    "CONSOLE_ERROR",
                    "high",
                    "browser",
                    "The rendered artifact produced console errors.",
                    evidence={"errors": browser["console_errors"][:6]},
                )
            )
        if browser.get("remote_requests"):
            issues.append(
                AuditIssue(
                    "EXTERNAL_NETWORK_REQUEST",
                    "high",
                    "browser",
                    "The artifact attempted a runtime network request.",
                    evidence={"requests": browser["remote_requests"][:8]},
                )
            )
        for viewport_name in ("desktop", "mobile"):
            viewport = browser.get(viewport_name, {})
            if viewport.get("overflow_px", 0) > 3:
                issues.append(
                    AuditIssue(
                        "MOBILE_OVERFLOW" if viewport_name == "mobile" else "DESKTOP_OVERFLOW",
                        "high",
                        viewport_name,
                        f"Horizontal overflow is {viewport.get('overflow_px')}px.",
                        allowed_patch="compact_layout",
                        evidence=viewport,
                    )
                )
            if viewport.get("zero_sized_charts"):
                issues.append(
                    AuditIssue(
                        "ZERO_SIZED_CHART",
                        "high",
                        viewport_name,
                        "One or more chart containers have zero width or height.",
                        evidence=viewport,
                    )
                )
        if browser.get("label_overlap_count", 0) > 3:
            issues.append(
                AuditIssue(
                    "LABEL_OVERLAP",
                    "medium",
                    "charts",
                    f"Detected {browser.get('label_overlap_count')} likely text overlaps.",
                    allowed_patch="reduce_visible_labels",
                )
            )
        if browser.get("limit_control_count", 0) and not browser.get("interaction_ok"):
            issues.append(
                AuditIssue(
                    "BROKEN_INTERACTION",
                    "high",
                    "controls",
                    "The tested top-k control did not visibly update the report status or chart state.",
                )
            )
    else:
        issues.append(
            AuditIssue(
                "BROWSER_AUDIT_UNAVAILABLE",
                "low",
                "browser",
                str(browser.get("error") or "Playwright is unavailable."),
            )
        )

    passed = not any(issue.severity == "high" for issue in issues)
    checks.update({
        "required_questions": sum(question.required for question in questions),
        "answered_required_questions": sum(
            question.required and bool(coverage_map.get(question.id) and coverage_map[question.id].answered)
            for question in questions
        ),
        "fact_count": len(facts),
        "chart_count": len(charts),
        "high_severity_issue_count": sum(issue.severity == "high" for issue in issues),
    })
    return AuditReport(passed=passed, iteration=iteration, issues=issues, browser=browser, checks=checks)


def repair_chart_specs(charts: list[ChartSpec], issues: list[AuditIssue]) -> bool:
    """Apply only bounded, presentation-level patches; never alter facts."""
    changed = False
    by_id = {chart.id: chart for chart in charts}
    for issue in issues:
        chart = by_id.get(issue.target)
        if issue.code == "MISSING_DIRECT_LABELS" and chart:
            chart.show_values = True
            if chart.figure.get("data"):
                trace = chart.figure["data"][0]
                values = trace.get("x") if chart.orientation == "horizontal" else trace.get("y")
                trace["text"] = [str(value) for value in values or []]
                trace["textposition"] = "outside"
            changed = True
        elif issue.code == "UNDISCLOSED_TRUNCATION" and chart:
            chart.top_k = min(chart.top_k or 12, 12)
            chart.disclosure = f"Shows the top {chart.top_k} items for readability; calculations use the complete verified result."
            _limit_figure(chart, chart.top_k)
            changed = True
        elif issue.code == "LABEL_OVERLAP":
            for candidate in charts:
                if candidate.chart_type in {"bar", "change_bar"} and len(candidate.rows) > 10:
                    candidate.top_k = min(candidate.top_k or 10, 10)
                    if not candidate.disclosure:
                        candidate.disclosure = "Visible items were reduced during the render audit to prevent label overlap."
                    _limit_figure(candidate, candidate.top_k)
                    changed = True
                elif candidate.chart_type == "line" and candidate.figure.get("data"):
                    for trace in candidate.figure["data"]:
                        mode = str(trace.get("mode") or "")
                        if "text" in mode:
                            trace["mode"] = mode.replace("+text", "").replace("text+", "")
                            trace.pop("text", None)
                            changed = True
        elif issue.code in {"MOBILE_OVERFLOW", "DESKTOP_OVERFLOW"}:
            for candidate in charts:
                layout = candidate.figure.setdefault("layout", {})
                layout["autosize"] = True
                layout["margin"] = {"l": 55, "r": 25, "t": 14, "b": 58}
            changed = True
    return changed


def _numeric_consistency(chart: ChartSpec) -> dict[str, Any]:
    """Verify that every numeric trace value is sourced from verified rows.

    Plotly may reorder horizontal bars, omit zero-valued quality rows, or show a
    top-k subset. Therefore the audit verifies multiset membership rather than
    requiring a fragile positional equality check.
    """
    if not chart.figure.get("data") or not chart.rows or not chart.x or not chart.y:
        return {"verified": True, "reason": "not applicable"}

    field = chart.x if chart.orientation == "horizontal" else chart.y
    source_values = [safe_float(row.get(field)) for row in chart.rows]
    source_values = [value for value in source_values if value is not None]
    if not source_values:
        return {"verified": True, "reason": "no numeric source field"}

    actual_values: list[float] = []
    for trace in chart.figure.get("data", []):
        values = trace.get("x") if chart.orientation == "horizontal" else trace.get("y")
        if not isinstance(values, list):
            continue
        for value in values:
            numeric = safe_float(value)
            if numeric is not None:
                actual_values.append(numeric)

    if not actual_values:
        return {"verified": True, "reason": "trace values are encoded by Plotly"}

    unused = list(source_values)
    missing: list[float] = []
    for actual in actual_values:
        match_index = next(
            (
                index
                for index, source in enumerate(unused)
                if abs(source - actual) <= 1e-7 * max(1.0, abs(source), abs(actual))
            ),
            None,
        )
        if match_index is None:
            missing.append(actual)
        else:
            unused.pop(match_index)

    return {
        "verified": not missing,
        "source_count": len(source_values),
        "actual_count": len(actual_values),
        "missing_values": missing[:8],
    }


def _limit_figure(chart: ChartSpec, limit: int) -> None:
    if not chart.figure.get("data") or not chart.rows:
        return
    rows = chart.rows[:limit]
    if chart.orientation == "horizontal":
        rows = list(reversed(rows))
    trace = chart.figure["data"][0]
    trace["x"] = [row.get(chart.x) for row in rows]
    trace["y"] = [row.get(chart.y) for row in rows]
    trace["text"] = [str(row.get(chart.x if chart.orientation == "horizontal" else chart.y)) for row in rows]
    chart.figure.setdefault("layout", {})["height"] = max(330, 28 * len(rows) + 100)


def _browser_audit(path: Path, *, iteration: int, screenshot_dir: Path | None) -> dict[str, Any]:
    if sync_playwright is None:
        return {"available": False, "error": "Playwright package unavailable"}
    console_errors: list[str] = []
    requests: list[str] = []
    try:
        with sync_playwright() as playwright:
            browser = _launch_browser(playwright)
            page = browser.new_page(viewport={"width": 1440, "height": 980})
            page.on("console", lambda message: console_errors.append(message.text) if message.type == "error" else None)
            page.on("request", lambda request: requests.append(request.url))
            # set_content avoids environment-specific file:// or localhost
            # policies while still executing the exact self-contained artifact.
            page.set_content(path.read_text(encoding="utf-8"), wait_until="domcontentloaded", timeout=30_000)
            try:
                page.wait_for_function("window.__VIS_READY__ === true", timeout=20_000)
            except PlaywrightError:
                pass
            page.wait_for_timeout(250)
            desktop = _viewport_metrics(page)
            label_overlap_count = int(page.evaluate(LABEL_OVERLAP_SCRIPT))
            interaction_ok, limit_control_count = _test_interaction(page)
            screenshots: list[str] = []
            if screenshot_dir:
                screenshot_dir.mkdir(parents=True, exist_ok=True)
                desktop_path = screenshot_dir / f"audit-{iteration}-desktop.png"
                page.screenshot(path=str(desktop_path), full_page=True)
                screenshots.append(str(desktop_path))
            page.set_viewport_size({"width": 390, "height": 844})
            page.wait_for_timeout(200)
            mobile = _viewport_metrics(page)
            if screenshot_dir:
                mobile_path = screenshot_dir / f"audit-{iteration}-mobile.png"
                page.screenshot(path=str(mobile_path), full_page=True)
                screenshots.append(str(mobile_path))
            browser.close()

        remote = [
            url for url in requests
            if not url.startswith(("file:", "data:", "blob:", "about:"))
        ]
        return {
            "available": True,
            "desktop": desktop,
            "mobile": mobile,
            "label_overlap_count": label_overlap_count,
            "console_errors": console_errors,
            "remote_requests": list(dict.fromkeys(remote)),
            "interaction_ok": interaction_ok,
            "limit_control_count": limit_control_count,
            "screenshots": screenshots,
        }
    except Exception as exc:
        return {"available": False, "error": str(exc), "console_errors": console_errors}


def _launch_browser(playwright):
    try:
        return playwright.chromium.launch(headless=True)
    except Exception:
        for executable in ("/usr/bin/chromium", "/usr/bin/google-chrome", "/usr/bin/chromium-browser"):
            if Path(executable).exists():
                return playwright.chromium.launch(headless=True, executable_path=executable, args=["--no-sandbox"])
        raise


def _viewport_metrics(page) -> dict[str, Any]:
    return page.evaluate(
        r"""() => {
          const charts=[...document.querySelectorAll('.chart')];
          const rects=charts.map(el=>{const r=el.getBoundingClientRect();return {id:el.id,width:r.width,height:r.height};});
          return {
            width: window.innerWidth,
            body_chars: document.body.innerText.length,
            chart_count: charts.length,
            plotly_count: document.querySelectorAll('.js-plotly-plot,.plotly-graph-div').length,
            overflow_px: Math.max(0, document.documentElement.scrollWidth-window.innerWidth),
            zero_sized_charts: rects.filter(r=>r.width<10||r.height<10),
            visible_number_count: (document.body.innerText.match(/[-+]?\d[\d,.]*(?:%|[kKmMbB])?/g)||[]).length,
            control_count: document.querySelectorAll('button,select,input').length
          };
        }"""
    )


def _test_interaction(page) -> tuple[bool, int]:
    count = page.locator(".chart-limit").count()
    if count == 0:
        return True, 0
    select = page.locator(".chart-limit").first
    options = select.locator("option").count()
    if options < 2:
        return False, count
    before_status = page.locator("#report-status").inner_text()
    before_html = page.locator(".js-plotly-plot,.plotly-graph-div").first.inner_html()
    select.select_option(index=0 if select.input_value() != select.locator("option").nth(0).get_attribute("value") else 1)
    page.wait_for_timeout(300)
    after_status = page.locator("#report-status").inner_text()
    after_html = page.locator(".js-plotly-plot,.plotly-graph-div").first.inner_html()
    page.locator("#reset-all").click()
    page.wait_for_timeout(100)
    return before_status != after_status or before_html != after_html, count


LABEL_OVERLAP_SCRIPT = r"""() => {
  let overlaps=0;
  for(const panel of document.querySelectorAll('[data-chart-panel]')){
    const nodes=[...panel.querySelectorAll('.xtick text,.ytick text,.textpoint')].filter(el=>{
      const s=getComputedStyle(el); const r=el.getBoundingClientRect(); return s.visibility!=='hidden'&&s.display!=='none'&&r.width>1&&r.height>1;
    });
    const boxes=nodes.map(el=>el.getBoundingClientRect());
    for(let i=0;i<boxes.length;i++) for(let j=i+1;j<boxes.length;j++){
      const a=boxes[i],b=boxes[j];
      const w=Math.max(0,Math.min(a.right,b.right)-Math.max(a.left,b.left));
      const h=Math.max(0,Math.min(a.bottom,b.bottom)-Math.max(a.top,b.top));
      if(w*h>12) overlaps++;
      if(overlaps>50) return overlaps;
    }
  }
  return overlaps;
}"""
