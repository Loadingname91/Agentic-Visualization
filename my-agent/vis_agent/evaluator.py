from __future__ import annotations

import re
from urllib.request import urlopen
from pathlib import Path
from typing import Any

try:
    from playwright.sync_api import sync_playwright
except Exception:  # pragma: no cover
    sync_playwright = None

from .models import TaskSpec


INSIGHT_TERMS = re.compile(
    r"\b(peak|highest|lowest|increase|decrease|change|growth|decline|share|concentrat|outlier|exception|correlat|relationship|hub|component|dominant|leads?|gap|trend)\b",
    re.I,
)
METHODOLOGY_TERMS = re.compile(r"\b(method|methodology|scope|aggregation|exclusion|missing|source|provenance|calculation|evidence)\b", re.I)
TAKEAWAY_TERMS = re.compile(r"\b(what this means|takeaway|implication|conclusion|summary|key finding)\b", re.I)


def evaluate_artifact(
    artifact_url: str,
    task: TaskSpec,
    *,
    screenshot_dir: Path | None = None,
) -> dict[str, Any]:
    if sync_playwright is None:
        return _fallback("Playwright package unavailable")

    console_errors: list[str] = []
    page_errors: list[str] = []
    failed_requests: list[str] = []
    screenshots: list[str] = []
    try:
        with sync_playwright() as playwright:
            browser = _launch_browser(playwright)
            page = browser.new_page(viewport={"width": 1440, "height": 980})
            page.on("console", lambda message: console_errors.append(message.text) if message.type == "error" else None)
            page.on("pageerror", lambda error: page_errors.append(str(error)))
            page.on("requestfailed", lambda request: failed_requests.append(request.url))
            navigation_mode = "browser-url"
            try:
                page.goto(artifact_url, wait_until="domcontentloaded", timeout=45_000)
            except Exception:
                with urlopen(artifact_url, timeout=30) as response:
                    rendered_html = response.read().decode("utf-8", errors="replace")
                page.set_content(rendered_html, wait_until="domcontentloaded", timeout=45_000)
                navigation_mode = "url-fetch-set-content"
            page.wait_for_timeout(1_000)

            desktop = _inspect_page(page)
            interactions = _exercise_controls(page)
            if screenshot_dir:
                screenshot_dir.mkdir(parents=True, exist_ok=True)
                desktop_path = screenshot_dir / "evaluation-desktop.png"
                page.screenshot(path=str(desktop_path), full_page=True)
                screenshots.append(str(desktop_path))

            page.set_viewport_size({"width": 390, "height": 844})
            page.wait_for_timeout(350)
            mobile = _inspect_page(page)
            if screenshot_dir:
                mobile_path = screenshot_dir / "evaluation-mobile.png"
                page.screenshot(path=str(mobile_path), full_page=True)
                screenshots.append(str(mobile_path))
            browser.close()
    except Exception as exc:
        return _fallback(str(exc))

    metrics = {
        "desktop": desktop,
        "mobile": mobile,
        "console_errors": console_errors[:10],
        "page_errors": page_errors[:10],
        "failed_requests": failed_requests[:10],
        "interactions": interactions,
    }
    criteria = _score(metrics)
    overall = sum(item["score"] for item in criteria) * 4
    summary = _summary(criteria, metrics)
    return {
        "score": overall,
        "max_score": 100,
        "summary": summary,
        "criteria": criteria,
        "browser": metrics,
        "artifacts": {"screenshots": screenshots},
        "metadata": {
            "evaluator": "artifact-agnostic-playwright-v2",
            "task_title": task.title,
            "raw_dataset_accessed": False,
            "navigation_mode": navigation_mode,
        },
    }


def _inspect_page(page) -> dict[str, Any]:
    return page.evaluate(
        r"""() => {
          const visible = el => {
            const s=getComputedStyle(el),r=el.getBoundingClientRect();
            return s.display!=='none'&&s.visibility!=='hidden'&&r.width>2&&r.height>2;
          };
          const text=document.body?.innerText||'';
          const primary=[...document.querySelectorAll('.js-plotly-plot,.plotly-graph-div,figure,canvas,[role="img"]')].filter(visible);
          const looseSvgs=[...document.querySelectorAll('svg')].filter(el=>el.id!=='js-plotly-tester'&&visible(el)&&!el.closest('.js-plotly-plot,.plotly-graph-div,figure,[role="img"]'));
          const charts=[...primary,...looseSvgs];
          const tables=[...document.querySelectorAll('table')].filter(visible);
          const controls=[...document.querySelectorAll('button,select,input,[role="button"],[role="slider"]')].filter(visible);
          const directLabels=[...document.querySelectorAll('.value-label,.textpoint,.bartext,.pointtext,svg text')].filter(visible);
          const headings=[...document.querySelectorAll('h1,h2,h3')].filter(visible).map(el=>el.innerText.trim()).filter(Boolean);
          return {
            title: document.title,
            body_chars: text.length,
            visible_numbers: (text.match(/[-+]?\d[\d,.]*(?:\.\d+)?(?:%|[kKmMbB])?/g)||[]).length,
            chart_count: charts.length,
            svg_count: [...document.querySelectorAll('svg')].filter(visible).length,
            canvas_count: [...document.querySelectorAll('canvas')].filter(visible).length,
            table_count: tables.length,
            control_count: controls.length,
            direct_label_count: directLabels.length,
            heading_count: headings.length,
            headings: headings.slice(0,20),
            paragraph_count: [...document.querySelectorAll('p')].filter(visible).length,
            details_count: [...document.querySelectorAll('details')].filter(visible).length,
            methodology_hits: (text.match(/method|methodology|scope|aggregation|exclusion|provenance|calculation|evidence/gi)||[]).length,
            insight_hits: (text.match(/peak|highest|lowest|increase|decrease|change|growth|decline|share|outlier|exception|correlation|hub|component|dominant|lead|trend/gi)||[]).length,
            takeaway_hits: (text.match(/what this means|takeaway|implication|conclusion|key finding/gi)||[]).length,
            fact_ledger: Boolean(document.querySelector('#fact-ledger,[data-fact-id],.fact-ledger')),
            question_section: Boolean(document.querySelector('#question-bank,[data-question-id],.question-card')) || /question/i.test(text),
            overflow_px: Math.max(0,document.documentElement.scrollWidth-window.innerWidth),
            zero_sized_charts: charts.filter(el=>{const r=el.getBoundingClientRect();return r.width<10||r.height<10;}).length,
            body_text_sample: text.slice(0,900)
          };
        }"""
    )


def _exercise_controls(page) -> dict[str, Any]:
    controls = page.locator("select, input[type=range], input[type=checkbox], button:not(.modebar-btn)").all()
    tested = 0
    changed = 0
    evidence: list[str] = []
    for locator in controls[:8]:
        try:
            if not locator.is_visible() or not locator.is_enabled():
                continue
            if locator.evaluate("el => Boolean(el.closest('.modebar'))"):
                continue
            tag = locator.evaluate("el => el.tagName.toLowerCase()")
            input_type = locator.get_attribute("type") or ""
            label = (locator.get_attribute("aria-label") or locator.inner_text() or locator.get_attribute("id") or tag).strip()[:70]
            before = _dom_signature(page)
            if tag == "select":
                count = locator.locator("option").count()
                if count < 2:
                    continue
                current = locator.input_value()
                first = locator.locator("option").nth(0).get_attribute("value")
                locator.select_option(index=1 if current == first else 0)
            elif tag == "input" and input_type == "range":
                minimum = float(locator.get_attribute("min") or 0)
                maximum = float(locator.get_attribute("max") or 100)
                locator.fill(str(minimum + (maximum - minimum) * 0.63))
                locator.dispatch_event("input")
                locator.dispatch_event("change")
            elif tag == "input" and input_type == "checkbox":
                locator.click()
            elif tag == "button":
                text = (locator.inner_text() or "").lower()
                if any(term in text for term in ("download", "delete", "submit", "upload")):
                    continue
                locator.click()
            else:
                continue
            tested += 1
            page.wait_for_timeout(250)
            after = _dom_signature(page)
            if before != after:
                changed += 1
                evidence.append(f"{_one_line(label)}: changed rendered state")
            else:
                evidence.append(f"{_one_line(label)}: no observable state change")
        except Exception as exc:
            evidence.append(f"control test failed: {_one_line(exc, limit=100)}")
    return {
        "tested": tested,
        "changed": changed,
        "success_rate": changed / tested if tested else None,
        "evidence": evidence[:8],
    }


def _one_line(value: Any, *, limit: int = 60) -> str:
    """Collapse control labels and Playwright stack traces into one short line."""
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    return text[: limit - 1] + "…" if len(text) > limit else text


def _dom_signature(page) -> str:
    return str(page.evaluate(
        """() => {
          const text=(document.body?.innerText||'').length;
          const paths=[...document.querySelectorAll('svg path')].slice(0,80).map(p=>p.getAttribute('d')||'').join('|');
          const status=[...document.querySelectorAll('[aria-live],.status')].map(el=>el.innerText).join('|');
          const selected=[...document.querySelectorAll('select')].map(el=>el.value).join('|');
          let h=2166136261; const s=`${text}|${paths}|${status}|${selected}|${document.body.scrollHeight}`;
          for(let i=0;i<s.length;i++){h^=s.charCodeAt(i);h=Math.imul(h,16777619);} return String(h>>>0);
        }"""
    ))


def _score(metrics: dict[str, Any]) -> list[dict[str, Any]]:
    desktop, mobile = metrics["desktop"], metrics["mobile"]
    interactions = metrics["interactions"]
    errors = len(metrics["console_errors"]) + len(metrics["page_errors"])

    fidelity = 1
    fidelity_evidence = []
    if desktop["chart_count"] and desktop["visible_numbers"] >= 5:
        fidelity = 3
        fidelity_evidence.append(f"{desktop['chart_count']} visible chart-like elements and {desktop['visible_numbers']} visible numbers")
    if fidelity >= 3 and desktop["direct_label_count"] >= 4 and desktop["methodology_hits"] >= 2:
        fidelity = 4
        fidelity_evidence.append("direct labels and methodology/scope language are visible")
    if fidelity >= 4 and desktop["fact_ledger"] and desktop["table_count"] >= 1 and errors == 0:
        fidelity = 5
        fidelity_evidence.append("machine/DOM fact provenance and evidence tables are present")
    if errors:
        fidelity = min(fidelity, 3)
        fidelity_evidence.append(f"{errors} browser error(s)")

    insight = 1
    insight_evidence = []
    hits = desktop["insight_hits"]
    if hits >= 2:
        insight = 3
    if hits >= 6 and desktop["chart_count"] >= 2:
        insight = 4
    if hits >= 10 and desktop["takeaway_hits"] and desktop["question_section"] and desktop["chart_count"] >= 3:
        insight = 5
    insight_evidence.append(f"{hits} finding-oriented terms across {desktop['chart_count']} chart-like elements")

    narrative = 1
    narrative_evidence = []
    if desktop["heading_count"] >= 3 and desktop["paragraph_count"] >= 3:
        narrative = 3
    if narrative >= 3 and desktop["takeaway_hits"] and desktop["methodology_hits"]:
        narrative = 4
    if narrative >= 4 and desktop["question_section"] and desktop["heading_count"] >= 6:
        narrative = 5
    narrative_evidence.append(f"{desktop['heading_count']} headings; takeaway hits={desktop['takeaway_hits']}; methodology hits={desktop['methodology_hits']}")

    craft = 1
    craft_evidence = []
    if desktop["chart_count"] and desktop["zero_sized_charts"] == 0:
        craft = 3
    if craft >= 3 and desktop["overflow_px"] <= 3 and mobile["overflow_px"] <= 3 and desktop["direct_label_count"] >= 4:
        craft = 4
    if craft >= 4 and mobile["zero_sized_charts"] == 0 and desktop["chart_count"] >= 3 and desktop["methodology_hits"]:
        craft = 5
    if desktop["overflow_px"] > 3 or mobile["overflow_px"] > 3:
        craft = min(craft, 2)
    craft_evidence.append(f"desktop overflow={desktop['overflow_px']}px; mobile overflow={mobile['overflow_px']}px; direct labels={desktop['direct_label_count']}")

    functionality = 1
    functionality_evidence = []
    if errors == 0 and desktop["chart_count"]:
        functionality = 2
    if interactions["tested"] and interactions["changed"]:
        functionality = 3
    if interactions["tested"] >= 2 and (interactions["success_rate"] or 0) >= 0.75 and errors == 0:
        functionality = 4
    if interactions["tested"] >= 3 and (interactions["success_rate"] or 0) >= 0.9 and errors == 0 and mobile["overflow_px"] <= 3:
        functionality = 5
    functionality_evidence.extend(interactions["evidence"][:3])
    if not functionality_evidence:
        functionality_evidence.append(f"tested {interactions['tested']} controls; browser errors={errors}")

    return [
        _criterion("data_fidelity", fidelity, "Rendered values, labels, scope, and provenance", fidelity_evidence),
        _criterion("insightfulness", insight, "Trends, comparisons, exceptions, and implications", insight_evidence),
        _criterion("narrative_coherence", narrative, "Clear progression from context to evidence and takeaway", narrative_evidence),
        _criterion("visual_craft", craft, "Readable, responsive, well-labeled visual presentation", craft_evidence),
        _criterion("functionality", functionality, "Controls and interactions tested in the browser", functionality_evidence),
    ]


def _criterion(identifier: str, score: int, anchor: str, evidence: list[str]) -> dict[str, Any]:
    return {
        "id": identifier,
        "score": int(max(1, min(score, 5))),
        "max_score": 5,
        "anchor": anchor,
        "evidence": evidence or ["No strong observable evidence."],
    }


def _summary(criteria: list[dict[str, Any]], metrics: dict[str, Any]) -> str:
    strongest = max(criteria, key=lambda item: item["score"])
    weakest = min(criteria, key=lambda item: item["score"])
    tested = metrics["interactions"]["tested"]
    tail = f"The evaluator inspected desktop and mobile rendering and exercised {tested} controls."
    if strongest["score"] == weakest["score"]:
        return f"All five dimensions scored {strongest['score']}/5 on observable evidence. {tail}"
    return (
        f"Strongest observable dimension: {strongest['id']} ({strongest['score']}/5). "
        f"Primary improvement area: {weakest['id']} ({weakest['score']}/5). "
        f"{tail}"
    )


def _launch_browser(playwright):
    try:
        return playwright.chromium.launch(headless=True)
    except Exception:
        for executable in ("/usr/bin/chromium", "/usr/bin/google-chrome", "/usr/bin/chromium-browser"):
            if Path(executable).exists():
                return playwright.chromium.launch(headless=True, executable_path=executable, args=["--no-sandbox"])
        raise


def _fallback(reason: str) -> dict[str, Any]:
    criteria = [
        _criterion(identifier, 1, "Browser evidence unavailable", [reason])
        for identifier in ("data_fidelity", "insightfulness", "narrative_coherence", "visual_craft", "functionality")
    ]
    return {
        "score": 20,
        "max_score": 100,
        "summary": f"Evaluation could not inspect the artifact reliably: {reason}",
        "criteria": criteria,
        "browser": {"error": reason},
        "artifacts": {},
        "metadata": {"evaluator": "artifact-agnostic-playwright-v2", "raw_dataset_accessed": False},
    }
