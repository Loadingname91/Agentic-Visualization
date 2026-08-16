from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from vis_agent.inspect import inspect_dataset
from vis_agent.pipeline import generate_report
from vis_agent.task import parse_task
from vis_agent.understand import understand_data


class PipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        os.environ["VIS_AGENT_DISABLE_LLM"] = "1"

    def test_all_files_are_loaded_and_relationship_is_inferred(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "data"
            data.mkdir()
            pd.DataFrame(
                [
                    {"event_id": 1, "person_id": "P1", "year": 2022, "value": 10},
                    {"event_id": 2, "person_id": "P2", "year": 2023, "value": 15},
                    {"event_id": 3, "person_id": "P1", "year": 2024, "value": 25},
                ]
            ).to_csv(data / "events.csv", index=False)
            pd.DataFrame(
                [
                    {"person_id": "P1", "group": "A"},
                    {"person_id": "P2", "group": "B"},
                ]
            ).to_csv(data / "people.csv", index=False)
            (root / "task.md").write_text("---\nid: t\ntitle: Events over time\n---\nShow change and top groups.")

            bundle = inspect_dataset(data)
            profile = understand_data(bundle, parse_task(root / "task.md"))

            self.assertEqual(len(bundle.tables), 2)
            self.assertTrue(profile.relationships)
            events = next(table for table in profile.tables.values() if "year" in table.fields)
            self.assertEqual(events.fields["year"].semantic_type, "temporal")
            self.assertEqual(events.fields["year"].unit, "year")

    def test_graph_json_is_normalized(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "data"
            data.mkdir()
            (data / "graph.json").write_text(
                json.dumps(
                    {
                        "nodes": [{"id": "A"}, {"id": "B"}, {"id": "C"}],
                        "links": [
                            {"source": "A", "target": "B"},
                            {"source": "A", "target": "C"},
                        ],
                    }
                )
            )
            bundle = inspect_dataset(data)
            self.assertEqual(len(bundle.graphs), 1)
            self.assertGreaterEqual(len(bundle.tables), 2)


    def test_graph_pipeline_executes_and_renders(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "data"
            data.mkdir()
            (root / "task.md").write_text(
                "---\nid: graph\ntitle: Network hubs\n---\nShow the most connected nodes and network structure.",
                encoding="utf-8",
            )
            (data / "network.json").write_text(
                json.dumps(
                    {
                        "nodes": [{"id": "A"}, {"id": "B"}, {"id": "C"}, {"id": "D"}],
                        "links": [
                            {"source": "A", "target": "B"},
                            {"source": "A", "target": "C"},
                            {"source": "A", "target": "D"},
                            {"source": "B", "target": "C"},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            result = generate_report(root)
            report = json.loads((root / "source" / "report_spec.json").read_text())
            self.assertIn("question-grounded-evidence-first-hybrid", result["notes"])
            self.assertTrue(any(item["op"] == "graph_degree" for item in report["analysis_plan"]))
            self.assertTrue(any(item["kind"] == "graph_hub" for item in report["facts"]))
            self.assertTrue((root / "dist" / "index.html").exists())

    def test_full_generation_emits_grounded_offline_artifact(self) -> None:
        project_root = Path(__file__).resolve().parents[1]
        workdir = project_root / "demo_workdir"
        result = generate_report(workdir)
        html = (workdir / "dist" / "index.html").read_text(encoding="utf-8")
        ledger = json.loads((workdir / "source" / "07_fact_ledger.json").read_text())

        self.assertIn("question-grounded-evidence-first-hybrid", result["notes"])
        self.assertIn('id="fact-ledger"', html)
        self.assertIn('id="question-bank"', html)
        self.assertNotRegex(html, r'<(?:script|img|link)[^>]+(?:src|href)=["\']https?://')
        self.assertTrue(ledger["facts"])
        self.assertTrue((workdir / "source" / "10_audit_history.json").exists())


if __name__ == "__main__":
    unittest.main()
