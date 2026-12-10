import gzip
import json
import unittest

from leakage_ablations.offline_experiments import figure7
from leakage_ablations.restore_figure7_panel import compact


class RestoredPanelTests(unittest.TestCase):
    def test_compact_keeps_graph_and_assays_without_structures(self):
        data = {
            "nodes": [
                {"id": "start", "smiles": "CCO", "measurement": {"relation": "=", "p_activity": 5.0}},
                {"id": "elite", "smiles": "CC", "measurement": {"relation": "=", "p_activity": 9.0}},
                {"id": "censored", "smiles": "C", "measurement": {
                    "relation": "<", "p_activity_upper": 4.0, "p_activity_upper_strict": True}},
            ],
            "edges": [{"source": "start", "target": "elite", "irrelevant": "private"}],
        }
        row, blob = compact({
            "environment_id": "fixture", "provenance_group": "g", "nodes": 3,
            "path": "/snapshot/bindingdb_campaigns/environments/fixture.json", "sha256": "fixture-sha",
        }, json.dumps(data).encode())
        saved = json.loads(gzip.decompress(blob))
        self.assertEqual(row["start_id"], "start")
        self.assertEqual(row["exact_count"], 2)
        self.assertEqual(saved["edges"], [{"source": "start", "target": "elite"}])
        self.assertNotIn("smiles", saved["nodes"][0])
        self.assertTrue(saved["nodes"][2]["measurement"]["p_activity_upper_strict"])

    def test_paper_budget_includes_start_and_stays_separate_from_legacy_budget(self):
        data = {"nodes": [{"id": str(i), "measurement": {"relation": "=", "p_activity": i / 10}}
                          for i in range(20)], "edges": [
            {"source": str(i), "target": str(i + 1)} for i in range(19)
        ]}
        views = {"fixture": ({"start_id": "0", "total_budget": 2, "provenance_group": "g"}, data)}
        result = figure7(views, 42, 1, budget_percent=10)
        self.assertEqual(result["budget_percent"], 10)
        self.assertTrue(all(row["assays_used"] == 2 for row in result["rows"]))
        with self.assertRaisesRegex(ValueError, "Unexpected frozen assay budget"):
            figure7(views, 42, 1)
