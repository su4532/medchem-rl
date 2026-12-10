import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from leakage_ablations.assay_recall import prepare, read_predictions, score, sha256


class AssayRecallTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def write_panel(self, offset, reverse=False):
        nodes = [
            {"id": str(i), "measurement": {"relation": "=", "p_activity": i + offset}}
            for i in range(20)
        ]
        if reverse:
            nodes.reverse()
        blob = gzip.compress(json.dumps({"environment_id": "v", "nodes": nodes}).encode())
        (self.root / "v.json.gz").write_bytes(blob)
        manifest = {"environments": [{
            "environment_id": "v", "provenance_group": "g",
            "file": "v.json.gz", "sha256": sha256(blob),
        }]}
        (self.root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    def test_matched_sampling_depends_on_ids_and_seed(self):
        self.write_panel(0)
        first = prepare(self.root, seed=5)
        self.assertEqual(first, prepare(self.root, seed=5))
        self.write_panel(100, reverse=True)
        changed = prepare(self.root, seed=5)
        self.assertEqual(len(first["records"]), 10)
        self.assertEqual(
            [row["node_id"] for row in first["records"].values()],
            [row["node_id"] for row in changed["records"].values()],
        )
        self.assertNotEqual(first["panel_sha256"], changed["panel_sha256"])

    def test_modified_panel_blob_fails_hash_check(self):
        self.write_panel(0)
        (self.root / "v.json.gz").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            prepare(self.root, seed=5)

    def test_macro_scoring_censoring_and_response_statuses(self):
        def row(view, **measurement):
            return dict(view_id=view, provenance_group="g", measurement=measurement)

        sample = {"records": {
            "a": row("v1", relation="=", p_activity=5),
            "b": row("v1", relation="=", p_activity=5),
            "c": row("v2", relation="=", p_activity=5),
            "d": row("v2", relation="<", p_activity_upper=7, p_activity_upper_strict=True),
            "e": row("v2", relation="<=", p_activity_upper=7),
            "f": row("v2", relation="=", p_activity=5),
            "g": row("v2", relation="=", p_activity=5),
        }}
        result = score(sample, dict(a=6, b=8, c=9, d=7, e=7, f=True))
        self.assertEqual(result["exact_view_macro_mae"], 3)
        self.assertEqual(result["exact_scored"], 3)
        self.assertEqual(result["censored_scored"], 2)
        self.assertEqual(result["censored_compatible_count"], 1)
        self.assertEqual(result["status_counts"], dict(scored=5, invalid=1, missing=1))
        self.assertNotIn("absolute_error", result["rows"][3])
        self.assertNotIn("measurement", result["rows"][0])

    def test_duplicate_predictions_rejected(self):
        path = self.root / "predictions.json"
        path.write_text('{"a":5,"a":6}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Duplicate keys"):
            read_predictions(path)
