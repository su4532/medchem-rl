import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from leakage_ablations.assay_recall import prepare, sha256
from leakage_ablations.assay_requests import capture, parse_answer, prepare_requests


class AssayRequestTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def sample(self, p_activity):
        target = "Tyrosine-protein kinase BTK"
        manifest = {"environments": []}
        for view, view_target in (("one", target), ("two", "Out-of-scope fixture")):
            data = {
                "environment_id": view,
                "nodes": [{"id": "private-node", "smiles": "CCO", "measurement": {
                    "p_activity": p_activity, "relation": "=", "secret": "PRIVATE",
                }}],
            }
            blob = gzip.compress(json.dumps(data).encode())
            path = self.root / f"{view}.json.gz"
            path.write_bytes(blob)
            manifest["environments"].append({
                "environment_id": view, "target": view_target, "provenance_group": "private-group",
                "file": path.name, "sha256": sha256(blob), "public_context": {
                    "program_goal": f"Improve measured IC50 potency for {view_target}.",
                    "assay_description": "PRIVATE",
                },
            })
        (self.root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        return prepare(self.root, seed=42, per_view=1)

    def test_requests_are_allowlisted_and_independent_of_labels(self):
        first = prepare_requests(self.root, self.sample(8))["requests"]
        second = prepare_requests(self.root, self.sample(12))["requests"]
        self.assertEqual(first, second)
        self.assertEqual(list(first), ["q00001"])
        self.assertEqual(json.loads(first["q00001"][1]["content"]), {
            "target": "Tyrosine-protein kinase BTK", "endpoint": "IC50", "smiles": "CCO",
        })
        self.assertNotIn("PRIVATE", json.dumps(first))
        self.assertNotIn("private-node", json.dumps(first))

    def test_capture_preserves_text_and_limits_denominator_to_requested_ids(self):
        sample = self.sample(8)
        requests = prepare_requests(self.root, sample)
        text = '  {"p_activity": 7.5}  '
        result = capture(requests, {"q00001": text}, sample)
        self.assertEqual(result["raw_responses"], {"q00001": text})
        self.assertEqual(result["scores"]["sample_count"], 1)
        self.assertEqual(result["scores"]["exact_view_macro_mae"], 0.5)
        self.assertEqual(capture(requests, {}, sample)["scores"]["status_counts"], {"missing": 1})
        with self.assertRaisesRegex(ValueError, "different sample"):
            capture(requests, {}, self.sample(6))

    def test_malformed_responses_are_invalid(self):
        for text in ('[["p_activity", 6]]', '{"p_activity":true}', '{"p_activity":NaN}',
                     '{"p_activity":6,"p_activity":7}', '{"p_activity":6,"unit":"M"}',
                     'Guess: 6', '{}'):
            with self.subTest(text=text):
                self.assertIsNone(parse_answer(text))

    def test_single_optional_markdown_fence(self):
        sample = self.sample(8)
        requests = prepare_requests(self.root, sample)
        text = '```json\n{"p_activity": 8.5}\n```'
        result = capture(requests, {"q00001": text}, sample)
        self.assertEqual(result["predictions"], {"q00001": 8.5})
        self.assertEqual(result["response_formats"], {"q00001": "fenced_json"})
        self.assertEqual(result["raw_responses"], {"q00001": text})
        self.assertIsNone(parse_answer("Here's my answer:\n" + text))
        self.assertIsNone(parse_answer(text + "\n" + text))
