"""Regression tests for Figure 5 prompt isolation and verified counting."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from leakage_ablations.assay_run import run, validated_jobs
from leakage_ablations.figure5_requests import audit, parse_response, prepare, target_of
from leakage_ablations.report_figure5 import MODELS, collect, compare


class Figure5Tests(unittest.TestCase):
    def test_all_requests_are_target_only_even_before_smoke(self):
        bundle = prepare()
        self.assertEqual(list(audit(bundle).values()), [3] * 5)
        self.assertEqual(len(validated_jobs(bundle, 15)), 15)
        self.assertTrue(all(set(json.loads(messages[1]["content"])) == {"target"}
                            for messages in bundle["requests"].values()))
        bundle["requests"]["q00015"][1]["content"] = '{"target":"changed"}'
        with self.assertRaises(ValueError):
            validated_jobs(bundle, 1)

    def test_valid_empty_and_null_structures(self):
        self.assertEqual(parse_response('{"compounds":[]}'), [])
        self.assertEqual(parse_response('{\"compounds\":[{\"name\":\"fixture\",\"smiles\":null}]}')[0]["name"],
                         "fixture")
        self.assertIsNone(parse_response('{"compounds": [], "compounds": []}'))

    def test_resumed_batch_and_source_supported_union(self):
        bundle = prepare()
        target = target_of(bundle["requests"]["q00001"])
        evidence = {
            "target": target, "identity": "Fixture", "aliases": ["fixture", "another name"],
            "endpoint": "Ki", "unit": "uM", "value": 0.1, "relation": "=",
            "source": "https://example.test/evidence", "assay_context": "Mock context",
        }
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for provider, model in MODELS.items():
                sent = []

                def send(wire, _):
                    sent.append(wire)
                    names = ["fixture", "another name", "unresolved"] if target_of(wire["messages"]) == target else []
                    return {"text": json.dumps({"compounds": [{"name": name, "smiles": None} for name in names]})}

                connector = SimpleNamespace(
                    prepare=lambda messages: ({"model": model, "messages": messages}, None), send=send)
                run(bundle, connector, root / provider, 1)
                self.assertEqual(len(run(bundle, connector, root / provider, 15)), 15)
                self.assertEqual(len(sent), 15)
            calls = collect(root)
        report = compare(calls, {"supported": [evidence]})
        for model in MODELS:
            record = report["results"][model][target]
            self.assertEqual(record["supported_union"], 1)
            self.assertEqual([call["supported"] for call in record["calls"]], [1, 1, 1])
            self.assertEqual(record["unresolved_names"], ["unresolved"])
        for invalid in ({"value": 0.101}, {"relation": ">"}):
            with self.assertRaises(ValueError):
                compare(calls, {"supported": [{**evidence, **invalid}]})
