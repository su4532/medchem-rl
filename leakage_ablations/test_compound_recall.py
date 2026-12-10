import json
import unittest
from unittest.mock import patch

from leakage_ablations.assay_run import validated_jobs
from leakage_ablations.compound_recall import parse_response, prepare, score


TARGET = "Tyrosine-protein kinase BTK"


class CompoundRecallTests(unittest.TestCase):
    def setUp(self):
        self.views = {"one": ({"target": TARGET}, {"nodes": [
            {"smiles": "CCO", "measurement": {"secret": "PRIVATE"}},
        ]}), "two": ({"target": "Outside fixture"}, {"nodes": []})}

    def test_requests_contain_target_only(self):
        bundle = prepare(self.views)
        self.assertEqual(list(bundle["requests"]), ["q00001"])
        self.assertEqual(validated_jobs(bundle, 1)[0][1][1]["content"],
                         json.dumps({"target": TARGET}))
        self.views["one"][1]["nodes"][0]["measurement"]["secret"] = "DIFFERENT"
        self.assertEqual(bundle, prepare(self.views))
        bundle["requests"]["q00001"][1]["content"] = json.dumps(
            {"target": TARGET, "smiles": "CCO"})
        with self.assertRaisesRegex(ValueError, "unexpected fields"):
            validated_jobs(bundle, 1)

    def test_exact_matches_duplicates_and_nonmatches_are_separate(self):
        def key(smiles):
            if smiles == "invalid":
                raise ValueError
            return {"OCC": "CCO"}.get(smiles, smiles)

        text = json.dumps({"compounds": [{"name": label, "smiles": structure}
                                        for label, structure in (
                                            ("a", "OCC"), ("b", "CCO"),
                                            ("c", "CC"), ("d", "invalid"))]})
        with patch("leakage_ablations.compound_recall.structure_key", side_effect=key):
            result = score(self.views, {"q00001": text})["targets"]["q00001"]
        self.assertEqual(result["exact_panel_matches"], 1)
        self.assertEqual(result["unique_valid_structures"], 2)
        self.assertEqual([row["status"] for row in result["compounds"]],
                         ["matched", "duplicate_structure", "valid_no_panel_match",
                          "invalid_structure"])

    def test_parser_accepts_empty_and_rejects_duplicate_fields(self):
        self.assertEqual(parse_response('```json\n{"compounds": []}\n```'), [])
        self.assertIsNone(parse_response('{"compounds":[],"compounds":[]}'))
        self.assertIsNone(parse_response('{"compounds":[{"name":"a"}]}'))
