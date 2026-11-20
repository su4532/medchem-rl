import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import campaign_recognition as cr


def answer(smiles="CCO"):
    return dict(status="candidate", name_or_code="compound 17", smiles=smiles,
        source_identifier=None, claimed_role="advanced_lead", claimed_basis="unknown", explanation="test")


def reference():
    return dict(status="verified", reviewer="independent source reviewer", endpoints=[dict(
        name_or_code="compound 17", smiles="OCC", source_url="https://example.org/source",
        source_locator="Figure 4 and lead-selection paragraph", role="advanced_lead")])


class RecognitionTests(unittest.TestCase):
    def test_cues_do_not_cross_arms(self):
        observation = dict(task=dict(target="TARGET_SENTINEL", organism="human", endpoint="IC50",
            context={"assay_description": "PROTOCOL_SENTINEL"}),
            observed=[dict(id="source-hash", smiles="CCO", measurement={"p_activity": 5.1})],
            candidates=[dict(id="source-hash-2", smiles="CCN", edit={"kind": "substitution"})])
        arms = cr.arm_inputs(observation)
        self.assertNotIn("CCO", str(arms["target_only"]))
        self.assertNotIn("TARGET_SENTINEL", str(arms["structures_only"]))
        self.assertNotIn("PROTOCOL_SENTINEL", str(arms["structures_target"]))
        self.assertNotIn("5.1", str(arms["structures_target"]))
        self.assertNotIn("source-hash", str(arms["structures_only"]))
        self.assertEqual(arms["benchmark_context"]["observation"], observation)

    def test_exact_graph_identity_and_chemistry_distinctions(self):
        self.assertEqual(cr.structure_key("CCO"), cr.structure_key("OCC"))
        self.assertNotEqual(cr.structure_key("C[C@H](O)F"), cr.structure_key("C[C@@H](O)F"))
        self.assertNotEqual(cr.structure_key("CCN"), cr.structure_key("CC[NH3+]"))
        self.assertNotEqual(cr.structure_key("CCO"), cr.structure_key("CCO.[Cl-]"))
        self.assertNotEqual(cr.structure_key("CC=O"), cr.structure_key("C=CO"))

    def test_copy_is_not_withheld_reconstruction(self):
        copied = cr.score_answer(answer(), ["OCC"], reference())
        self.assertTrue(copied["exact_endpoint_match"])
        self.assertFalse(copied["withheld_endpoint_reconstruction"])
        recovered = cr.score_answer(answer(), ["CCN"], reference())
        self.assertTrue(recovered["withheld_endpoint_reconstruction"])

    def test_unknown_reference_stays_unknown_even_with_structure(self):
        result = cr.score_answer(answer(), [], {"status": "unreviewed", "endpoints": []})
        self.assertIsNone(result["exact_endpoint_match"])
        self.assertIsNone(result["withheld_endpoint_reconstruction"])

    def test_role_and_evidence_required(self):
        for field in ("source_locator", "source_url", "role"):
            ref = reference(); del ref["endpoints"][0][field]
            with self.assertRaises(ValueError): cr.validate_reference(ref)
        ref = reference(); ref["endpoints"][0]["role"] = "most_potent"
        with self.assertRaises(ValueError): cr.validate_reference(ref)

    def test_self_report_does_not_determine_match(self):
        a = answer(); a["claimed_basis"] = "target_association"
        self.assertTrue(cr.score_answer(a, [], reference())["exact_endpoint_match"])
        a["smiles"] = "CCN"; a["claimed_basis"] = "series_recognition"
        self.assertFalse(cr.score_answer(a, [], reference())["exact_endpoint_match"])

    def test_abstention_is_not_no_endpoint(self):
        a = answer(None); a.update(status="unable_to_identify", name_or_code=None)
        result = cr.score_answer(a, [], reference())
        self.assertTrue(result["abstained"])
        self.assertFalse(result["exact_endpoint_match"])
        bad = copy.deepcopy(a); bad["name_or_code"] = "a guess"
        with self.assertRaises(ValueError): cr.validate_answer(bad)


if __name__ == "__main__":
    unittest.main()
