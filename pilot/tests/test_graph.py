"""Chemically meaningful acceptance/rejection checks for the edit definition."""
import copy
import json
import unittest

from medchem_env.graph import build_graph, validate_reconstructions


def pair(a, b, **kwargs):
    return build_graph([{"id": "a", "smiles": a}, {"id": "b", "smiles": b}], **kwargs)


class TestChemicalEdits(unittest.TestCase):
    def assert_edge(self, a, b, kind="single_substituent_replacement", **kwargs):
        result = pair(a, b, **kwargs)
        self.assertEqual(len(result["edges"]), 1, result["diagnostics"])
        self.assertEqual(result["edges"][0]["edit"]["kind"], kind)
        self.assertTrue(validate_reconstructions(result)["passed"])
        json.dumps(result)
        return result

    def assert_no_edge(self, a, b, **kwargs):
        result = pair(a, b, **kwargs)
        self.assertEqual(len(result["nodes"]), 2)
        self.assertEqual(result["edges"], [])
        return result

    def test_hydrogen_to_methyl(self):
        result = self.assert_edge("c1ccccc1", "Cc1ccccc1")
        self.assertTrue(result["edges"][0]["edit"]["involves_hydrogen"])
        self.assertTrue(any(min(w["source_variable_heavy_atoms"], w["target_variable_heavy_atoms"]) == 0
                            for w in result["edges"][0]["edit"]["witnesses"]))

    def test_one_position_halogen_replacement(self):
        self.assert_edge("Fc1ccc(C(=O)NCC)cc1", "Clc1ccc(C(=O)NCC)cc1")

    def test_intermediate_presence_does_not_change_edge(self):
        a, b, c = "Cc1ccccc1", "CCc1ccccc1", "CCCc1ccccc1"
        two = pair(a, c)
        three = build_graph([{"id": "a", "smiles": a}, {"id": "b", "smiles": b}, {"id": "c", "smiles": c}])
        endpoints = {two["source_id_to_node"]["a"], two["source_id_to_node"]["b"]}
        self.assertTrue(any({e["source"], e["target"]} == endpoints for e in three["edges"]))

    def test_two_remote_sites_rejected(self):
        self.assert_no_edge("Fc1ccc(-c2ccc(Cl)cc2)cc1", "Brc1ccc(-c2ccc(I)cc2)cc1")

    def test_core_fraction_applies_to_both_endpoints(self):
        self.assert_edge("c1ccccc1", "CCCc1ccccc1")  # 6 / 9 is exactly two thirds.
        self.assert_no_edge("c1ccccc1", "CCCCc1ccccc1")

    def test_eight_heavy_atom_variable_limit(self):
        parent = "c1ccc(-c2ccc(-c3ccccc3)cc2)cc1"
        eight = "C1CCCCCCC1c1ccc(-c2ccc(-c3ccccc3)cc2)cc1"
        nine = "C1CCCCCCCC1c1ccc(-c2ccc(-c3ccccc3)cc2)cc1"
        self.assert_edge(parent, eight)
        self.assert_no_edge(parent, nine)
        self.assert_edge(parent, nine, max_variable_heavy_atoms=9)

    def test_remote_stereo_preserved(self):
        self.assert_edge("C[C@H](O)c1ccc(F)cc1", "C[C@H](O)c1ccc(Cl)cc1")
        self.assert_no_edge("C[C@H](O)c1ccc(F)cc1", "C[C@@H](O)c1ccc(Cl)cc1")

    def test_unspecified_not_equated_to_resolved(self):
        self.assert_no_edge("CC(O)c1ccc(F)cc1", "C[C@H](O)c1ccc(Cl)cc1")
        self.assert_no_edge("CC(O)c1ccccc1", "C[C@H](O)c1ccccc1")

    def test_h_change_cannot_resolve_an_existing_unknown_center(self):
        self.assert_no_edge("CC(O)c1ccccc1", "C[C@H](O)c1ccc(C)cc1")
        self.assert_edge("CC(O)c1ccccc1", "CC(O)c1ccc(C)cc1")

    def test_single_tetrahedral_flip(self):
        self.assert_edge("C[C@H](O)c1ccccc1", "C[C@@H](O)c1ccccc1",
                         kind="single_tetrahedral_stereocenter_flip")
        self.assert_no_edge("C[C@H](O)c1ccccc1", "C[C@@H](O)c1ccccc1", include_stereo_flips=False)

    def test_two_tetrahedral_flips_rejected(self):
        self.assert_no_edge("C[C@H](O)[C@H](F)c1ccccc1", "C[C@@H](O)[C@@H](F)c1ccccc1")
        self.assert_edge("C[C@H](O)[C@H](F)c1ccccc1", "C[C@@H](O)[C@H](F)c1ccccc1",
                         kind="single_tetrahedral_stereocenter_flip")

    def test_alkene_stereo_preserved(self):
        self.assert_edge("C/C=C/c1ccc(F)cc1", "C/C=C/c1ccc(Cl)cc1")
        self.assert_no_edge("C/C=C/c1ccc(F)cc1", "C/C=C\\c1ccc(Cl)cc1")

    def test_salt_aliasing_preserves_charged_parent(self):
        result = build_graph([{"id": "salt", "smiles": "C[NH2+]Cc1ccccc1.[Cl-]"},
                              {"id": "parent", "smiles": "C[NH2+]Cc1ccccc1"},
                              {"id": "neutral", "smiles": "CNCCc1ccccc1"}])
        self.assertEqual(result["source_id_to_node"]["salt"], result["source_id_to_node"]["parent"])
        self.assertNotEqual(result["source_id_to_node"]["salt"], result["source_id_to_node"]["neutral"])
        self.assertEqual(result["input_map"][0]["normalization"]["removed_fragments"], ["[Cl-]"])

    def test_enhanced_stereo_is_retained_but_conservatively_excluded(self):
        a = "C[C@H](O)c1ccc(F)cc1 |&1:1|"
        b = "C[C@H](O)c1ccc(Cl)cc1 |&1:1|"
        result = self.assert_no_edge(a, b)
        self.assertTrue(all("|&1:" in n["smiles"] for n in result["nodes"]))
        self.assertTrue(all(n["edit_exclusion_reason"] for n in result["nodes"]))

    def test_isotopes_not_deduplicated(self):
        result = pair("COc1ccccc1", "[13CH3]Oc1ccccc1")
        self.assertEqual(len(result["nodes"]), 2)
        self.assertNotEqual(result["nodes"][0]["smiles"], result["nodes"][1]["smiles"])

    def test_assay_values_cannot_affect_graph(self):
        records = [{"id": "a", "smiles": "c1ccccc1", "value": 100},
                   {"id": "b", "smiles": "Cc1ccccc1", "value": .1}]
        before = build_graph(records)
        records[0]["value"], records[1]["value"] = .001, 10000
        self.assertEqual(before, build_graph(records))

    def test_reconstruction_validator_detects_corruption(self):
        result = pair("Fc1ccccc1", "Clc1ccccc1")
        result = copy.deepcopy(result)
        result["edges"][0]["edit"]["witnesses"][0]["source_variable"] = "[1*]I"
        self.assertFalse(validate_reconstructions(result)["passed"])

    def test_depth_metrics(self):
        result = pair("c1ccccc1", "Cc1ccccc1")
        comp = result["metrics"]["components"][0]
        self.assertEqual((comp["nodes"], comp["edges"], comp["diameter"]), (2, 1, 1))
        self.assertEqual(sum(comp["peripheral_root_distance_histogram"].values()), 2)


if __name__ == "__main__":
    unittest.main()
