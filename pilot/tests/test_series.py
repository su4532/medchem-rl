import copy
import json
import unittest

from medchem_env.graph import build_graph
from medchem_env.series import filter_series, infer_common_core, reconstruct_rgroups


def make(smiles):
    return build_graph([{"id": str(i), "smiles": s} for i, s in enumerate(smiles)])


class TestSeriesCoherence(unittest.TestCase):
    def test_one_R_group_replacement_preserved_and_reconstructed(self):
        graph = make(["Fc1ccc(Cl)cc1", "Brc1ccc(Cl)cc1", "Brc1ccc(I)cc1"])
        out = filter_series(graph, "c1ccccc1")
        self.assertEqual(len(out["nodes"]), 3)
        self.assertEqual(len(out["edges"]), 2)
        nodes = {n["id"]: n for n in out["nodes"]}
        for node_id, row in out["series_audit"]["R_group_rows"].items():
            self.assertEqual(reconstruct_rgroups(row), nodes[node_id]["smiles"])
        self.assertTrue(all(e["series_edit"]["other_R_groups_identical"] for e in out["edges"]))
        json.dumps(out)

    def test_two_sites_hidden_inside_one_terminal_ring_are_rejected(self):
        graph = make(["Fc1cc(Cl)ccc1CCCCCCCCCCCCCCCCCCCC",
                      "Brc1cc(I)ccc1CCCCCCCCCCCCCCCCCCCC"])
        self.assertEqual(len(graph["edges"]), 1)  # Local cut replaces the entire 8-atom aryl group.
        out = filter_series(graph, "c1ccccc1")
        self.assertEqual(len(out["nodes"]), 2)
        self.assertEqual(len(out["edges"]), 0)
        self.assertEqual(out["series_audit"]["edge_rejection_counts"], {"changed_R_group_columns_2": 1})

    def test_hydrogen_and_nonmutating_filter(self):
        graph = make(["c1ccccc1", "Cc1ccccc1", "CCc1ccccc1"])
        original = copy.deepcopy(graph)
        out = filter_series(graph, "c1ccccc1")
        self.assertEqual(len(out["edges"]), 3)
        self.assertEqual(graph, original)

    def test_scaffold_mismatch_not_forced_into_series(self):
        graph = make(["Cc1ccccc1", "Cc1ccncc1"])
        out = filter_series(graph, "c1ccccc1")
        self.assertEqual(len(out["nodes"]), 1)
        self.assertEqual(out["series_audit"]["node_exclusions"][0]["reason"], "fixed_scaffold_not_matched")

    def test_stereoflip_remains_explicit(self):
        graph = make(["C[C@H](O)c1ccccc1", "C[C@@H](O)c1ccccc1"])
        out = filter_series(graph, "c1ccccc1")
        self.assertEqual(len(out["edges"]), 1)
        self.assertEqual(out["edges"][0]["series_edit"]["kind"], "single_tetrahedral_stereocenter_flip")

    def test_MCS_proposal_records_coverage(self):
        graph = make(["Fc1ccccc1", "Clc1ccccc1"])
        core = infer_common_core(graph["nodes"])
        self.assertTrue(core["search_complete"])
        self.assertEqual(core["core_atoms"], 6)
        self.assertEqual(core["nodes_with_match"], 2)

    def test_MCS_flags_partial_substituent_ring_atoms(self):
        graph = make(["C1CCCCC1Nc1ccccc1", "C1CCCC1Nc1ccccc1"])
        core = infer_common_core(graph["nodes"])
        self.assertTrue(core["partial_ring_core_atom_indices"])
        self.assertIsNotNone(core["partial_ring_warning"])


if __name__ == "__main__":
    unittest.main()
