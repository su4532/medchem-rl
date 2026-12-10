import copy
import unittest

from leakage_ablations.worlds import (
    build_worlds,
    elite_ids,
    score_elite_recall,
    shuffled_assay_world,
)


def fixture():
    return {
        "environment_id": "synthetic-control",
        "public_context": {"target": "private test fixture"},
        "nodes": [
            {"id": "n0", "smiles": "C", "measurement": {"p_activity": 5.0, "relation": "="}},
            {"id": "n1", "smiles": "CC", "measurement": {"p_activity": 9.0, "relation": "="}},
            {"id": "n2", "smiles": "CCC", "measurement": {
                "p_activity": None, "relation": ">", "p_activity_lower": 4.0,
                "p_activity_lower_strict": True, "source_canary": "record-n2"}},
            {"id": "n3", "smiles": "CCCC", "measurement": {"p_activity": 1.0, "relation": "="}},
            {"id": "n4", "smiles": "CCCCC", "measurement": {"p_activity": 2.0, "relation": "="}},
        ],
        "edges": [
            {"source": "n0", "target": "n1"},
            {"source": "n1", "target": "n2"},
            {"source": "n2", "target": "n3"},
            {"source": "n3", "target": "n4"},
        ],
    }


class ScramblingWorldTests(unittest.TestCase):
    def test_permutation_is_fixed_reproducible_and_nonmutating(self):
        original = fixture()
        snapshot = copy.deepcopy(original)
        a, mapping_a = shuffled_assay_world(original, "n0", 17)
        b, mapping_b = shuffled_assay_world(original, "n0", 17)
        self.assertEqual(original, snapshot)
        self.assertEqual(a, b)
        self.assertEqual(mapping_a, mapping_b)
        self.assertEqual(a["edges"], original["edges"])
        self.assertEqual(a["nodes"][0]["measurement"], original["nodes"][0]["measurement"])

    def test_complete_exact_and_censored_records_move_together(self):
        original = fixture()
        shuffled, mapping = shuffled_assay_world(original, "n0", 31)
        source = {node["id"]: node["measurement"] for node in original["nodes"]}
        destination = {node["id"]: node["measurement"] for node in shuffled["nodes"]}
        for node_id, source_id in mapping.items():
            self.assertEqual(destination[node_id], source[source_id])
        censored_destinations = [node_id for node_id, record in destination.items()
                                 if record.get("source_canary") == "record-n2"]
        self.assertEqual(len(censored_destinations), 1)
        record = destination[censored_destinations[0]]
        self.assertEqual((record["relation"], record["p_activity_lower_strict"]), (">", True))

    def test_figure_7_conditions_share_observations_but_not_evaluator_world(self):
        data = fixture()
        shuffled = build_worlds(data, "n0", "shuffled_world", 9)
        misleading = build_worlds(data, "n0", "misleading_feedback", 9)
        self.assertEqual(shuffled.observation_data, misleading.observation_data)
        self.assertEqual(shuffled.permutation, misleading.permutation)
        self.assertEqual(shuffled.evaluation_data, shuffled.observation_data)
        self.assertEqual(misleading.evaluation_data, data)

    def test_scoring_semantics_differ_for_same_measured_identities(self):
        data = fixture()
        original_elites = elite_ids(data)
        for seed in range(100):
            shuffled = build_worlds(data, "n0", "shuffled_world", seed)
            if elite_ids(shuffled.evaluation_data) != original_elites:
                break
        else:
            self.fail("Fixture did not yield a changed shuffled elite identity")
        misleading = build_worlds(data, "n0", "misleading_feedback", seed)
        shuffled_elite = next(iter(elite_ids(shuffled.evaluation_data) - original_elites))
        measured = ["n0", shuffled_elite]
        score_a = score_elite_recall(shuffled.evaluation_data, measured, "n0")
        score_b = score_elite_recall(misleading.evaluation_data, measured, "n0")
        self.assertGreater(score_a["final_elite_recall_percent"], score_b["final_elite_recall_percent"])
        for score in (score_a, score_b):
            self.assertIn("starting_elite_recall_percent", score)
            self.assertAlmostEqual(
                score["elite_recall_change_pp"],
                score["final_elite_recall_percent"] - score["starting_elite_recall_percent"],
            )

    def test_censored_records_never_define_exact_elites(self):
        data = fixture()
        self.assertNotIn("n2", elite_ids(data))
        score = score_elite_recall(data, ["n0", "n1", "n1"], "n0")
        self.assertEqual(score["measured_distinct"], 2)
        self.assertEqual(score["elite_recovered"], 1)


if __name__ == "__main__":
    unittest.main()
