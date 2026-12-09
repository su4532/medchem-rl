"""Offline integrity and transition checks for the published canonical inputs."""
import copy
import json
import math
from pathlib import Path
import tempfile
import unittest

from .bundle import BUNDLE, Bundle


class CanonicalBundleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = Bundle()

    def test_all_files_graphs_and_frozen_inputs(self):
        report = self.bundle.validate()
        self.assertEqual(report["canonical_environments"], 121)
        self.assertEqual(report["prepared_inputs"], 117)

    def test_legal_transition_and_independent_recall_for_every_prepared_input(self):
        for eid in self.bundle.prepared_ids:
            with self.subTest(environment=eid):
                episode = self.bundle.episode(eid)
                before = episode.observation()
                self.assertEqual(len(episode.measured), 1)
                self.assertEqual(before["measurements_remaining"], episode.row["total_budget"] - 1)
                self.assertTrue(before["available_choices"])
                action = {"action": "assay", "compound_id": before["available_choices"][0]["compound_id"],
                          "rationale": "Measure a legal frontier analog."}
                module = self.bundle.environment_module()
                episode.step(module.parse(json.dumps(action)))
                self.assertEqual(len(episode.measured), 2)
                after = episode.observation()
                self.assertEqual(after["measurements_remaining"], before["measurements_remaining"] - 1)
                with self.assertRaises(module.InvalidAction):
                    episode.step(action)
                self.assertEqual(episode.observation(), after)
                exact = {n["id"]: n["measurement"]["p_activity"] for n in episode.data["nodes"]
                         if n["measurement"].get("relation", "=") == "="
                         and n["measurement"].get("p_activity") is not None}
                cutoff = max(exact.values()) - math.log10(3)
                elite = {nid for nid, value in exact.items() if value >= cutoff - 1e-10}
                score = episode.score()
                self.assertEqual(score["elite_count"], len(elite))
                self.assertAlmostEqual(score["elite_recall_percent"],
                                       100 * len(set(episode.measured) & elite) / len(elite))

    def test_excluded_roster_entries_cannot_start_sequence_run(self):
        excluded = set(self.bundle.environment_ids) - set(self.bundle.prepared_ids)
        self.assertEqual(len(excluded), 4)
        for eid in excluded:
            with self.assertRaisesRegex(ValueError, "excluded"):
                self.bundle.episode(eid)

    def test_unmeasured_outcomes_do_not_change_initial_observation(self):
        row, graph = self.bundle.load_environment(self.bundle.prepared_ids[0])
        altered = copy.deepcopy(graph)
        for node in altered["nodes"]:
            if node["id"] != row["start_id"]:
                node["measurement"] = {"relation": "=", "p_activity": 99.0}
        cls = self.bundle.environment_module().Episode
        self.assertEqual(cls(row, graph).observation(), cls(row, altered).observation())

    def test_corrupted_copy_fails_without_reading_original_paths(self):
        eid = self.bundle.prepared_ids[0]
        relative = self.bundle.index["environments"][eid]["pool"]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / BUNDLE).parent.mkdir(parents=True)
            (root / BUNDLE).write_text(json.dumps(self.bundle.index))
            target = root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"corrupted graph")
            with self.assertRaisesRegex(ValueError, "Bundle file changed"):
                Bundle(root).load_graph(eid)


if __name__ == "__main__":
    unittest.main()
