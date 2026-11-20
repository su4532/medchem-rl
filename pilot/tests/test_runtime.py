"""Behavioral integrity tests, using invented toy labels solely as test fixtures."""
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from medchem_env.runtime import Episode, InvalidAction, InvalidEnvironment, MeasuredPool, main
from medchem_env.baselines import DegreePolicy, MorganRFPolicy, RandomPolicy, run_episode


def fixture():
    return {
        "schema_version": "1.0", "environment_id": "test_fixture",
        "metadata": {"target": "toy", "hidden_optimum": "SECRET_GLOBAL"},
        "starts": ["A"],
        "nodes": [
            {"id": node_id, "smiles": smiles, "public": {"leak": "SECRET_PUBLIC"},
             "measurement": {"p_activity": value, "relation": "=", "source_url": "https://example.org/" + node_id,
                             "source_compound_id": node_id, "hidden_marker": "SECRET_" + node_id}}
            for node_id, smiles, value in [("A", "C", 4.0), ("B", "CC", 5.0), ("C", "CCC", 3.0), ("D", "CCCC", 7.0), ("E", "CCCCC", 9.0)]
        ],
        "edges": [{"source": source, "target": target, "edit": {"type": "single_site", "added_fragment": "C", "hidden_value": "SECRET_EDGE"}}
                  for source, target in [("A", "B"), ("A", "C"), ("B", "D")]],
    }


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.pool = MeasuredPool(fixture())

    def test_no_hidden_measurement_or_arbitrary_metadata_leak(self):
        observation = Episode(self.pool).observation()
        text = json.dumps(observation)
        self.assertIn("SECRET_A", text)
        for secret in ("SECRET_B", "SECRET_C", "SECRET_D", "SECRET_E", "SECRET_GLOBAL", "SECRET_PUBLIC", "SECRET_EDGE"):
            self.assertNotIn(secret, text)
        for action in observation["available_actions"]:
            self.assertNotIn("measurement", action)
        self.assertEqual([item["id"] for item in observation["available_actions"]], ["B", "C"])

    def test_frontier_is_union_and_can_branch_back(self):
        episode = Episode(self.pool)
        episode.step("B")
        self.assertEqual(episode.frontier, ["C", "D"])
        episode.step("D")
        self.assertEqual(episode.frontier, ["C"])
        episode.step("C")
        self.assertEqual(episode.termination_reason, "frontier_empty")

    def test_nested_witness_orientation_and_filtering(self):
        data = fixture()
        data["edges"][0]["edit"] = {
            "kind": "single_site_substitution", "reconstruction_verified": True,
            "witnesses": [{"shared_core": "[*:1]C", "source_variable": "[*:1][H]", "target_variable": "[*:1]C",
                           "source_variable_heavy_atoms": 0, "target_variable_heavy_atoms": 1, "hidden_label": 99}],
        }
        pool = MeasuredPool(data)
        direct = pool.public_edge("A", "B")[0]
        reverse = pool.public_edge("B", "A")[0]
        self.assertEqual(reverse["source"], "B")
        self.assertEqual(reverse["edit"]["witnesses"][0]["source_variable"], "[*:1]C")
        self.assertEqual(reverse["edit"]["witnesses"][0]["target_variable_heavy_atoms"], 0)
        self.assertNotIn("hidden_label", json.dumps(direct))

    def test_invalid_actions_are_transactional(self):
        episode = Episode(self.pool)
        for action in ("A", "D", "E", "not_a_node"):
            before = episode.state()
            with self.assertRaises(InvalidAction):
                episode.step(action)
            self.assertEqual(episode.state(), before)
        episode.step("B")
        before = episode.state()
        with self.assertRaises(InvalidAction):
            episode.step("B")
        self.assertEqual(episode.state(), before)

    def test_budget_and_reward(self):
        episode = Episode(self.pool, budget=2)
        self.assertEqual(episode.step("C")["reward"], 0)
        result = episode.step("B")
        self.assertEqual(result["reward"], 1)
        self.assertTrue(result["observation"]["terminated"])
        self.assertEqual(result["observation"]["remaining_budget"], 0)
        self.assertEqual(result["observation"]["available_actions"], [])
        with self.assertRaises(InvalidAction):
            episode.step("D")

    def test_zero_budget(self):
        episode = Episode(self.pool, budget=0)
        self.assertEqual(episode.query_count, 0)
        self.assertEqual(episode.termination_reason, "budget_exhausted")

    def test_state_restoration_and_fingerprint(self):
        episode = Episode(self.pool, seed=4)
        episode.step("B")
        restored = Episode.restore(self.pool, episode.state())
        self.assertEqual(restored.observation(), episode.observation())
        changed = fixture()
        changed["nodes"][3]["measurement"]["p_activity"] = 8.0
        with self.assertRaises(ValueError):
            Episode.restore(MeasuredPool(changed), episode.state())

    def test_censored_values_preserved_without_imputation(self):
        data = fixture()
        data["nodes"][1]["measurement"] = {"p_activity": None, "relation": ">", "p_activity_upper": 5.0, "original_value": 10000, "original_unit": "nM"}
        episode = Episode(MeasuredPool(data))
        transition = episode.step("B")
        measurement = transition["observation"]["observed"][-1]["measurement"]
        self.assertEqual(measurement, data["nodes"][1]["measurement"])
        self.assertEqual(transition["reward"], 0)
        self.assertEqual(episode.best_p_activity, 4)
        self.assertEqual(episode.evaluation()["censored_node_count"], 1)

    def test_optima_are_evaluator_only_and_distinguish_unreachable(self):
        episode = Episode(self.pool)
        metrics = episode.evaluation()
        self.assertEqual(metrics["reachable_optimum_p_activity"], 7)
        self.assertEqual(metrics["unreachable_optimum_p_activity"], 9)
        self.assertEqual(metrics["full_pool_optimum_p_activity"], 9)
        self.assertNotIn("optimum", json.dumps(episode.observation()))

    def test_policies_deterministic(self):
        for policy in ("random", "degree"):
            first = run_episode(self.pool, policy, seed=12, budget=2)
            second = run_episode(self.pool, policy, seed=12, budget=2)
            self.assertEqual(first, second)

    def test_hidden_label_changes_cannot_change_first_policy_action(self):
        changed = fixture()
        for node in changed["nodes"][1:]:
            node["measurement"]["p_activity"] += 100
        original = Episode(self.pool).observation()
        modified = Episode(MeasuredPool(changed)).observation()
        self.assertEqual(original, modified)
        for policy in (RandomPolicy, DegreePolicy):
            self.assertEqual(policy(3).choose(original), policy(3).choose(modified))

    def test_invalid_measurements_rejected(self):
        for value in (float("inf"), float("nan")):
            data = fixture()
            data["nodes"][1]["measurement"]["p_activity"] = value
            with self.assertRaises((InvalidEnvironment, ValueError)):
                MeasuredPool(data)

    def test_exact_measurement_outside_supplied_bounds_rejected(self):
        for bounds in (
            {"p_activity_lower": 5.1},
            {"p_activity_upper": 4.9},
            {"p_activity_lower": 5.1, "p_activity_upper": 6.0},
            {"p_activity_lower": 4.0, "p_activity_upper": 4.9},
        ):
            with self.subTest(bounds=bounds):
                data = fixture()
                data["nodes"][1]["measurement"].update(bounds)  # Exact B value is 5.0.
                with self.assertRaisesRegex(InvalidEnvironment, "outside supplied bounds"):
                    MeasuredPool(data)

    def test_exact_measurement_on_or_inside_supplied_bounds_accepted(self):
        for bounds in (
            {"p_activity_lower": 5.0},
            {"p_activity_upper": 5.0},
            {"p_activity_lower": 5.0, "p_activity_upper": 5.0},
            {"p_activity_lower": 4.0, "p_activity_upper": 6.0},
        ):
            with self.subTest(bounds=bounds):
                data = fixture()
                data["nodes"][1]["measurement"].update(bounds)
                pool = MeasuredPool(data)
                self.assertEqual(pool.nodes["B"]["measurement"]["p_activity"], 5.0)

    def test_file_based_cli(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            env, state, output, trajectory = [folder / name for name in ("env.json", "state.json", "obs.json", "steps.jsonl")]
            env.write_text(json.dumps(fixture()))
            common = ["--environment", str(env), "--state", str(state), "--output", str(output)]
            self.assertEqual(main(["init", *common, "--budget", "2"]), 0)
            self.assertEqual(main(["step", *common, "--action", "B", "--trajectory", str(trajectory)]), 0)
            self.assertEqual(json.loads(output.read_text())["reward"], 1)
            self.assertEqual(len(trajectory.read_text().splitlines()), 1)
            self.assertEqual(main(["observe", *common]), 0)
            self.assertEqual(json.loads(output.read_text())["query_count"], 1)


class RFPolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            MorganRFPolicy(seed=1, trees=8)
        except (ImportError, AttributeError) as exc:
            raise unittest.SkipTest(f"RF dependencies unavailable: {exc}")

    def test_rf_uses_only_observed_labels_and_is_deterministic(self):
        original_data, changed_data = fixture(), fixture()
        for node in changed_data["nodes"][2:]:
            node["measurement"]["p_activity"] += 100
        first, second = Episode(MeasuredPool(original_data)), Episode(MeasuredPool(changed_data))
        first.step("B")
        second.step("B")
        self.assertEqual(first.observation(), second.observation())
        first_action = MorganRFPolicy(seed=1, trees=16).choose(first.observation())
        second_action = MorganRFPolicy(seed=1, trees=16).choose(second.observation())
        self.assertEqual(first_action, second_action)
        self.assertEqual(first_action[1]["exact_training_samples"], 2)
        self.assertIn(first_action[0], ["C", "D"])

    def test_rf_episode_completes_without_outside_pool_predictions(self):
        result = run_episode(MeasuredPool(fixture()), "rf_ucb", seed=0, budget=3, trees=8)
        self.assertEqual(result["query_count"], 3)
        self.assertEqual(result["best_p_activity"], 7)
        self.assertEqual(result["reachable_simple_regret"], 0)
        self.assertEqual(result["full_pool_simple_regret"], 2)


if __name__ == "__main__":
    unittest.main()
