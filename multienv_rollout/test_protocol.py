import unittest

from multienv.tests.test_environment import fixture, act
from multienv.environment import InvalidAction
from multienv_rollout.protocol import SeparateBudgetEpisode


class SeparateCapsTests(unittest.TestCase):
    def test_caps_are_separate_and_start_counts(self):
        data = fixture()
        data.update(total_budget=20, assay_caps=dict(potency=10, endpoint=10))
        ep = SeparateBudgetEpisode(data)
        for i in range(1, 10):
            act(ep, "choose_mode", mode="potency")
            act(ep, "branch", branch_compound_id=ep.to_id["n0"], exact_jumps=1)
            act(ep, "assay_potency", compound_id=ep.to_id[f"n{i}"])
        self.assertEqual(ep.observation()["potency_assays_remaining"], 0)
        self.assertEqual(ep.observation()["endpoint_assays_remaining"], 10)
        self.assertEqual(ep.observation()["available_modes"], ["endpoint"])
        before = ep.state()
        with self.assertRaises(InvalidAction):
            act(ep, "choose_mode", mode="potency")
        self.assertEqual(ep.state(), before)
        for i in range(10):
            act(ep, "choose_mode", mode="endpoint")
            act(ep, "assay_endpoint", compound_id=ep.to_id[f"n{i}"], endpoint_id="E001")
        self.assertEqual(ep.terminal, "assay_caps_exhausted")
        restored = SeparateBudgetEpisode.restore(data, ep.state())
        self.assertEqual(ep.observation(), restored.observation())

    def test_caps_cannot_transfer(self):
        data = fixture()
        data.update(total_budget=3, assay_caps=dict(potency=1, endpoint=2))
        ep = SeparateBudgetEpisode(data)
        self.assertEqual(ep.observation()["available_modes"], ["endpoint"])
        act(ep, "choose_mode", mode="endpoint")
        act(ep, "assay_endpoint", compound_id=ep.to_id["n0"], endpoint_id="E001")
        self.assertEqual(ep.terminal, "no_available_assays_within_caps")
        self.assertEqual(ep.observation()["endpoint_assays_remaining"], 1)
        self.assertIn("SEPARATE", ep.observation()["task"])
        self.assertNotIn("floor(0.05*N)", ep.observation()["task"])


if __name__ == "__main__":
    unittest.main()
