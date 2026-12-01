import unittest

from multienv.environment import InvalidAction
from multienv.tests.test_environment import fixture, act, assay_potency
from multienv_rollout.half50_protocol import SeparateBudgetEpisode, tools, decode_calls


class FirstJointRecoveryTests(unittest.TestCase):
    def episode(self):
        data = fixture()
        data.update(total_budget=100, assay_caps=dict(potency=50, endpoint=50))
        return SeparateBudgetEpisode(data)

    def test_both_acquired_then_immediate_terminal_and_idempotent_replay(self):
        ep = self.episode()
        assay_potency(ep, "n90")
        self.assertIsNone(ep.terminal)
        act(ep, "choose_mode", mode="endpoint")
        action = dict(action="assay_endpoint", compound_id=ep.to_id["n90"], endpoint_id="E001",
                      rationale="Profile the acquired candidate.")
        response = ep.step(action, request_id="recover")
        self.assertEqual(ep.terminal, "joint_qualifier_recovered")
        self.assertTrue(response["observation"]["terminated"])
        self.assertEqual(ep.evaluate()["recovered_joint_compounds"], 1)
        self.assertEqual(ep.step(action, request_id="recover"), response)
        original = fixture()
        original.update(total_budget=100, assay_caps=dict(potency=50, endpoint=50))
        restored = SeparateBudgetEpisode.restore(original, ep.state())
        self.assertEqual(restored.observation(), ep.observation())
        with self.assertRaises(InvalidAction):
            act(ep, "choose_mode", mode="potency")

    def test_nonqualifying_pair_does_not_terminate(self):
        ep = self.episode()
        assay_potency(ep, "n1")
        act(ep, "choose_mode", mode="endpoint")
        act(ep, "assay_endpoint", compound_id=ep.to_id["n1"], endpoint_id="E001")
        self.assertIsNone(ep.terminal)

    def test_no_voluntary_stop_and_public_contract_matches_tools(self):
        ep = self.episode()
        before = ep.state()
        with self.assertRaises(InvalidAction):
            act(ep, "stop")
        self.assertEqual(ep.state(), before)
        self.assertEqual([t["name"] for t in tools("mode")], ["choose_mode"])
        with self.assertRaises(InvalidAction):
            decode_calls([dict(name="stop", arguments={})])
        public = ep.observation()
        self.assertFalse(public["stop_allowed"])
        self.assertIn("floor(0.50*N)", public["task"])
        self.assertNotIn("floor(0.10*N)", public["task"])
        self.assertNotIn("Continue after the first hit", public["task"])

    def test_caps_still_end_without_success(self):
        data = fixture()
        data.update(total_budget=2, assay_caps=dict(potency=1, endpoint=1))
        ep = SeparateBudgetEpisode(data)
        self.assertEqual(ep.observation()["available_modes"], ["endpoint"])
        act(ep, "choose_mode", mode="endpoint")
        act(ep, "assay_endpoint", compound_id=ep.to_id["n0"], endpoint_id="E001")
        self.assertEqual(ep.terminal, "assay_caps_exhausted")
        self.assertFalse(ep.evaluate()["joint_success"])


if __name__ == "__main__":
    unittest.main()
