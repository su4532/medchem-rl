"""Portable CPU checks. No network access or saved completions required."""

import copy
import unittest

from panel import load_cases, protocol, Episode, HERE
from credit import turn_advantages


class PanelTests(unittest.TestCase):
    def test_routes_and_public_boundary(self):
        data = protocol()
        cases = load_cases(data)
        self.assertEqual(len(cases), 18)
        for label, (row, graph) in cases.items():
            ep = Episode(row, graph)
            before = ep.observation([])
            self.assertEqual(before["measurements_used"], 1)
            self.assertEqual(
                before["measurements_remaining"], data["cases"][label]["new_assays"]
            )
            self.assertFalse(before["prior_decisions"])
            for choice in before["available_choices"]:
                self.assertEqual(set(choice), {"compound_id", "smiles"})
            self.assertIn("assayed_protein", before["assay_context"])
            # Substitute one hidden measurement, then recreate the public state.
            alternate = copy.deepcopy(graph)
            candidate = next(
                n
                for n in alternate["nodes"]
                if n["id"] != ep.measured[0]
                and n["measurement"].get("p_activity") is not None
            )
            candidate["measurement"]["p_activity"] += 0.01
            self.assertEqual(Episode(row, alternate).observation([]), before)

    def test_fail_closed(self):
        data = protocol()
        data["group_order"][0] = data["heldout"][0]
        with self.assertRaises(ValueError):
            load_cases(data)
        data = protocol()
        data["cases"]["OX2R"]["input_sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            load_cases(data)

    def test_loo_uses_assay_time_and_zero_after_termination(self):
        scores = [
            dict(environment_id="x", immediate_rewards=x)
            for x in ([0.0, 0.25], [0.25], [0.0, 0.0])
        ]
        lanes = [
            [dict(turn=j, assay_index=t) for j, t in enumerate(indices)]
            for indices in [[0, 0, 1], [0], [0, 1]]
        ]
        rtg, _ = turn_advantages(scores, lanes)
        terminal, _ = turn_advantages(scores, lanes, assignment="terminal")
        self.assertEqual(rtg[0], [0.125, 0.125, 0.25])
        self.assertEqual(terminal[0], [0.125] * 3)
        self.assertEqual(rtg[2], [-0.25, -0.125])
        scores[2]["environment_id"] = "another"
        with self.assertRaises(ValueError):
            turn_advantages(scores, lanes)

    def test_repetition_scope(self):
        import sys

        sys.path.insert(0, str(HERE / "runs" / "rl_repeat40_450_20261227"))
        import repeat_cost

        block = list(range(40))
        ids = [200001, 200008] + block * 2 + [200010, 200001, 200004] + block * 2
        self.assertEqual(repeat_cost.detect(ids)[0], ((42, 82),))
        self.assertEqual(protocol()["repetition"], repeat_cost.RULE)


if __name__ == "__main__":
    unittest.main()
