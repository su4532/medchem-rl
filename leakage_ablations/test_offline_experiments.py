import unittest

from leakage_ablations.offline_experiments import acquire, exact_shells, figure7


class OfflineExperimentTests(unittest.TestCase):
    def test_three_hops_measure_only_the_endpoint(self):
        data = {"nodes": [{"id": str(i)} for i in range(4)], "edges": [
            {"source": str(i), "target": str(i + 1)} for i in range(3)
        ]}
        shells = exact_shells(data)
        self.assertEqual(shells("0"), (("1",), ("2",), ("3",)))
        class SelectedShell:
            def __call__(self, source):
                return (), (), shells(source)[2]

        self.assertEqual(acquire(SelectedShell(), {}, "0", 2, 100, "legal_random"), ["0", "3"])

    def test_controls_share_trajectory_and_original_denominator(self):
        data = {"nodes": [{"id": str(i), "measurement": {"relation": "=", "p_activity": i / 10}}
                          for i in range(40)], "edges": [
            {"source": str(i), "target": str(i + 1)} for i in range(39)
        ]}
        views = {"fixture": ({"start_id": "0", "total_budget": 2, "provenance_group": "g"}, data)}
        results = figure7(views, 42, 2)
        rows = {(r["policy"], r["repeat"], r["condition"]): r for r in results["rows"]}
        for policy in ("legal_random", "highest_observed_branch"):
            for repeat in range(2):
                original = rows[policy, repeat, "real_feedback"]
                shuffled = rows[policy, repeat, "shuffled_world"]
                misleading = rows[policy, repeat, "misleading_feedback"]
                self.assertEqual(shuffled["trajectory_sha256"], misleading["trajectory_sha256"])
                self.assertEqual(misleading["elite_count"], original["elite_count"])
                self.assertEqual(misleading["assays_used"], 2)
                if policy == "legal_random":
                    self.assertEqual(original["trajectory_sha256"], misleading["trajectory_sha256"])
