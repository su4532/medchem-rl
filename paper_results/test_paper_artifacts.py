"""Check the paper's packaged evidence without contacting model providers."""
import csv
import hashlib
import json
from pathlib import Path
import unittest

RESULTS = Path(__file__).resolve().parent
ROOT = RESULTS.parent


class PaperArtifactsTests(unittest.TestCase):
    def test_manuscript_figure_hashes(self):
        folder = RESULTS / "figures"
        manifest = json.loads((folder / "manifest.json").read_text())
        self.assertEqual(
            set(manifest["sha256"]),
            {path.name for path in folder.iterdir() if path.name != "manifest.json"},
        )
        for name, expected in manifest["sha256"].items():
            with self.subTest(figure=name):
                self.assertEqual(hashlib.sha256((folder / name).read_bytes()).hexdigest(), expected)

    def test_complete_50_environment_subset(self):
        table = ROOT / "analysis/results_20261209/canonical50-episodes.csv"
        with table.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        keys = {(row["arm"], row["environment_id"], row["seed"]) for row in rows}
        arms = {"astra-high", "astra-low", "inkling", "luna-low"}
        environments = {row["environment_id"] for row in rows}
        self.assertEqual(len(environments), 50)
        self.assertEqual(len(rows), len(keys))
        self.assertEqual(keys, {(arm, eid, seed) for arm in arms
                                for eid in environments for seed in ("1", "2", "3")})
        for row in rows:
            with self.subTest(arm=row["arm"], campaign=row["environment_id"], seed=row["seed"]):
                self.assertLessEqual(int(row["measurements"]), int(row["total_budget"]))
                self.assertAlmostEqual(float(row["elite_recall_percent"]),
                                       100 * int(row["elite_recovered"]) / int(row["elite_count"]))

    def test_inkling_comparison_uses_sft_parent(self):
        folder = RESULTS / "inkling"
        epoch2 = json.loads((folder / "sft-epoch2.json").read_text())
        continuation = json.loads((folder / "rl-after-sft.json").read_text())
        self.assertEqual(epoch2["selected"], continuation["base"])
        self.assertEqual(continuation["selected"]["episodes"], 50)
        self.assertEqual(continuation["selected"]["environments"], 10)
        metric = "mean_elite_recall_percent"
        self.assertAlmostEqual(continuation["change_pp"],
                               continuation["selected"][metric] - continuation["base"][metric])
        lower, upper = continuation["paired_hierarchical_bootstrap95"]
        self.assertLess(lower, 0)
        self.assertGreater(upper, 0)

    def test_reward_scaling_uses_ten_fresh_seeds(self):
        comparison = json.loads((RESULTS / "inkling/rl-reward-scaling.json").read_text())
        for arm in ("base", "selected"):
            self.assertEqual(comparison[arm]["environments"], 10)
            self.assertEqual(comparison[arm]["episodes"], 100)
        self.assertAlmostEqual(comparison["change_pp"], -4.65, places=2)


if __name__ == "__main__":
    unittest.main()
