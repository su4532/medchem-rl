"""The public score export must preserve the paired denominator and target unit."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import csv

from results import compute, paired, HERE


class Scores(unittest.TestCase):
    def test_unfiltered(self):
        rows = compute()
        self.assertAlmostEqual(rows["base"]["recall"], 14.326636904761905)
        self.assertEqual(rows["base"]["assays"], 1808)
        self.assertEqual(rows["update-500"]["cutoffs"], 62)
        self.assertEqual(rows["update-500"]["assays"], 707)
        delta, p = paired(rows["update-450"]["targets"], rows["update-500"]["targets"])
        self.assertAlmostEqual(delta, -11.21, places=2)
        self.assertEqual(p, 4 / 256)
        self.assertEqual(
            paired(rows["base"]["targets"], rows["update-450"]["targets"])[1], 60 / 256
        )

    def test_trajectory_diagnostics(self):
        with (HERE / "evidence/updates.csv").open() as f:
            rows = list(csv.DictReader(f))
        control = [r for r in rows if r["run"] == "async32"]
        self.assertEqual([int(r["step"]) for r in control], list(range(451, 501)))
        self.assertEqual(
            next(r["step"] for r in control if int(r["heavy_cutoffs"])), "475"
        )
        for row in rows:
            self.assertIn(int(row["lag"]), (0, 1))
            self.assertLessEqual(int(row["heavy_cutoffs"]), int(row["cutoffs"]))
            self.assertLessEqual(float(row["limited"]), float(row["outside"]))
            self.assertGreater(float(row["gradient"]), 0)

    def test_reject_missing_or_duplicate(self):
        data = (HERE / "evidence/heldout.csv").read_text().splitlines()
        with TemporaryDirectory() as temp:
            path = Path(temp) / "results.csv"
            for bad in (data[:-1], data + [data[1]]):
                path.write_text("\n".join(bad))
                with self.assertRaises(ValueError):
                    compute(path)
