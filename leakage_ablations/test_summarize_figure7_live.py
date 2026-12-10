import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from leakage_ablations.figure7_live import MODEL
from leakage_ablations.summarize_figure7_live import summarize


class Figure7SummaryTests(unittest.TestCase):
    def test_only_complete_matched_pairs_enter_means(self):
        def save(folder, filename, value):
            folder.mkdir(parents=True, exist_ok=True)
            (folder / filename).write_text(json.dumps(value), encoding="utf-8")

        def score(hits):
            return {"elite_count": 5, "elite_recovered": hits,
                    "measured_distinct": 12, "final_elite_recall_percent": hits * 20}

        with TemporaryDirectory() as directory:
            root = Path(directory)
            first, extra = root / "first", root / "extra"
            save(first / "real", "invalid-action.json", {
                "status": "invalid_action", "feedback_condition": "real", "assays_used": 10,
                "turn": 20, "reason": "Illegal assay endpoint",
            })
            save(first / "shuffled", "turn-14-attempt-1.request.json", {})
            for condition, scores in {
                "real": {"real_feedback": score(2)},
                "shuffled": {"shuffled_world": score(1), "misleading_feedback": score(0)},
            }.items():
                folder = extra / "view-02.private" / condition
                save(folder, "run.json", {"bundle_sha256": "fixture", "model": MODEL})
                save(folder, "result.json", {
                    "feedback_condition": condition, "assay_budget_including_start": 12,
                    "assays_used": 12, "terminal_reason": "budget_exhausted", "scores": scores,
                })
            result = summarize(first, extra)
            self.assertEqual(result["complete_pairs"], 1)
            self.assertEqual(result["planned_pairs"], 5)
            self.assertEqual(result["complete_pair_mean_change_pp"],
                             {"shuffled_world": -20, "misleading_feedback": -40})
            self.assertEqual(result["rollout_status_counts"],
                             {"invalid_action": 1, "unresolved_provider_attempt": 1,
                              "completed": 2, "not_started": 6})
