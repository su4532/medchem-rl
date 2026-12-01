"""Matched-input, hidden-label, invalid-output, and scorer checks."""
import json
from pathlib import Path
import tempfile
import unittest

from potency_structure.prepare import panel, prepare_episode
from potency_structure.environment import Episode, evaluate, validate_submission
from potency_structure.bridge import chat_payload
from potency_structure.protocol import ACTION_SCHEMA, POLICY
from pocket_explorer.prepare import save


class PotencyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_matched_inputs_and_disjoint_labels(self):
        data = panel(self.root)
        a = prepare_episode(self.root, self.root / "a", 0, False)
        b = prepare_episode(self.root, self.root / "b", 0, True)
        self.assertFalse(set(data["query_node_ids"]) & set(data["reference_node_ids"]))
        self.assertFalse(data["selection_uses_activity_values"])
        for path in (a / "input").iterdir():
            self.assertEqual(path.read_bytes(), (b / "input" / path.name).read_bytes())
        self.assertEqual({p.name for p in (b / "input").iterdir()} - {p.name for p in (a / "input").iterdir()},
                         {"structure.json", "predicted.cif", "ligand.sdf"})
        for row in json.loads((a / "input/queries.json").read_text()):
            self.assertEqual(set(row), {"id", "smiles"})
        for path in (b / "input").iterdir():
            for marker in ("source_records", "source_compound_id", "crystal_interactions", "US10329294", "9OPK"):
                self.assertNotIn(marker, path.read_text())

    def test_private_denied_and_submission_score(self):
        ep = prepare_episode(self.root, self.root / "ep", 0, True)
        env = Episode(ep)
        result = env.action("private", {"type": "shell", "command": 'cat ../evaluator/task.json'})
        self.assertNotEqual(result["exit_code"], 0)
        self.assertNotIn('"truth"', result["output"])
        task = json.loads((ep / "evaluator/task.json").read_text())
        # Trusted oracle fixture: never exposed to a model call.
        save(ep / "work/answer.json", {"predictions": [{"id": k, "pIC50": v} for k, v in task["truth"].items()]})
        a = env.action("submit", {"type": "submit", "path": "answer.json"})
        self.assertTrue(a["accepted"])
        self.assertNotIn("mae", a)
        self.assertEqual(a, env.action("submit", {"type": "submit", "path": "answer.json"}))
        self.assertEqual(evaluate(ep)["mae"], 0)
        self.assertEqual(evaluate(ep)["rmse"], 0)

    def test_wrong_ids_nonfinite_and_empty_rejected(self):
        for value in [True, float("nan"), float("inf"), -11, 21]:
            with self.assertRaises(ValueError):
                validate_submission({"predictions": [{"id": "q", "pIC50": value}]}, ["q"])
        for rows in [[], [{"id": "wrong", "pIC50": 7}], [{"id": "q", "pIC50": 7}]*2]:
            with self.assertRaises(ValueError): validate_submission({"predictions": rows}, ["q"])

    def test_budget_has_no_imputed_reward(self):
        ep = prepare_episode(self.root, self.root / "ep", 0, False, max_actions=1)
        env = Episode(ep)
        result = env.action("invalid", {"type": "bad"})
        self.assertTrue(result["no_prediction"])
        self.assertFalse((ep / "submission.json").exists())
        self.assertEqual(evaluate(ep)["status"], "no_prediction")
        self.assertIsNone(evaluate(ep)["mae"])

    def test_policy_and_token_cap_on_wire(self):
        body = {"model": "internal/Qwen3.6-35B-A3B", "input": [
            {"role": "developer", "content": [{"type": "input_text", "text": POLICY}]},
            {"role": "user", "content": [{"type": "input_text", "text": "observation"}]}],
            "text": {"format": {"schema": ACTION_SCHEMA}}}
        payload = chat_payload(body)
        self.assertEqual(payload["max_tokens"], 65536)
        self.assertEqual(payload["messages"][0]["content"], POLICY)
        body["input"][0]["content"][0]["text"] += "\nAGENTS.md"
        with self.assertRaises(ValueError): chat_payload(body)


if __name__ == "__main__": unittest.main()
