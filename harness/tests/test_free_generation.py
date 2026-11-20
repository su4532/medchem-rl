import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import free_generation as fg


def fixture():
    return dict(metadata={"target": "TEST", "source_secret": "DO_NOT_SEND"}, starts=["a"],
        nodes=[dict(id="a", smiles="CCO", measurement={"p_activity": 5.0}),
               dict(id="b", smiles="CCCO", measurement={"p_activity": 6.0})],
        edges=[dict(source="a", target="b")])


class GenerationTests(unittest.TestCase):
    def test_identity_preserves_stereo_charge_and_tautomer(self):
        key = lambda s: fg.molecule_keys(s)[0]
        self.assertEqual(key("OCC"), key("[CH3:1]CO.[Cl-]"))
        self.assertNotEqual(key("N[C@H](C)C(=O)O"), key("N[C@@H](C)C(=O)O"))
        self.assertNotEqual(key("CN"), key("C[NH3+]"))
        self.assertNotEqual(key("CC=O"), key("C=CO"))
        with self.assertRaises(ValueError): key("*CC")

    def test_feedback_has_no_hidden_pool_hints(self):
        data = fixture(); index = fg.PoolIndex(data, [{"smiles": "CCO"}, {"smiles": "CCCO"}, {"smiles": "CCCCO"}])
        trajectory = fg.Trajectory(index, {"assay": "test"}, "a")
        miss = trajectory.score({"smiles": "CCCCO"}, 1, 1)
        self.assertTrue(miss["source_pool_match"])
        self.assertFalse(miss["environment_match"])
        public = trajectory.observation(1, 2)
        serialized = json.dumps(public)
        self.assertNotIn("DO_NOT_SEND", serialized)
        self.assertNotIn("source_pool", serialized)
        self.assertNotIn('"CCCO"', serialized)
        self.assertNotIn('6.0', serialized)
        self.assertEqual(len(public["observed"]), 1)
        hit = trajectory.score({"smiles": "OCCC"}, 1, 2)
        self.assertTrue(hit["new_environment_match"])
        self.assertTrue(hit["graph_frontier_match"])
        duplicate = trajectory.score({"smiles": "CCCO"}, 2, 1)
        self.assertTrue(duplicate["environment_match"])
        self.assertFalse(duplicate["new_environment_match"])

    def test_retry_cap_and_resume_reuses_saved_responses(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); data = fixture()
            fg.save(root / "env.json", data)
            fg.save(root / "source.json", {"records": [{"smiles": n["smiles"]} for n in data["nodes"]]})
            row = dict(environment_id="test", target="TEST", path=str(root/"env.json"),
                source_path=str(root/"source.json"), starts={"0": "a"}, task_context={"assay": "test"})
            calls = []
            def fake(runtime, request, prefix):
                path = Path(str(prefix) + ".response.json")
                if path.exists(): return json.loads(path.read_text())
                calls.append(prefix.name)
                smiles = "CCCO" if "step-02-attempt-2" in prefix.name else "CCO" if "step-03" in prefix.name else "CCCCCC"
                response = {"response": {"output": [{"type": "message", "content": [{"type": "output_text", "text": json.dumps({"smiles": smiles, "rationale": "test"})}]}]}}
                fg.save(path, response); return response
            result = fg.episode(root, row, 0, "luna-high", "gpt-6-luna", threading.Event(), fake)
            self.assertEqual(result["attempts"], 12)  # 3 + 2 + 1 + 3 + 3
            self.assertEqual(result["acquired_molecules"], 1)
            again = fg.episode(root, row, 0, "luna-high", "gpt-6-luna", threading.Event(), fake)
            self.assertEqual(result, again)
            self.assertEqual(len(calls), 12)


if __name__ == "__main__": unittest.main()
