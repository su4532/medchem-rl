"""Checks real geometry, isolation, adversarial submissions and reward separation."""
import copy
import json
import os
from pathlib import Path
import shlex
import tempfile
import unittest

from .prepare import prepare, save
from .environment import Episode, evaluate, validate_submission, strict_json
from .geometry import contacts, pocket

SOURCE = Path(__file__).resolve().parents[1] / "pose-contacts-20261115"
TASK = "pose_b0b5513848deff66"


class EnvironmentTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = prepare(SOURCE, TASK, Path(self.tmp.name) / "episode", 100, 12, 2)
        self.ep = Episode(self.root)

    def shell(self, command, ident="a"):
        return self.ep.action(ident, {"type": "shell", "command": command})

    def test_export_roundtrip_and_frozen_contacts(self):
        import gemmi
        from rdkit import Chem
        s = json.loads((self.root / "input/structure.json").read_text())
        actual = contacts(s)["interactions"]
        expected = json.loads((self.root / "input/initial_contacts.json").read_text())["interactions"]
        key = lambda c: (c["atom"], c["residue_group"])
        self.assertEqual(sorted(actual, key=key), sorted(expected, key=key))
        st = gemmi.read_structure(str(self.root / "input/predicted.cif"))
        self.assertEqual(st[0].count_atom_sites(), len(s["protein_atoms"]) + len(s["ligand_atoms"]))
        mol = Chem.SDMolSupplier(str(self.root / "input/ligand.sdf"))[0]
        self.assertEqual(mol.GetNumAtoms(), len(s["ligand_atoms"]))
        self.assertGreater(len(pocket(s, 10)), len(pocket(s, 5)))
        for file in (self.root / "input").iterdir():
            text = file.read_text()
            for forbidden in ("crystal_interactions", "pdb_id", "ccd_atom_names", "5IU2", "6DA"):
                self.assertNotIn(forbidden, text)

    def test_nested_context_and_no_overwrite(self):
        other = prepare(SOURCE, TASK, Path(self.tmp.name) / "zero", 0)
        self.assertEqual(json.loads((other / "input/assays.json").read_text()), [])
        for name in ("structure.json", "predicted.cif", "ligand.json", "sequences.json"):
            self.assertEqual((other / "input" / name).read_bytes(), (self.root / "input" / name).read_bytes())
        with self.assertRaises(FileExistsError): prepare(SOURCE, TASK, self.root)

    def test_shell_python_and_private_boundaries(self):
        r = self.shell('python "$POCKET_INPUT/geometry.py" contacts > computed.json; python -c "import numpy, gemmi; from rdkit import Chem; print(123)"')
        self.assertEqual(r["exit_code"], 0, r); self.assertIn("123", r["output"])
        private = self.root / "evaluator/task.json"
        r = self.shell("cat " + shlex.quote(str(private)), "private")
        self.assertNotEqual(r["exit_code"], 0); self.assertNotIn("crystal_interactions", r["output"])
        r = self.shell('echo altered > "$POCKET_INPUT/initial_contacts.json"', "write")
        self.assertNotEqual(r["exit_code"], 0); self.ep.verify_inputs()
        r = self.shell("python -c 'import socket; socket.create_connection((\"127.0.0.1\", 9), 1)'", "network")
        self.assertNotEqual(r["exit_code"], 0); self.assertIn("Operation not permitted", r["output"])

    def test_baseline_submission_zero_reward_idempotency(self):
        action = {"type": "shell", "command": 'echo x >> count; cp "$POCKET_INPUT/initial_contacts.json" answer.json'}
        a = self.ep.action("same", action); b = self.ep.action("same", action)
        self.assertEqual(a, b); self.assertEqual((self.root / "work/count").read_text(), "x\n")
        with self.assertRaises(ValueError): self.ep.action("same", {"type": "stop"})
        result = self.ep.action("submit", {"type": "submit", "path": "answer.json"})
        self.assertTrue(result["accepted"]); self.assertNotIn("reward", json.dumps(result))
        self.assertAlmostEqual(evaluate(self.root)["reward"], 0)
        with self.assertRaises(ValueError): self.ep.action("later", {"type": "stop"})

    def test_oracle_and_empty_give_distinct_rewards(self):
        # Trusted test fixture only: agent never gets a crystal oracle in real episodes.
        task = json.loads((self.root / "evaluator/task.json").read_text())
        save(self.root / "work/oracle.json", {"interactions": task["crystal_interactions"]})
        self.ep.action("oracle", {"type": "submit", "path": "oracle.json"})
        oracle = evaluate(self.root)
        self.assertEqual(oracle["final"]["contact_f1"], 1)
        self.assertEqual(oracle["final"]["distance_tolerant_f1"], 1)
        other = prepare(SOURCE, TASK, Path(self.tmp.name) / "empty")
        save(other / "work/empty.json", {"interactions": []})
        Episode(other).action("empty", {"type": "submit", "path": "empty.json"})
        self.assertLess(evaluate(other)["reward"], 0); self.assertGreater(oracle["reward"], 0)

    def test_bad_submission_repair_and_escape(self):
        save(self.root / "work/bad.json", {"interactions": [{"atom": "C0", "residue_group": "A:ALA1:SC", "distance": True}]})
        self.assertFalse(self.ep.action("bad", {"type": "submit", "path": "bad.json"})["accepted"])
        (self.root / "work/link").symlink_to(self.root / "evaluator/task.json")
        self.assertFalse(self.ep.action("link", {"type": "submit", "path": "link"})["accepted"])
        self.assertFalse(self.ep.action("traverse", {"type": "submit", "path": "../evaluator/task.json"})["accepted"])
        self.ep.action("stop", {"type": "stop"})
        self.assertEqual(evaluate(self.root)["reward"], 0)

    def test_budget_timeout_and_crash_receipt(self):
        result = self.shell("sleep 10")
        self.assertTrue(result["timeout"])
        state = self.ep.state(); state["max_actions"] = 2; save(self.root / "state.json", state)
        result = self.ep.action("invalid", {"type": "nonsense"})
        self.assertEqual(result["episode"]["termination_reason"], "action_budget")
        self.assertEqual(evaluate(self.root)["reward"], 0)
        other = prepare(SOURCE, TASK, Path(self.tmp.name) / "crash")
        save(other / "actions/pending.json", {"status": "started"})
        with self.assertRaises(RuntimeError): Episode(other).action("retry", {"type": "stop"})
        with self.assertRaises(ValueError): evaluate(other)

    def test_malformed_values_and_duplicate_pairs(self):
        with self.assertRaises(ValueError): strict_json('{"interactions":[],"interactions":[]}')
        with self.assertRaises(ValueError): strict_json('{"interactions":NaN}')
        c = {"atom": "C0", "residue_group": "A:ALA1:SC", "distance": 3}
        for value in [float("nan"), float("inf"), 0, -1, 5.01, True]:
            with self.assertRaises(ValueError): validate_submission({"interactions": [dict(c, distance=value)]})
        with self.assertRaises(ValueError): validate_submission({"interactions": [c, copy.deepcopy(c)]})


if __name__ == "__main__": unittest.main()
