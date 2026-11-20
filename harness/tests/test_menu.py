import copy
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from menu import ACTION_ERROR, VERSION, InvalidAction, MeasuredPool, MenuEpisode


def edge(a, b, site="R1", left="[1*]C", right="[1*]CC"):
    return {"source": a, "target": b,
            "edit": {"kind": "single_substituent_replacement", "witnesses": [
                {"shared_core": "[1*]N", "source_variable": left, "target_variable": right,
                 "source_variable_heavy_atoms": 1, "target_variable_heavy_atoms": 2,
                 "core_heavy_atoms": 5}]},
            "series_edit": {"changed_R_label": site}}


def data(n=16):
    return {"environment_id": "secret_patent", "starts": ["a"],
            "metadata": {"target": "test target", "endpoint": "Ki", "unit": "nM",
                         "title": "secret_title", "assay_description": "secret_assay",
                         "source_url": "secret_url", "chronology_status": "secret_history"},
            "nodes": [{"id": s, "smiles": "N" + "C" * i,
                       "measurement": {"p_activity": 5. + i / 100, "relation": "=",
                                       "source_records": [{"secret_id": "secret_value"}]}}
                      for i, s in enumerate(["a"] + ["n" + str(j) for j in range(n)])],
            "edges": [edge("a", "n" + str(i), "R" + str(1 + i % 2)) for i in range(n)]}


def episode(raw=None, **kwargs):
    return MenuEpisode(MeasuredPool(raw or data()), id_key="private-test-key", **kwargs)


class BoundaryTests(unittest.TestCase):
    def test_reviewed_context_preserves_acquisition_and_survives_replay(self):
        context = json.loads((HERE / "task_contexts.private.json").read_text())["pim1"]["public"]
        old, new = episode(), episode(task_context=context)
        for _ in range(3):
            a, b = old.observation(), new.observation()
            self.assertEqual(b["task"].pop("context"), context)
            self.assertEqual(b.pop("context_schema"), "assay-context-v1")
            self.assertEqual(a, b)
            request = {"action": a["candidates"][0]["id"]}
            self.assertEqual(old.step(request)["reward"], new.step(request)["reward"])
        restored = MenuEpisode.restore(new.pool, new.state())
        self.assertEqual(restored.observation(), new.observation())
        context["program_goal"] = "mutated caller object"
        self.assertNotEqual(new.observation()["task"]["context"]["program_goal"], context["program_goal"])

    def test_context_rejects_private_or_incomplete_fields(self):
        context = json.loads((HERE / "task_contexts.private.json").read_text())["pim1"]["public"]
        with self.assertRaises(ValueError):
            episode(task_context={**context, "source_url": "private source"})
        with self.assertRaises(ValueError):
            episode(task_context={"program_goal": "incomplete"})

    def test_observation_allowlist(self):
        e = episode()
        obs = e.observation()
        self.assertEqual(len(obs["candidates"]), 8)
        self.assertEqual(len({c["id"] for c in obs["candidates"]}), 8)
        text = json.dumps(obs)
        for forbidden in ["secret_", "pool_degree", "source_records", "environment_id",
                          "provenance", "frontier", "private-test-key", '"R1"', '"R2"']:
            self.assertNotIn(forbidden, text)
        for c in obs["candidates"]:
            self.assertEqual(set(c), {"id", "smiles", "parent_id", "edit"})
            self.assertEqual(c["parent_id"], obs["observed"][0]["id"])

    def test_hidden_labels_and_provenance_cannot_change_menu(self):
        a = data()
        b = copy.deepcopy(a)
        for i, n in enumerate(b["nodes"][1:]):
            n["measurement"]["p_activity"] = 20. - i
            n["measurement"]["source_records"] = [{"unexpected": "different private source"}]
        self.assertEqual(episode(a).observation(), episode(b).observation())

    def test_hidden_future_edges_do_not_change_current_menu(self):
        a = data()
        b = copy.deepcopy(a)
        b["edges"].extend(edge("n0", "n" + str(i)) for i in range(1, 16))
        self.assertEqual(episode(a).observation(), episode(b).observation())

    def test_observations_and_invalid_actions_cannot_reroll(self):
        e = episode()
        original = e.observation()
        state = e.state()
        off_menu = next(e._ids[n] for n in e.pool.nodes if e._ids[n] not in {x["id"] for x in original["candidates"]})
        for action in ["unknown", "n0", off_menu]:
            with self.assertRaisesRegex(InvalidAction, ACTION_ERROR):
                e.step({"action": action})
            self.assertEqual(original, e.observation())
            self.assertEqual(state, e.state())
        original["candidates"].clear()
        self.assertEqual(len(e.observation()["candidates"]), 8)

    def test_acquisition_and_budget(self):
        e = episode(budget=2)
        old = e.observation()
        action = old["candidates"][0]["id"]
        result = e.step({"action": action})
        self.assertEqual(result["observation"]["query_count"], 1)
        self.assertEqual(result["observation"]["remaining_budget"], 1)
        self.assertEqual([n["id"] for n in result["observation"]["observed"]],
                         [old["observed"][0]["id"], action])
        self.assertNotIn(action, [n["id"] for n in result["observation"]["candidates"]])
        with self.assertRaises(InvalidAction):
            e.step({"action": action})
        result = e.step({"action": e.observation()["candidates"][0]["id"]})
        self.assertTrue(result["observation"]["terminated"])
        self.assertEqual(result["observation"]["candidates"], [])
        self.assertEqual(len(e._menu_history), 2)

    def test_no_feedback_control_withholds_rewards_and_new_labels(self):
        a = data()
        b = copy.deepcopy(a)
        for n in b["nodes"][1:]:
            n["measurement"]["p_activity"] = 50.
        e, f = episode(a, feedback=False), episode(b, feedback=False)
        for _ in range(3):
            self.assertEqual(e.observation(), f.observation())
            request = {"action": e.observation()["candidates"][0]["id"]}
            self.assertEqual(e.step(request), f.step(request))
        self.assertIsNone(e.observation()["observed"][-1]["measurement"])
        self.assertNotIn("best_p_activity", e.observation())
        self.assertNotEqual(e.evaluation()["best_p_activity"], f.evaluation()["best_p_activity"])

    def test_strict_censoring_preserved_without_inverting_raw_relation(self):
        d = data(1)
        d["nodes"][1]["measurement"] = {"p_activity": None, "relation": ">",
            "p_activity_upper": 4.5, "p_activity_upper_strict": True, "source_records": ["secret"]}
        e = episode(d)
        m = e.step({"action": e.observation()["candidates"][0]["id"]})["observation"]["observed"][-1]["measurement"]
        self.assertEqual(m, {"kind": "censored", "p_activity": None,
                             "p_activity_upper": 4.5, "p_activity_upper_strict": True})
        self.assertEqual(e.evaluation()["best_p_activity"], 5.)

    def test_short_menus_are_real_and_flagged(self):
        e = episode(data(2))
        self.assertEqual(len(e.observation()["candidates"]), 2)
        self.assertEqual(e.evaluation()["short_menu_rounds"], 1)
        for _ in range(2):
            e.step({"action": e.observation()["candidates"][0]["id"]})
        self.assertEqual(e.observation()["termination_reason"], "frontier_empty")
        self.assertEqual(e.episode.query_count, 2)

    def test_restore_replays_exact_menus_and_ids(self):
        e = episode()
        for _ in range(4):
            e.step({"action": e.observation()["candidates"][0]["id"]})
        restored = MenuEpisode.restore(e.pool, e.state())
        self.assertEqual(e.observation(), restored.observation())
        self.assertEqual(e._menu_history, restored._menu_history)
        changed = data()
        changed["nodes"][-1]["measurement"]["p_activity"] += 1
        with self.assertRaises(ValueError):
            MenuEpisode.restore(MeasuredPool(changed), e.state())

    def test_stored_order_and_private_ids_do_not_drive_menu(self):
        a = data()
        b = copy.deepcopy(a)
        mapping = {n["id"]: "private_" + n["id"] for n in b["nodes"]}
        for n in b["nodes"]:
            n["id"] = mapping[n["id"]]
        for ed in b["edges"]:
            ed["source"], ed["target"] = mapping[ed["source"]], mapping[ed["target"]]
        b["starts"] = [mapping[x] for x in b["starts"]]
        b["nodes"].reverse()
        b["edges"].reverse()
        self.assertEqual(episode(a).observation(), episode(b).observation())

    def test_reverse_edit_orientation(self):
        d = data(1)
        d["starts"] = ["n0"]
        e = episode(d)
        edit = e.observation()["candidates"][0]["edit"]
        self.assertEqual(edit["from_fragment"], "[1*]CC")
        self.assertEqual(edit["to_fragment"], "[1*]C")

    def test_stereochemical_edit(self):
        d = data(1)
        d["edges"][0] = {"source": "a", "target": "n0",
            "edit": {"kind": "single_tetrahedral_stereocenter_flip"},
            "series_edit": {"changed_R_labels": ["R2"]}}
        self.assertEqual(episode(d).observation()["candidates"][0]["edit"], {"kind": "stereochemical_change"})

    def test_site_balancing_does_not_weight_by_number_of_analogues(self):
        d = data(101)
        for i, ed in enumerate(d["edges"]):
            ed["series_edit"]["changed_R_label"] = "R2" if i == 100 else "R1"
        pool = MeasuredPool(d)
        small = 0
        for seed in range(1000):
            e = MenuEpisode(pool, seed=seed, menu_size=1, id_key="key")
            small += e._menu[0]["candidate"] == "n100"
        self.assertGreater(small, 400)
        self.assertLess(small, 600)

    def test_observed_parents_remain_eligible_for_expansion(self):
        d = data(12)
        d["nodes"].append({"id": "future", "smiles": "O", "measurement": {"p_activity": 8., "relation": "="}})
        d["edges"].append(edge("n0", "future"))
        e = episode(d, menu_size=20)
        self.assertNotIn(e._ids["future"], [c["id"] for c in e.observation()["candidates"]])
        e.step({"action": e._ids["n0"]})
        candidates = {c["id"]: c for c in e.observation()["candidates"]}
        self.assertIn(e._ids["future"], candidates)
        self.assertIn(e._ids["n1"], candidates)
        self.assertEqual(candidates[e._ids["future"]]["parent_id"], e._ids["n0"])

    def test_configuration_and_request_validation(self):
        for kw in [{"menu_size": 0}, {"menu_size": True}, {"budget": -1}, {"start_id": "n0"}]:
            with self.assertRaises(ValueError):
                episode(**kw)
        e = episode()
        for request in [None, [], {"action": 1}, {"action": "x", "inspect": True}]:
            with self.assertRaises(InvalidAction):
                e.step(request)


class WireTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.env = self.root / "environment.json"
        self.env.write_text(json.dumps(data()))
        sha = hashlib.sha256(self.env.read_bytes()).hexdigest()
        self.manifest = self.root / "manifest.json"
        self.manifest.write_text(json.dumps({"protocol": VERSION,
            "pins": {str(self.env): sha}, "environments": {"test": {"path": str(self.env), "sha256": sha}}}))
        self.run_dir = self.root / "run"

    def tearDown(self):
        self.temp.cleanup()

    def run_cli(self, stdin, resume=False):
        cmd = [sys.executable, "-B", str(HERE / "run.py"), "--manifest", str(self.manifest),
               "--run-dir", str(self.run_dir), "--environment", "test", "--budget", "2"]
        if resume:
            cmd.append("--resume")
        return subprocess.run(cmd, input=stdin, text=True, capture_output=True, timeout=10)

    def test_stdin_stdout_resume_and_completion(self):
        first = self.run_cli("")
        self.assertEqual(first.returncode, 2, first.stderr)
        obs = json.loads(first.stdout)["observation"]
        second = self.run_cli(json.dumps({"action": obs["candidates"][0]["id"]}) + "\n", resume=True)
        messages = [json.loads(s) for s in second.stdout.splitlines()]
        self.assertEqual(messages[0]["observation"], obs)
        obs = messages[1]["observation"]
        self.assertEqual(obs["query_count"], 1)
        third = self.run_cli(json.dumps({"action": obs["candidates"][0]["id"]}) + "\n", resume=True)
        self.assertEqual(third.returncode, 0, third.stderr)
        evaluation = json.loads((self.run_dir / "evaluation.private.json").read_text())
        self.assertEqual(evaluation["run_status"], "complete")
        self.assertEqual(evaluation["query_count"], 2)
        self.assertNotIn("reachable_optimum", third.stdout)
        self.assertNotIn("secret_", first.stdout + second.stdout + third.stdout)

    def test_invalid_requests_stop_without_assay_or_free_rerolls(self):
        result = self.run_cli('{}\n{"action":"unknown"}\nnot json\n')
        self.assertEqual(result.returncode, 2)
        messages = [json.loads(s) for s in result.stdout.splitlines()]
        self.assertEqual(len(messages), 4)
        self.assertEqual([x["error"] for x in messages[1:]], [ACTION_ERROR] * 3)
        self.assertTrue(messages[-1]["stopped"])
        state = json.loads((self.run_dir / "state.private.json").read_text())
        self.assertEqual(len(state["episode"]["selected_ids"]), 1)
        self.assertEqual(state["status"], "invalid_action_limit")
        self.assertEqual(self.run_cli("", resume=True).returncode, 2)

    def test_changed_evidence_fails_before_policy_observation(self):
        self.env.write_text(self.env.read_text() + " ")
        result = self.run_cli("")
        self.assertEqual(result.returncode, 2)
        self.assertEqual(result.stdout, "")


if __name__ == "__main__":
    unittest.main()
