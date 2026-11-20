import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frontier_benchmark import create_episode, run_episode, step_request
from benchmark import save
from frontier_codex import clean_env, parse_completed_events
from menu import MeasuredPool, MenuEpisode
from frontier_protocol import BUDGET, ASSAY_COST, StopEpisode, request_for, validate_response

ROOT = Path(__file__).resolve().parents[2]


class FrontierTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads((ROOT / "harness/frontier100-20261106/manifest.private.json").read_text())
        cls.row = next(iter(cls.manifest["environments"].values()))

    def test_panel_is_100_qualified_distinct_groups(self):
        rows = list(self.manifest["environments"].values())
        self.assertEqual(len(rows), 100)
        self.assertEqual(len({r["provenance_group"] for r in rows}), 100)
        self.assertTrue(all(r["nodes"] >= 150 and r["diameter"] >= 8 and r["exact_fraction"] >= .8 for r in rows))
        self.assertTrue(all(r["audit_resolution"]["accepted"] and r["audit_resolution"]["baseline_passed"] for r in rows))

    def test_paired_initial_observations_and_replay_are_identical(self):
        first, second = create_episode(self.row), create_episode(self.row)
        self.assertEqual(first.observation(), second.observation())
        for _ in range(3):
            action = {"action": first.observation()["candidates"][0]["id"]}
            self.assertEqual(first.step(action), second.step(action))
        restored = StopEpisode.restore(first.pool, first.state())
        self.assertEqual(first.observation(), restored.observation())

    def test_prompt_has_no_private_truth_or_source_metadata(self):
        episode = create_episode(self.row)
        request = step_request(episode.observation(), "gpt-6.1-sol", "high")
        text = json.dumps(request)
        for forbidden in (self.row["environment_id"], self.row["pool_id"], self.row["provenance_group"],
                          "reachable_optimum", "source_records", "source_ids", "id_key", "full_pool_node_count"):
            self.assertNotIn(forbidden, text)
        obs = json.loads(request["input"][0]["content"])["observation"]
        self.assertTrue(all("measurement" not in c for c in obs["candidates"]))
        self.assertEqual(request["tools"], [])
        self.assertEqual(request["reasoning"]["effort"], "high")

    def test_key_auth_environment_variables_are_removed(self):
        with patch.dict("os.environ", {"OPENAI_API_KEY": "test", "CODEX_API_KEY": "test", "OPENAI_BASE_URL": "test"}):
            env = clean_env()
            self.assertNotIn("OPENAI_API_KEY", env)
            self.assertNotIn("CODEX_API_KEY", env)
            self.assertNotIn("OPENAI_BASE_URL", env)

    def test_stop_is_free_terminal_and_replayable(self):
        episode = create_episode(self.row)
        initial = episode.observation()["best_p_activity"]
        transition = episode.step({"action": "STOP"})
        obs = transition["observation"]
        self.assertEqual(obs["query_count"], 0)
        self.assertEqual(obs["remaining_budget"], BUDGET)
        self.assertEqual(obs["best_p_activity"], initial)
        self.assertEqual(obs["termination_reason"], "model_stop")
        self.assertEqual(obs["candidates"], [])
        self.assertIsNone(obs["available_actions"]["stop"])
        metrics = episode.evaluation()
        self.assertEqual(metrics["best_p_activity_curve"], [initial])
        self.assertEqual(metrics["terminal_value_curve_0_to_budget"], [initial]*(BUDGET+1))
        self.assertEqual(metrics['net_reward_curve_0_to_budget'],[0.]*(BUDGET+1))
        self.assertEqual(metrics['net_reward'],0.)
        self.assertEqual(metrics["improvement"], 0)
        self.assertEqual(metrics["model_decisions"], 1)
        restored = StopEpisode.restore(episode.pool, episode.state())
        self.assertEqual(restored.observation(), obs)
        with self.assertRaises(ValueError):
            episode.step({"action": "STOP"})

    def test_stop_after_measurement_preserves_actual_query_count_and_gain(self):
        episode = create_episode(self.row)
        episode.step({"action": episode.observation()["candidates"][0]["id"]})
        before = episode.evaluation()
        episode.step({"action": "STOP"})
        after = episode.evaluation()
        self.assertEqual(after["query_count"], 1)
        self.assertEqual(after["improvement"], before["improvement"])
        self.assertEqual(after["model_decisions"], 2)
        self.assertEqual(len(after["best_p_activity_curve"]), 2)
        self.assertEqual(after["terminal_value_curve_0_to_budget"][20], before["best_p_activity"])
        self.assertAlmostEqual(after['net_reward'],after['improvement']-ASSAY_COST)
        self.assertAlmostEqual(after['net_reward_curve_0_to_budget'][-1],after['net_reward'])
        self.assertEqual(after['assay_cost_paid'],ASSAY_COST)

    def test_stop_is_in_schema_and_requires_rationale(self):
        obs = create_episode(self.row).observation()
        request = request_for(obs, "gpt-6.1-sol", "high")
        self.assertIn("STOP", request["text"]["format"]["schema"]["properties"]["action"]["enum"])
        response = {"status":"completed", "output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":json.dumps({"action":"STOP","rationale":"A prospective stop justification."})}]}]}
        self.assertEqual(validate_response(response, obs), {"action":"STOP"})

    def test_state_only_and_cost_accounting_through_budget(self):
        episode=create_episode(self.row)
        rewards=[]
        for i in range(BUDGET):
            obs=episode.observation()
            self.assertEqual(obs['remaining_budget'],BUDGET-i)
            req=request_for(obs,'gpt-6.1-sol','high')
            self.assertEqual(len(req['input']),1)
            self.assertEqual(json.loads(req['input'][0]['content']),{'observation':obs})
            self.assertNotIn('rationale',obs)
            rewards.append(episode.step({'action':obs['candidates'][0]['id']})['reward'])
        metrics=episode.evaluation()
        self.assertEqual(metrics['query_count'],75)
        self.assertEqual(metrics['model_decisions'],75)
        self.assertEqual(metrics['termination_reason'],'budget_exhausted')
        self.assertAlmostEqual(sum(rewards),metrics['net_reward'])
        self.assertAlmostEqual(metrics['assay_cost_paid'],.75)
        self.assertAlmostEqual(metrics['net_reward_curve_0_to_budget'][-1],metrics['net_reward'])
        self.assertEqual(StopEpisode.restore(episode.pool,episode.state()).evaluation(),metrics)

    def test_reconnect_requires_one_completed_tool_free_answer(self):
        events = [{"type": "error", "message": "Reconnecting... 2/5 (stream disconnected before completion: idle timeout waiting for websocket)"},
                  {"type": "item.completed", "item": {"type": "agent_message", "text": "{}"}},
                  {"type": "turn.completed", "usage": {}}]
        self.assertEqual(parse_completed_events(events, 0), ("{}", {}))
        for tail in ([{"type": "item.started", "item": {"type": "command_execution"}}],
                     [{"type": "error", "message": "Model fallback occurred"}]):
            with self.assertRaises(ValueError):
                parse_completed_events(events+tail, 0)
        with self.assertRaises(ValueError):
            parse_completed_events(events[:-1], 0)

    def test_resume_reuses_successful_responses_and_detects_tampering(self):
        pool = MeasuredPool.load(self.row["path"])
        def episode(_):
            return StopEpisode(MenuEpisode(pool, seed=self.row["seed"], start_id=self.row["start_id"],
                id_key=self.row["id_key"], budget=2, menu_size=8, task_context=self.row["task_context"]))
        calls = []
        def fake_call(runtime, request, prefix):
            p = Path(str(prefix)+".response.json")
            if p.exists():
                return json.loads(p.read_text())
            calls.append(prefix)
            action = request["text"]["format"]["schema"]["properties"]["action"]["enum"][0]
            value = {"action": action, "rationale":"Test justification before feedback."}
            rec = {"response": {"status": "completed", "output": [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": json.dumps(value)}]}]}}
            save(p, rec)
            return rec
        with tempfile.TemporaryDirectory() as directory, patch("frontier_benchmark.create_episode", episode), patch("frontier_benchmark.call", fake_call):
            root = Path(directory)
            result = run_episode(root, self.row, "test", "gpt-6.1-sol", "high")
            again = run_episode(root, self.row, "test", "gpt-6.1-sol", "high")
            self.assertEqual(result, again)
            self.assertEqual(len(calls), 2)
            p = next((root/"runs").glob("*/*/*.transition.json"))
            record = json.loads(p.read_text()); record["action"] = {"action": "tampered"}; save(p, record)
            with self.assertRaisesRegex(ValueError, "transition differs"):
                run_episode(root, self.row, "test", "gpt-6.1-sol", "high")


if __name__ == "__main__":
    unittest.main()
