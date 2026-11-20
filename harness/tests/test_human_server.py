import hashlib
import json
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from human_server import ControllerBridge, make_server
from menu import VERSION
from test_menu import data


class HumanClientTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.env = self.root / "environment.json"
        self.env.write_text(json.dumps(data(20)))
        digest = hashlib.sha256(self.env.read_bytes()).hexdigest()
        self.manifest = self.root / "manifest.json"
        self.context = json.loads((HERE / "task_contexts.private.json").read_text())["pim1"]["public"]
        self.manifest.write_text(json.dumps({"protocol": VERSION,
            "pins": {str(self.env): digest},
            "environments": {"test": {"path": str(self.env), "sha256": digest,
                                      "task_context": self.context}}}))
        self.run_dir = self.root / "run"
        self.bridge = ControllerBridge(self.manifest, "test", self.run_dir, budget=3)
        self.server = make_server(self.bridge)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = "http://127.0.0.1:" + str(self.server.server_port)

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)
        self.bridge.close()
        self.temp.cleanup()

    def request(self, path, payload=None, query=0, headers=None):
        kwargs = {"headers": headers or {}}
        if payload is not None:
            kwargs["data"] = json.dumps(payload).encode()
            kwargs["headers"] = {**kwargs["headers"], "Content-Type": "application/json",
                                 "X-Observation-Query": str(query),
                                 "X-Human-Episode": (headers or {}).get("X-Human-Episode", self.bridge.episode_token)}
        req = urllib.request.Request(self.url + path, **kwargs)
        try:
            with urllib.request.urlopen(req, timeout=10) as response:
                return response.status, response.read(), response.headers
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read(), exc.headers

    def test_browser_observation_is_exact_controller_message_and_refresh_is_readonly(self):
        before = (self.run_dir / "messages.jsonl").read_bytes()
        status, body, _ = self.request("/api/observation")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body), json.loads(before.splitlines()[0])["message"])
        self.assertEqual(json.loads(body)["observation"]["task"]["context"], self.context)
        for _ in range(3):
            self.assertEqual(self.request("/api/observation")[1], body)
            self.request("/")
            self.request("/api/history")
        self.assertEqual((self.run_dir / "messages.jsonl").read_bytes(), before)
        self.assertNotIn(b"secret_", body)

    def test_selection_uses_original_controller_and_exact_transition(self):
        initial = json.loads(self.request("/api/observation")[1])["observation"]
        action = {"action": initial["candidates"][0]["id"]}
        status, body, _ = self.request("/api/action", action)
        self.assertEqual(status, 200)
        message = json.loads(body)
        self.assertEqual(message["observation"]["query_count"], 1)
        self.assertEqual(message["observation"]["remaining_budget"], 2)
        records = [json.loads(s) for s in (self.run_dir / "messages.jsonl").read_text().splitlines()]
        self.assertEqual(json.loads(records[-2]["text"]), action)
        self.assertEqual(records[-1]["message"], message)
        self.assertEqual(json.loads(self.request("/api/history")[1])["messages"],
                         [r["message"] for r in records if r["direction"] == "to_policy"])
        state = json.loads((self.run_dir / "state.private.json").read_text())
        self.assertEqual(len(state["episode"]["selected_ids"]), 2)

    def test_duplicate_clicks_only_spend_one_query(self):
        obs = json.loads(self.request("/api/observation")[1])["observation"]
        action = {"action": obs["candidates"][0]["id"]}
        with ThreadPoolExecutor(max_workers=2) as executor:
            results = list(executor.map(lambda _: self.request("/api/action", action), range(2)))
        self.assertEqual(sorted(r[0] for r in results), [200, 409])
        self.assertEqual(self.bridge.observation["query_count"], 1)

    def test_only_publicly_seen_structures_can_be_drawn(self):
        obs = self.bridge.observation
        compound_id = obs["candidates"][0]["id"]
        status, body, headers = self.request("/api/structure/" + compound_id + ".svg")
        self.assertEqual(status, 200)
        self.assertIn(b"<svg", body)
        self.assertEqual(headers.get_content_type(), "image/svg+xml")
        self.assertEqual(self.request("/api/structure/n0.svg")[0], 404)
        self.assertEqual(self.request("/api/structure/C_never_seen.svg")[0], 404)
        self.assertNotIn(b"secret_", body)

    def test_private_files_and_evaluator_are_not_web_routes(self):
        for path in ["/panel-v1.private.json", "/state.private.json", "/api/evaluation", "/../../menu.py"]:
            self.assertEqual(self.request(path)[0], 404)
        self.assertEqual(self.request("/api/observation", headers={"Host": "unrelated.example"})[0], 403)
        self.assertEqual(self.request("/api/action", {"action": "x"},
                                      headers={"Origin": "https://unrelated.example"})[0], 403)

    def test_invalid_action_has_same_controller_error_and_preserves_menu(self):
        before = self.bridge.observation
        status, body, _ = self.request("/api/action", {"action": "not_in_menu"})
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body), {"error": "Choose one ID from the current menu.", "stopped": False})
        self.assertEqual(self.bridge.observation, before)

    def test_reset_saves_old_run_and_restores_same_start_and_menu_structures(self):
        initial = self.bridge.observation
        self.request("/api/action", {"action": initial["candidates"][0]["id"]})
        old_run = self.bridge.run_dir
        old_token = self.bridge.episode_token
        status, body, headers = self.request("/api/reset", {})
        self.assertEqual(status, 200)
        obs = json.loads(body)["observation"]
        self.assertEqual(obs["query_count"], 0)
        self.assertEqual(obs["task"]["context"], self.context)
        self.assertEqual(obs["remaining_budget"], 3)
        self.assertEqual(obs["observed"][0]["smiles"], initial["observed"][0]["smiles"])
        self.assertEqual([x["smiles"] for x in obs["candidates"]], [x["smiles"] for x in initial["candidates"]])
        self.assertNotEqual(headers["X-Human-Episode"], old_token)
        self.assertNotEqual(self.bridge.run_dir, old_run)
        self.assertEqual(len(json.loads((old_run / "state.private.json").read_text())["episode"]["selected_ids"]), 2)
        self.assertEqual(len(self.bridge.history), 1)
        self.assertEqual(self.request("/api/reset", {}, headers={"X-Human-Episode": old_token})[0], 409)

    def test_restart_follows_latest_reset_without_losing_progress(self):
        self.request("/api/reset", {})
        self.request("/api/action", {"action": self.bridge.observation["candidates"][0]["id"]})
        latest_run = self.bridge.run_dir
        latest_observation = self.bridge.observation
        self.bridge.close()
        resumed = ControllerBridge(self.manifest, "test", self.run_dir, resume=True)
        try:
            self.assertEqual(resumed.run_dir, latest_run)
            self.assertEqual(resumed.observation, latest_observation)
        finally:
            resumed.close()


if __name__ == "__main__":
    unittest.main()
