import json
import sys
from pathlib import Path
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import server


class PlaygroundTests(unittest.TestCase):
    def test_fixed_free_model_and_no_reasoning_replay(self):
        payload = server.build_payload({"messages": [
            {"role": "assistant", "content": "A prior answer", "reasoning_content": "private scratchpad", "tool_calls": [{}]},
            {"role": "user", "content": "Next question"},
        ]})
        self.assertEqual(payload["model"], server.MODEL)
        self.assertEqual(payload["max_tokens"], 8192)
        self.assertNotIn("private scratchpad", json.dumps(payload))
        self.assertNotIn("tool_calls", json.dumps(payload))
        with self.assertRaises(ValueError):
            server.build_payload({"model": "external/paid-model", "messages": [{"role": "user", "content": "hi"}]})

    def test_validation(self):
        for data in [None, {}, {"messages": []}, {"messages": [{"role": "system", "content": "hi"}]},
                     {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 1024},
                     {"messages": [{"role": "user", "content": "hi"}], "temperature": float("nan")}]:
            with self.subTest(data=data), self.assertRaises(ValueError):
                server.build_payload(data)

    def test_sse_records(self):
        lines = [": ping", "", 'data: {"choices":', 'data: []}', "", "data: [DONE]", ""]
        self.assertEqual(list(server.sse_data(lines)), ['{"choices":\n[]}', "[DONE]"])

    @patch.object(server, "load_key", return_value="fake-key-for-offline-tests")
    def test_local_origin_and_token_required(self, _):
        app = server.create_app()
        with app.test_client() as client:
            config = client.get("/api/config").get_json()
            self.assertNotIn("fake-key", json.dumps(config))
            self.assertEqual(client.post("/api/chat", json={}).status_code, 403)
            self.assertEqual(client.get("/api/config", headers={"Host": "attacker.example"}).status_code, 403)
            self.assertEqual(client.post("/api/chat", json={}, headers={"Origin": "https://attacker.example", "X-Chat-Token": config["token"]}).status_code, 403)
            self.assertEqual(client.post("/api/chat", json={}, headers={"X-Chat-Token": config["token"]}).status_code, 400)

    @patch.object(server, "load_key", return_value="fake-key-for-offline-tests")
    def test_stream_disconnect_releases_lock(self, _):
        closed = []
        def fake_events(payload, key):
            try:
                yield server.event("thinking", text="Reasoning")
                yield server.event("content", text="Answer")
            finally:
                closed.append(True)
        app = server.create_app()
        with app.test_client() as client, patch.object(server, "upstream_events", fake_events):
            token = client.get("/api/config").get_json()["token"]
            kwargs = {"json": {"messages": [{"role": "user", "content": "Test"}]}, "headers": {"X-Chat-Token": token}}
            response = client.post("/api/chat", buffered=False, **kwargs)
            self.assertEqual(client.post("/api/chat", **kwargs).status_code, 409)
            response.close()
            self.assertEqual(closed, [True])
            next_response = client.post("/api/chat", buffered=True, **kwargs)
            self.assertEqual(next_response.status_code, 200)
            self.assertIn(b'"type": "content"', next_response.data)


if __name__ == "__main__":
    unittest.main()
