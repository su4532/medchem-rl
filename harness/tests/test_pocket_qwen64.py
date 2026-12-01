"""Adversarial bridge-contract, provider-failure, and evidence-replay checks."""
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

import pocket_qwen64_bridge as bridge
from pocket_explorer.codex_runner import ACTION_SCHEMA, POLICY
from pocket_explorer.prepare import save


def body():
    return {"model": bridge.MODEL, "input": [
        {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": POLICY}]},
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "first observation"}]},
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": '{"type":"shell"}'}]},
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "command feedback"}]},
    ], "text": {"format": {"schema": ACTION_SCHEMA}}}


def sse(*, model=bridge.MODEL, finish="stop"):
    chunks = [{"model": model, "choices": [{"index": 0, "delta": {
        "role": "assistant", "content": '{"type":"stop","command":null,"path":null}',
        "reasoning_content": "reasoning evidence"}, "finish_reason": None}]},
        {"model": model, "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
         "usage": {"prompt_tokens": 10, "completion_tokens": 20}}]
    return "".join("data: " + json.dumps(c) + "\n\n" for c in chunks) + "data: [DONE]\n\n"


class Response(io.BytesIO):
    status = 200
    headers = {}


class BridgeTests(unittest.TestCase):
    def test_history_and_schema_preserved(self):
        actual = bridge.chat_payload(body())
        self.assertEqual([m["role"] for m in actual["messages"]], ["system", "user", "assistant", "user"])
        self.assertEqual(actual["messages"][0]["content"], POLICY)
        self.assertEqual(actual["response_format"]["json_schema"]["schema"], ACTION_SCHEMA)
        self.assertNotIn("enable_thinking", actual)
        self.assertNotIn("reasoning_effort", actual)

    def test_reject_instructions_tools_model_and_nontext(self):
        cases = []
        for key, value in [("model", "another-model"), ("tools", [{"type": "function"}]),
                           ("previous_response_id", "hidden-history"), ("instructions", "extra")]:
            b = body(); b[key] = value; cases.append(b)
        b = body(); b["input"][0]["content"][0]["text"] += "\nAGENTS.md"; cases.append(b)
        b = body(); b["input"].append({"type": "reasoning", "summary": []}); cases.append(b)
        b = body(); b["input"][-1]["content"][0]["type"] = "input_image"; cases.append(b)
        b = body(); b["text"]["format"]["schema"] = {}; cases.append(b)
        for b in cases:
            with self.subTest(body=b), self.assertRaises(ValueError):
                bridge.chat_payload(b)

    def test_partial_wrong_model_truncated_and_reasoning(self):
        with self.assertRaises(ValueError): bridge.assemble_sse(sse().replace("data: [DONE]\n\n", ""))
        with self.assertRaises(ValueError): bridge.assemble_sse(sse(model="another-model"))
        with self.assertRaises(ValueError): bridge.responses_result(bridge.assemble_sse(sse(finish="length")), "x")
        raw = bridge.assemble_sse(sse())
        result = bridge.responses_result(raw, "x")
        self.assertEqual(raw["reasoning_content"], "reasoning evidence")
        self.assertNotIn("reasoning evidence", json.dumps(result))
        self.assertNotIn("output_tokens_details", result["usage"])
        with self.assertRaises(ValueError): bridge.assemble_sse(sse() + 'data: {}\n\n')

    def test_upstream_replay_and_tamper_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            with bridge.Bridge(Path(tmp), "test-secret") as server:
                with patch.object(bridge, "build_opener") as opener:
                    opener.return_value.open.return_value = Response(sse().encode())
                    first = server.request(body(), bridge.chat_payload(body()))
                    self.assertEqual(first, server.request(body(), bridge.chat_payload(body())))
                    self.assertEqual(opener.return_value.open.call_count, 1)
                    saved = Path(tmp) / "request-0000/upstream.sse"
                    saved.write_text(saved.read_text() + "changed")
                    with self.assertRaises(RuntimeError): server.request(body(), bridge.chat_payload(body()))
                    self.assertEqual(opener.return_value.open.call_count, 1)

    def test_http_failure_redaction_and_no_resubmission(self):
        with tempfile.TemporaryDirectory() as tmp:
            with bridge.Bridge(Path(tmp), "test-secret") as server:
                with patch.object(bridge, "build_opener") as opener:
                    opener.return_value.open.side_effect = HTTPError(bridge.ENDPOINT, 401, "unauthorized", {},
                                                                    io.BytesIO(b"invalid test-secret"))
                    with self.assertRaises(HTTPError): server.request(body(), bridge.chat_payload(body()))
                    with self.assertRaises(RuntimeError): server.request(body(), bridge.chat_payload(body()))
                    self.assertEqual(opener.return_value.open.call_count, 1)
                    for path in Path(tmp).rglob("*"):
                        if path.is_file(): self.assertNotIn("test-secret", path.read_text())

    def test_unknown_partial_request_blocks_even_new_payload(self):
        with tempfile.TemporaryDirectory() as tmp:
            save(Path(tmp) / "request-0000/started.json", {"fingerprint": "interrupted"})
            with bridge.Bridge(Path(tmp), "test-secret") as server:
                with patch.object(bridge, "build_opener") as opener:
                    with self.assertRaises(RuntimeError): server.request(body(), bridge.chat_payload(body()))
                    opener.assert_not_called()


if __name__ == "__main__": unittest.main()
