import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from benchmark import make_request, parse_action, public_history, DECISION_FIELDS


def response(text='{"action":"C_a"}', **extra):
    return {"status": "completed", "output": [{"type": "message", "role": "assistant",
            "content": [{"type": "output_text", "text": text}]}], **extra}


class ModelBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.obs = {"task": {"context": {"assay_description": "Test assay"}},
                    "candidates": [{"id": "C_a"}, {"id": "C_b"}], "terminated": False}

    def test_no_tools_no_storage_and_only_current_ids(self):
        history = [{"role": "user", "content": json.dumps({"observation": self.obs})}]
        r = make_request(self.obs, history)
        self.assertEqual(r["tools"], [])
        self.assertEqual(r["tool_choice"], "none")
        self.assertIs(r["store"], False)
        self.assertEqual(r["model"], "gpt-5.6-luna")
        self.assertEqual(r["input"], history)
        self.assertEqual(r["text"]["format"]["schema"]["properties"]["action"]["enum"], ["C_a", "C_b"])

    def test_any_tool_output_is_rejected_even_with_a_valid_action(self):
        for kind in ["web_search_call", "function_call", "file_search_call", "computer_call", "mcp_call"]:
            r = response(); r["output"].append({"type": kind})
            with self.assertRaises(ValueError):
                parse_action(r, self.obs["candidates"])

    def test_only_completed_valid_actions_are_accepted(self):
        self.assertEqual(parse_action(response(), self.obs["candidates"]), {"action": "C_a"})
        for r in [response(status="incomplete"), response('{"action":"hidden"}'),
                  response('{"action":"C_a","extra":"x"}'), response('[]')]:
            with self.assertRaises(ValueError):
                parse_action(r, self.obs["candidates"])

    def test_refusal_and_multiple_messages_stop_without_an_action(self):
        r = response(); r["output"][0]["content"] = [{"type": "refusal", "refusal": "No"}]
        with self.assertRaises(ValueError):
            parse_action(r, self.obs["candidates"])
        r = response(); r["output"] *= 2
        with self.assertRaises(ValueError):
            parse_action(r, self.obs["candidates"])

    def test_private_metadata_is_not_read_into_history(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            (p / "evaluation.private.json").write_text('{"best_hidden_value":999}')
            record = {"direction": "to_policy", "message": {"observation": self.obs}}
            (p / "messages.jsonl").write_text(json.dumps(record) + '\n' + json.dumps(record) + '\n')
            history = public_history(p / "messages.jsonl")
            self.assertEqual(len(history), 1)
            self.assertNotIn("999", json.dumps(history))

    def test_missing_context_fails_before_request(self):
        self.obs["task"] = {}
        with self.assertRaises(ValueError):
            make_request(self.obs, [])

    def test_decision_record_is_retained_but_only_action_crosses_controller_boundary(self):
        decision = {name: "A brief, uncertain justification." for name in DECISION_FIELDS}
        output = response(json.dumps({"action": "C_a", "decision": decision}))
        self.assertEqual(parse_action(output, self.obs["candidates"], "decision_record"), {"action": "C_a"})
        self.assertIn("decision", json.loads(output["output"][0]["content"][0]["text"]))
        for value in [None, {}, {**decision, "evidence": ""}, {**decision, "extra": "x"}]:
            with self.assertRaises(ValueError):
                parse_action(response(json.dumps({"action": "C_a", "decision": value})), self.obs["candidates"], "decision_record")

    def test_explanations_and_summaries_are_an_explicit_request_condition(self):
        request = make_request(self.obs, [], response_mode="decision_record", reasoning_summary="auto")
        self.assertEqual(request["reasoning"]["summary"], "auto")
        self.assertEqual(request["tools"], [])
        self.assertEqual(request["text"]["format"]["schema"]["required"], ["action", "decision"])
        self.assertIn("result has not been revealed", request["instructions"])


if __name__ == "__main__":
    unittest.main()
