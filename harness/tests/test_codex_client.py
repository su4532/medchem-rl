import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from codex_client import parse_events, KNOWN_WARNING


class CodexTranscriptTests(unittest.TestCase):
    def setUp(self):
        self.events = [{"type": "thread.started", "thread_id": "x"}, {"type": "turn.started"},
            {"type": "item.completed", "item": {"type": "agent_message", "text": '{"action":"a"}'}},
            {"type": "turn.completed", "usage": {"input_tokens": 10, "output_tokens": 5}}]

    def test_completed_action(self):
        answer, usage = parse_events(self.events, 0)
        self.assertEqual(answer, '{"action":"a"}')
        self.assertEqual(usage["output_tokens"], 5)

    def test_all_tool_types_and_unknown_events_fail_closed(self):
        for kind in ("command_execution", "web_search", "mcp_tool_call", "file_change", "collab_tool_call", "future_tool"):
            with self.assertRaises(ValueError):
                parse_events(self.events[:2] + [{"type": "item.started", "item": {"type": kind}}] + self.events[2:], 0)

    def test_only_exact_known_non_model_warning_is_allowed(self):
        event = {"type": "item.completed", "item": {"type": "error", "message": KNOWN_WARNING}}
        parse_events([event] + self.events, 0)
        event["item"]["message"] = "Model fallback occurred"
        with self.assertRaises(ValueError):
            parse_events([event] + self.events, 0)

    def test_failure_duplicate_answers_and_incomplete_turns_rejected(self):
        for events, rc in [(self.events, 1), (self.events[:-1], 0),
                           (self.events[:-1] + self.events[2:], 0)]:
            with self.assertRaises(ValueError):
                parse_events(events, rc)
