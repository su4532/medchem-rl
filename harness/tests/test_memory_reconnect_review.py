import copy
import unittest
from memory_benchmark_reconnect_review import parse


class ReconnectReviewTests(unittest.TestCase):
    def setUp(self):
        self.events = [dict(type='thread.started', thread_id='test'), dict(type='turn.started'),
            dict(type='error', message='Reconnecting... 2/5 (unexpected status 403 Forbidden: Unknown error, url: wss://chatgpt.com/backend-api/codex/responses, cf-ray: a5994e7cfb5616d3-SEA)'),
            dict(type='item.completed', item=dict(type='agent_message', text='answer')),
            dict(type='turn.completed', usage=dict(input_tokens=1, output_tokens=2))]

    def test_completed_answer_preserved(self):
        self.assertEqual(parse(self.events, 0), ('answer', {'input_tokens': 1, 'output_tokens': 2}))

    def test_completed_fallback_answer_preserved(self):
        events = copy.deepcopy(self.events)
        events.insert(3, dict(type='item.completed', item=dict(type='error', message='Falling back from WebSockets to HTTPS transport. unexpected status 403 Forbidden: Unknown error, url: wss://chatgpt.com/backend-api/codex/responses, cf-ray: a5995aa99d9470f8-SEA')))
        self.assertEqual(parse(events, 0), ('answer', {'input_tokens': 1, 'output_tokens': 2}))

    def test_rejection_without_answer_is_not_accepted(self):
        with self.assertRaises(ValueError):
            parse(self.events[:3], 1)

    def test_unknown_error_and_tool_event_rejected(self):
        for extra in [dict(type='error', message='Unreviewed 403'),
                      dict(type='item.completed', item=dict(type='command_execution', command='example'))]:
            events = copy.deepcopy(self.events)
            events.insert(2, extra)
            with self.assertRaises(ValueError):
                parse(events, 0)


if __name__ == '__main__':
    unittest.main()
