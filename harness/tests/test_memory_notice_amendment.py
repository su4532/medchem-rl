import copy
import unittest
from memory_benchmark_notice_amendment import NOTICES, parse_reviewed_events


class NoticeTests(unittest.TestCase):
    def setUp(self):
        self.events = [dict(type='thread.started', thread_id='test'), dict(type='turn.started'),
                       dict(type='item.completed', item=dict(type='agent_message', text='answer')),
                       dict(type='turn.completed', usage=dict(input_tokens=1, output_tokens=2))]

    def test_exact_client_notices_preserve_answer_and_usage(self):
        for notice in NOTICES:
            events = copy.deepcopy(self.events)
            events.insert(2, dict(type='item.completed', item=dict(type='error', message=notice)))
            self.assertEqual(parse_reviewed_events(events, 0), ('answer', {'input_tokens': 1, 'output_tokens': 2}))

    def test_unknown_notice_and_actual_tool_are_rejected(self):
        for item in [dict(type='error', message='Unknown client notice'), dict(type='command_execution', command='example')]:
            events = copy.deepcopy(self.events)
            events.insert(2, dict(type='item.completed', item=item))
            with self.assertRaises(ValueError):
                parse_reviewed_events(events, 0)

    def test_failed_exit_or_multiple_answers_still_rejected(self):
        with self.assertRaises(ValueError):
            parse_reviewed_events(self.events, 1)
        events = copy.deepcopy(self.events)
        events.insert(2, dict(type='item.completed', item=dict(type='agent_message', text='extra')))
        with self.assertRaises(ValueError):
            parse_reviewed_events(events, 0)


if __name__ == '__main__':
    unittest.main()
