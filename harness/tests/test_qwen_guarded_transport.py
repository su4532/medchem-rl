import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import urllib.error

import qwen_guarded_transport as g
from frontier_qwen_stream import audit


class GuardedTransportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / 'replicate-1'
        (self.root / 'runtime').mkdir(parents=True)
        (self.root / 'runtime/instructions.txt').write_text('Test only.')
        self.prefix = self.root / 'runs/episode/step-000'
        self.prefix.parent.mkdir(parents=True)
        self.request = dict(model=g.QWEN, tools=[], tool_choice='none', instructions='Test.',
                            input={}, text={'format': {'schema': {'type': 'object'}}})

    def test_proxy_error_is_recorded_once_and_blocks_next_request(self):
        calls = []
        def rejected(req, **kwargs):
            calls.append(req)
            raise urllib.error.HTTPError(req.full_url, 502, 'Proxy Error', {}, io.BytesIO(b'Proxy timeout'))
        with patch.object(g, 'key', return_value='test-only'):
            with self.assertRaises(g.InfrastructureError):
                g.call(self.root, self.request, self.prefix, opener=rejected)
            receipt = json.loads(Path(str(self.prefix) + '.attempt-0.receipt.json').read_text())
            self.assertEqual(receipt['status_code'], 502)
            with self.assertRaisesRegex(g.InfrastructureError, 'circuit is open'):
                g.call(self.root, self.request, self.prefix.with_name('step-001'), opener=rejected)
        self.assertEqual(len(calls), 1)

    def test_completed_answer_is_auditable_and_reused_even_with_open_circuit(self):
        calls = []
        chunk = dict(model=g.QWEN, choices=[dict(index=0, delta=dict(role='assistant', content='{}'), finish_reason='stop')],
                     usage=dict(prompt_tokens=2, completion_tokens=1))
        class Response:
            status = 200
            headers = {}
            def __enter__(self): return self
            def __exit__(self, *args): pass
            def __iter__(self): return iter([('data: ' + json.dumps(chunk) + '\n\n').encode(), b'data: [DONE]\n\n'])
        def accepted(req, **kwargs):
            calls.append(req)
            return Response()
        with patch.object(g, 'key', return_value='test-only'):
            rec = g.call(self.root, self.request, self.prefix, opener=accepted)
            audit(self.root, self.prefix, self.request, rec)
            (self.root.parent / 'QWEN_CIRCUIT_OPEN.json').write_text('{}')
            self.assertEqual(g.call(self.root, self.request, self.prefix, opener=accepted), rec)
        self.assertEqual(len(calls), 1)


if __name__ == '__main__':
    unittest.main()
