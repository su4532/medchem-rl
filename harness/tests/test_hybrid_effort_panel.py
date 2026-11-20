"""Regression checks for effort propagation and replay without new assays."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hybrid_effort_benchmark as runner
from hybrid_effort_panel import ARMS

ROWS = json.loads(runner.DEFAULT_MANIFEST.read_text())['environments']
ROW = next(iter(ROWS.values()))


class EffortTests(unittest.IsolatedAsyncioTestCase):
    async def test_requested_effort_and_separate_replay(self):
        seen = []
        async def fake_call(runtime, directory, public, model, *, effort):
            seen.append((model, effort, directory))
            p = directory/'mock-response.json'
            if p.exists():
                return json.loads(p.read_text())
            args = dict(rationale='Offline test of explicit effort and replay.')
            if public['assay_cost']['assays_used'] == 0:
                args['compound_id'] = public['available_choices'][0]['id']
                name = 'assay'
            else:
                name = 'stop'
            response = dict(calls=[dict(name=name, arguments=args)])
            p.write_text(json.dumps(response))
            return response
        with tempfile.TemporaryDirectory() as tmp, patch.object(runner.codex, 'call', fake_call):
            for arm in ARMS:
                root = Path(tmp)/arm['name']
                config = dict(provider='codex', references='none', effort=arm['effort'])
                result = await runner.episode(root, ROW, arm['model'], 1, config)
                self.assertEqual(result['status'], 'complete')
                self.assertEqual(result['metrics']['query_count'], 1)
                again = await runner.episode(root, ROW, arm['model'], 1, config)
                self.assertEqual(again, result)
                self.assertEqual({(m,e) for m,e,p in seen if root in p.parents}, {(arm['model'],arm['effort'])})
            self.assertEqual(len({p for _,_,p in seen}), 8)


if __name__ == '__main__':
    unittest.main()
