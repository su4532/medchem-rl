import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rationale_usage_recovery import receipt_from_evidence

FIXTURE = Path(__file__).resolve().parents[1] / (
    'frontier100-rationale-noref-20261115/episodes/rationale_only/repeat-1/gpt-6-astra/'
    'bindingdb_patents_fb6c779faeae575e__66ef2c54bec5/decision-007')


class PersistedUsageRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)
        for name in ['request.json', 'thread.json', 'turn.json', 'events.jsonl', 'rollout.jsonl', 'tool-requests.json']:
            shutil.copy2(FIXTURE / name, self.path / name)
        thread = json.loads((self.path / 'thread.json').read_text())
        thread['rollout_path'] = str(self.path / 'rollout.jsonl')
        (self.path / 'thread.json').write_text(json.dumps(thread))

    def records(self, name):
        return [json.loads(line) for line in (self.path / name).read_text().splitlines()]

    def write_records(self, name, values):
        (self.path / name).write_text(''.join(json.dumps(value) + '\n' for value in values))

    def test_complete_persisted_evidence_recovers_exact_counts_without_writes(self):
        before = {p.name: p.read_bytes() for p in self.path.iterdir()}
        result = receipt_from_evidence(self.path)
        self.assertEqual(result['token_usage']['last']['inputTokens'], 3904)
        self.assertEqual(result['token_usage']['last']['outputTokens'], 90)
        self.assertEqual(result['application_retries'], 0)
        self.assertEqual(result['calls'][0]['call_id'], 'call_eea542f75bec41d1837612f5de030688')
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.path.iterdir()})

    def test_missing_persisted_usage_is_not_estimated(self):
        self.write_records('rollout.jsonl', [r for r in self.records('rollout.jsonl') if r['type'] != 'token_usage_record'])
        with self.assertRaises(ValueError): receipt_from_evidence(self.path)

    def test_duplicate_generation_is_not_accepted(self):
        rows = self.records('rollout.jsonl')
        rows.append(next(r for r in rows if r['type'] == 'token_usage_record'))
        self.write_records('rollout.jsonl', rows)
        with self.assertRaises(ValueError): receipt_from_evidence(self.path)

    def test_wrong_turn_usage_is_not_accepted(self):
        rows = self.records('rollout.jsonl')
        next(r for r in rows if r['type'] == 'token_usage_record')['payload']['turn_id'] = 'another-turn'
        self.write_records('rollout.jsonl', rows)
        with self.assertRaises(ValueError): receipt_from_evidence(self.path)

    def test_missing_completion_is_not_accepted(self):
        self.write_records('events.jsonl', [r for r in self.records('events.jsonl') if r['method'] != 'turn/completed'])
        with self.assertRaises(ValueError): receipt_from_evidence(self.path)

    def test_mismatched_native_invocation_is_not_accepted(self):
        p = self.path / 'tool-requests.json'
        values = json.loads(p.read_text())
        values[0]['params']['callId'] = 'another-call'
        p.write_text(json.dumps(values))
        with self.assertRaises(ValueError): receipt_from_evidence(self.path)

    def test_changed_model_request_is_not_accepted(self):
        p = self.path / 'request.json'
        value = json.loads(p.read_text())
        value['model'] = 'gpt-6-luna'
        p.write_text(json.dumps(value))
        with self.assertRaises(ValueError): receipt_from_evidence(self.path)

    def test_truncated_record_is_not_accepted(self):
        p = self.path / 'rollout.jsonl'
        p.write_text(p.read_text().rstrip('\n'))
        with self.assertRaises(ValueError): receipt_from_evidence(self.path)


if __name__ == '__main__':
    unittest.main()
