import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import frontier_replicate as runner
from benchmark import digest, save
transport = runner.codex_transport


class StartupRecoveryTests(unittest.TestCase):
    def fixture(self, directory, events=None, stderr=None, kind='cloud_config_unavailable'):
        root = Path(directory); prefix = root / 'step-000'; stem = str(prefix) + '.attempt-0'
        request = dict(model='gpt-6.1-sol', reasoning=dict(effort='high'), tools=[], tool_choice='none', instructions='Test.', input=[])
        save(Path(str(prefix) + '.request.json'), request)
        save(Path(stem + '.receipt.json'), dict(returncode=1, attempt=0))
        save(Path(stem + '.command.json'), ['codex', '--output-schema', 'schema', '-m', request['model']])
        Path(stem + '.events.jsonl').write_text(''.join(json.dumps(e) + '\n' for e in (events or [])))
        Path(stem + '.stderr.txt').write_text(stderr or transport.CONFIG_UNAVAILABLE)
        marker = Path(str(prefix) + '.codex-interruption-recovery.json')
        save(marker, dict(version='reviewed-codex-startup-interruption-v1', cause='local_clamshell_sleep',
            request_sha256=digest(Path(str(prefix) + '.request.json')),
            interrupted_attempts=[dict(attempt=0, kind=kind, sha256={suffix: digest(Path(stem + '.' + suffix))
                for suffix in ('receipt.json', 'events.jsonl', 'stderr.txt', 'command.json')})]))
        return root, prefix, request, marker

    def command(self, runtime, schema, model, effort):
        return ['codex', '--output-schema', str(schema), '-m', model]

    def test_exact_startup_failure_and_request_evidence(self):
        with tempfile.TemporaryDirectory() as d, patch.object(transport.codex, 'command', self.command):
            root, prefix, request, marker = self.fixture(d)
            self.assertEqual(transport.recovery_attempts(root, request, prefix), {0})
            Path(str(prefix) + '.attempt-0.stderr.txt').write_text('Changed')
            with self.assertRaises(ValueError): transport.recovery_attempts(root, request, prefix)

    def test_model_output_policy_denial_and_unknown_errors_cannot_be_skipped(self):
        cases = [([dict(type='item.completed', item=dict(type='agent_message', text='{}'))], None, 'cloud_config_unavailable'),
                 ([], 'Error: Action denied by workspace policy.', 'cloud_config_unavailable'),
                 ([dict(type='turn.failed', error=dict(message='Provider rejection'))], None, 'routing_discovery_unavailable')]
        for events, stderr, kind in cases:
            with self.subTest(kind=kind, stderr=stderr), tempfile.TemporaryDirectory() as d, patch.object(transport.codex, 'command', self.command):
                root, prefix, request, marker = self.fixture(d, events, stderr, kind)
                with self.assertRaises(ValueError): transport.recovery_attempts(root, request, prefix)

    def test_routing_without_answer_is_reviewable_but_tools_and_usage_are_not(self):
        events = [dict(type='thread.started', thread_id='synthetic'), dict(type='turn.started'),
                  dict(type='error', message='Reconnecting... 2/5 (workspace routing discovery failed)'),
                  dict(type='item.completed', item=dict(type='error', message=transport.ROUTING_FALLBACK)),
                  dict(type='turn.failed', error=dict(message=transport.ROUTING_UNAVAILABLE))]
        with tempfile.TemporaryDirectory() as d, patch.object(transport.codex, 'command', self.command):
            root, prefix, request, marker = self.fixture(d, events, kind='routing_discovery_unavailable')
            self.assertEqual(transport.recovery_attempts(root, request, prefix), {0})
        for extra in [dict(type='turn.completed', usage={}), dict(type='item.started', item=dict(type='command_execution')),
                      dict(type='item.completed', item=dict(type='agent_message', text='{}'))]:
            with tempfile.TemporaryDirectory() as d, patch.object(transport.codex, 'command', self.command):
                root, prefix, request, marker = self.fixture(d, events + [extra], kind='routing_discovery_unavailable')
                with self.assertRaises(ValueError): transport.recovery_attempts(root, request, prefix)

    def test_retry_reuses_saved_completed_answer_without_inference(self):
        with tempfile.TemporaryDirectory() as d, patch.object(transport.codex, 'command', self.command), patch.object(transport.subprocess, 'run', side_effect=AssertionError('No inference')):
            root, prefix, request, marker = self.fixture(d)
            events = [dict(type='thread.started', thread_id='new-call'),
                      dict(type='item.completed', item=dict(type='agent_message', text='{}')),
                      dict(type='turn.completed', usage=dict(input_tokens=10, output_tokens=2))]
            stem = str(prefix) + '.attempt-1'
            Path(stem + '.events.jsonl').write_text(''.join(json.dumps(e) + '\n' for e in events))
            save(Path(stem + '.receipt.json'), dict(returncode=0, elapsed_seconds=1))
            result = transport.call(root, request, prefix)
            self.assertEqual(result['transport']['attempt'], 1)
            self.assertEqual(transport.call(root, request, prefix), result)

    def test_account_failure_is_distinct_from_policy_rejection(self):
        auth='unexpected status 401 Unauthorized: Missing bearer or basic authentication in header, url: https://api.openai.com/v1/responses, cf-ray: example-SEA, request id: req_example'
        for message, valid in [(auth,True),(transport.TOKEN_REVOKED,True),('Access denied by policy',False),(auth.replace('401','403'),False)]:
            with self.subTest(message=message), tempfile.TemporaryDirectory() as d, patch.object(transport.codex,'command',self.command):
                ev=[dict(type='thread.started',thread_id='test'),dict(type='turn.started'),dict(type='error',message=message),dict(type='turn.failed',error=dict(message=message))]
                root,prefix,request,marker=self.fixture(d,ev,kind='authentication_unavailable')
                if valid:self.assertEqual(transport.recovery_attempts(root,request,prefix),{0})
                else:
                    with self.assertRaises(ValueError):transport.recovery_attempts(root,request,prefix)

    def test_unknown_exit_preserves_completed_answer_but_never_retries_it(self):
        ev=[dict(type='thread.started',thread_id='test'),dict(type='turn.started'),dict(type='item.completed',item=dict(type='agent_message',text='{}')),dict(type='turn.completed',usage=dict(input_tokens=10,output_tokens=2))]
        for completed in (False,True):
            with self.subTest(completed=completed), tempfile.TemporaryDirectory() as d, patch.object(transport.codex,'command',self.command), patch.object(transport.subprocess,'run',side_effect=AssertionError('No inference')):
                root,prefix,request,marker=self.fixture(d,ev if completed else ev[:2],kind='completed_without_process_receipt' if completed else 'process_exit_without_answer')
                rp=Path(str(prefix)+'.attempt-0.receipt.json');save(rp,dict(returncode=None,elapsed_seconds=None,process_absent=True,attempt=0))
                review=json.loads(marker.read_text());review['interrupted_attempts'][0]['sha256']['receipt.json']=digest(rp);save(marker,review)
                self.assertEqual(transport.recovery_attempts(root,request,prefix),set() if completed else {0})
                if completed:
                    result=transport.call(root,request,prefix);self.assertIsNone(result['transport']['elapsed_seconds']);self.assertEqual(result['transport']['attempt'],0)
                with self.assertRaises(ValueError):transport.require_completed_review(prefix,1)


if __name__ == '__main__': unittest.main()
