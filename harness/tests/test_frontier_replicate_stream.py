import json
from pathlib import Path
import sys
from unittest.mock import patch
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import frontier_replicate_stream as recovery
import frontier_extension as ext
from benchmark import save,digest
import test_frontier_qwen_stream as original


class RecoveryStreamTests(original.StreamTests):
    # Exercise the original transport tests against the derived adapter too.
    def call(self,raw):
        with patch.object(ext,'key',return_value='secret-test-key'),patch.object(recovery.urllib.request,'urlopen',return_value=original.Response(raw.encode())):
            return recovery.call(self.root,self.request,self.prefix)

    def interrupted(self,content=''):
        stem=str(self.prefix)+'.attempt-0'
        chunk=dict(model=ext.QWEN,choices=[dict(index=0,delta=dict(role='assistant',content=content,reasoning_content='Partial.'))])
        Path(stem+'.sse').write_text('data: '+json.dumps(chunk)+'\n\n')
        save(Path(stem+'.wire.json'),recovery.stream_payload(self.request,self.root/'runtime'))
        save(Path(stem+'.receipt.json'),dict(status_code=200,attempt=0,streaming=True,transport_error='TimeoutError',
            elapsed_seconds=600,sse_sha256=digest(Path(stem+'.sse')),wire_sha256=digest(Path(stem+'.wire.json'))))
        return dict(version='reviewed-sleep-interruption-v1',cause='local_clamshell_sleep',
            interrupted_attempts=[dict(attempt=0,sha256={s:digest(Path(stem+'.'+s)) for s in ('receipt.json','sse','wire.json')})])

    def test_only_reviewed_interruption_retries_with_original_evidence_intact(self):
        review=self.interrupted();marker=Path(str(self.prefix)+'.interruption-recovery.json')
        with patch.object(recovery.urllib.request,'urlopen',side_effect=AssertionError('Unreviewed resampling')):
            with self.assertRaises(ext.InfrastructureError):recovery.call(self.root,self.request,self.prefix)
        save(marker,review)
        with patch.object(ext,'key',return_value='secret-test-key'),patch.object(recovery.urllib.request,'urlopen',return_value=original.Response(original.sse().encode())) as provider:
            result=recovery.call(self.root,self.request,self.prefix)
            self.assertEqual(recovery.call(self.root,self.request,self.prefix),result)
            self.assertEqual(provider.call_count,1)
        self.assertEqual(result['transport']['attempt'],1)
        self.assertEqual(recovery.recovery_attempts(self.root,self.request,self.prefix),{0})
        original.stream.audit(self.root,self.prefix,self.request,result)
        Path(str(self.prefix)+'.attempt-0.sse').write_text('tampered')
        with self.assertRaises(ValueError):recovery.recovery_attempts(self.root,self.request,self.prefix)

    def test_complete_answer_cannot_be_reviewed_as_retryable(self):
        review=self.interrupted('{"action":"STOP","rationale":"Enough evidence."}')
        save(Path(str(self.prefix)+'.interruption-recovery.json'),review)
        with patch.object(recovery.urllib.request,'urlopen',side_effect=AssertionError('Completed answer resampled')):
            with self.assertRaisesRegex(ValueError,'Complete JSON answer'):recovery.call(self.root,self.request,self.prefix)

    def test_operator_checkpoint_after_earlier_unanswered_timeout(self):
        self.interrupted();old=str(self.prefix)+'.attempt-0';new=str(self.prefix)+'.attempt-1'
        for suffix in ('receipt.json','sse','wire.json'):Path(old+'.'+suffix).rename(new+'.'+suffix)
        receipt=json.loads(Path(new+'.receipt.json').read_text())
        receipt.update(attempt=1,status_code=None,transport_error='OperatorInterruptedAfterSleep',operator_interrupted=True)
        save(Path(new+'.receipt.json'),receipt)
        save(Path(old+'.receipt.json'),dict(status_code=0,attempt=0,streaming=True,transport_error='TimeoutError'))
        save(Path(str(self.prefix)+'.interruption-recovery.json'),dict(version='reviewed-sleep-interruption-v1',cause='local_clamshell_sleep',
            interrupted_attempts=[dict(attempt=1,sha256={s:digest(Path(new+'.'+s)) for s in ('receipt.json','sse','wire.json')})]))
        result=self.call(original.sse())
        self.assertEqual(result['transport']['attempt'],2)
        self.assertEqual(recovery.recovery_attempts(self.root,self.request,self.prefix),{1})

    def test_reviewed_premature_eof_requires_explicit_evidence_and_no_terminal(self):
        review=self.interrupted();stem=str(self.prefix)+'.attempt-0';rp=Path(stem+'.receipt.json')
        receipt=json.loads(rp.read_text());receipt['transport_error']=None;save(rp,receipt)
        review['interrupted_attempts'][0]['sha256']['receipt.json']=digest(rp)
        marker=Path(str(self.prefix)+'.interruption-recovery.json');save(marker,review)
        with patch.object(recovery.urllib.request,'urlopen',side_effect=AssertionError('Unreviewed EOF retried')):
            with self.assertRaisesRegex(ValueError,'No proven interrupted stream'):recovery.call(self.root,self.request,self.prefix)
        review['interrupted_attempts'][0]['interruption_kind']='premature_eof_without_terminal_events';save(marker,review)
        result=self.call(original.sse());self.assertEqual(result['transport']['attempt'],1)
        # Even an operator marker cannot authorize discarding a completed stream.
        sse=Path(stem+'.sse');sse.write_text(sse.read_text()+'data: [DONE]\n\n')
        review['interrupted_attempts'][0]['sha256']['sse']=digest(sse);save(marker,review)
        with self.assertRaisesRegex(ValueError,'Completed stream'):recovery.recovery_attempts(self.root,self.request,self.prefix)

    def test_reviewed_network_eof_has_accurate_cause_and_same_guards(self):
        review=self.interrupted();stem=str(self.prefix)+'.attempt-0';rp=Path(stem+'.receipt.json')
        receipt=json.loads(rp.read_text());receipt['transport_error']=None;save(rp,receipt)
        entry=review['interrupted_attempts'][0];entry['sha256']['receipt.json']=digest(rp)
        entry['interruption_kind']='premature_eof_without_terminal_events'
        review.update(version='reviewed-network-interruption-v1',cause='incomplete_network_stream')
        marker=Path(str(self.prefix)+'.interruption-recovery.json');save(marker,review)
        result=self.call(original.sse());self.assertEqual(result['transport']['attempt'],1)
        review['cause']='provider_rejection';save(marker,review)
        with self.assertRaisesRegex(ValueError,'Unrecognized interruption review'):recovery.recovery_attempts(self.root,self.request,self.prefix)

    def test_reviewed_process_absence_retains_unknown_http_status(self):
        review=self.interrupted();stem=str(self.prefix)+'.attempt-0';rp=Path(stem+'.receipt.json')
        receipt=json.loads(rp.read_text());receipt.update(status_code=None,elapsed_seconds=None,process_absent=True,transport_error='RunnerProcessAbsent');save(rp,receipt)
        review.update(version='reviewed-process-interruption-v1',cause='account_switch_and_runner_exit');review['interrupted_attempts'][0]['sha256']['receipt.json']=digest(rp)
        save(Path(str(self.prefix)+'.interruption-recovery.json'),review)
        result=self.call(original.sse());self.assertEqual(result['transport']['attempt'],1)
        self.assertIsNone(json.loads(rp.read_text())['status_code'])

    def test_finished_answer_without_usage_is_retained_without_inference(self):
        stem=str(self.prefix)+'.attempt-0';self.interrupted()
        chunks=[dict(model=ext.QWEN,choices=[dict(index=0,delta=dict(role='assistant',content='{"action":"STOP","rationale":"Enough evidence."}'))]),dict(model=ext.QWEN,choices=[dict(index=0,delta={},finish_reason='stop')])]
        Path(stem+'.sse').write_text(''.join('data: '+json.dumps(c)+'\n\n' for c in chunks))
        save(Path(stem+'.receipt.json'),dict(status_code=None,elapsed_seconds=None,process_absent=True,attempt=0))
        save(Path(str(self.prefix)+'.request.json'),self.request);save(Path(str(self.prefix)+'.wire.json'),ext.payload(self.request,self.root/'runtime'))
        marker=Path(str(self.prefix)+'.finished-stream-recovery.json')
        review=dict(version='reviewed-finished-stream-v1',cause='account_switch_and_runner_exit',attempt=0,request_sha256=digest(Path(str(self.prefix)+'.request.json')),sha256={s:digest(Path(stem+'.'+s)) for s in ('receipt.json','sse','wire.json')});save(marker,review)
        with patch.object(recovery.urllib.request,'urlopen',side_effect=AssertionError('Final answer resampled')):
            result=recovery.call(self.root,self.request,self.prefix);self.assertEqual(result['response']['usage'],{});self.assertIsNone(result['transport']['elapsed_seconds'])
            self.assertEqual(recovery.call(self.root,self.request,self.prefix),result)
        # A reviewed prefix without an observed finish is still incomplete.
        Path(stem+'.sse').write_text('data: '+json.dumps(chunks[0])+'\n\n');review['sha256']['sse']=digest(Path(stem+'.sse'));save(marker,review)
        with self.assertRaises(ValueError):recovery.recover_finished_stream(self.root,self.request,self.prefix)


if __name__=='__main__':unittest.main()
