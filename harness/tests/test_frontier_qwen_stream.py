import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import frontier_extension as ext
import frontier_qwen_stream as stream
from benchmark import digest,save


def sse(content='{"action":"STOP","rationale":"Enough observed evidence."}',finish='stop',done=True):
    rows=[dict(model=ext.QWEN,choices=[dict(index=0,delta=dict(role='assistant',reasoning_content='Private thoughts.'))]),
          dict(model=ext.QWEN,choices=[dict(index=0,delta=dict(content=content[:15]))]),
          dict(model=ext.QWEN,choices=[dict(index=0,delta=dict(content=content[15:]),finish_reason=finish)]),
          dict(model=ext.QWEN,choices=[],usage=dict(prompt_tokens=100,completion_tokens=22))]
    return ''.join('data: '+json.dumps(r)+'\n\n' for r in rows)+('data: [DONE]\n\n' if done else '')


class Response(io.BytesIO):
    status=200
    headers={}


class StreamTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        (self.root/'runtime').mkdir();(self.root/'runtime/instructions.txt').write_text('Policy')
        self.prefix=self.root/'step-000'
        self.request=dict(model=ext.QWEN,tools=[],tool_choice='none',instructions='Task',input=[],
                          text={'format':{'schema':{'type':'object'}}})
    def tearDown(self):self.tmp.cleanup()
    def call(self,raw):
        with patch.object(ext,'key',return_value='secret-test-key'),patch.object(stream.urllib.request,'urlopen',return_value=Response(raw.encode())):
            return stream.call(self.root,self.request,self.prefix)
    def test_reassembly_preserves_reasoning_and_usage(self):
        value=stream.assemble(sse(),ext.QWEN)
        self.assertEqual(value['choices'][0]['message']['reasoning_content'],'Private thoughts.')
        self.assertEqual(json.loads(value['choices'][0]['message']['content'])['action'],'STOP')
        self.assertEqual(value['usage'],dict(prompt_tokens=100,completion_tokens=22))
    def test_resume_and_replay_without_resampling(self):
        rec=self.call(sse());stream.audit(self.root,self.prefix,self.request,rec)
        with patch.object(stream.urllib.request,'urlopen',side_effect=AssertionError('Resampled')):
            self.assertEqual(stream.call(self.root,self.request,self.prefix),rec)
        wire=json.loads(Path(str(self.prefix)+'.attempt-0.wire.json').read_text())
        expected=ext.payload(self.request,self.root/'runtime');expected.update(stream=True,stream_options={'include_usage':True})
        self.assertEqual(wire,expected)
        for p in self.root.rglob('*'):
            if p.is_file():self.assertNotIn('secret-test-key',p.read_text())
    def test_partial_stream_is_preserved_and_not_retried(self):
        with self.assertRaises(ext.InfrastructureError):self.call(sse(done=False))
        with patch.object(stream.urllib.request,'urlopen',side_effect=AssertionError('Resampled')):
            with self.assertRaises(ext.InfrastructureError):stream.call(self.root,self.request,self.prefix)
    def test_old_failed_attempts_are_retained(self):
        for i in range(3):
            p=Path(str(self.prefix)+f'.attempt-{i}.raw.json');p.write_text('Bad Gateway')
            save(Path(str(self.prefix)+f'.attempt-{i}.receipt.json'),dict(status_code=502,raw_sha256=digest(p)))
        record=self.call(sse());self.assertEqual(record['transport']['attempt'],3)
        self.assertEqual(Path(str(self.prefix)+'.attempt-0.raw.json').read_text(),'Bad Gateway')
        stream.audit(self.root,self.prefix,self.request,record)
    def test_truncation_remains_incomplete(self):
        record=self.call(sse(finish='length'))
        self.assertEqual(record['response']['status'],'incomplete')
    def test_sse_tamper_detected(self):
        rec=self.call(sse());Path(str(self.prefix)+'.attempt-0.sse').write_text(sse().replace('Private','Changed'))
        with self.assertRaises(ValueError):stream.audit(self.root,self.prefix,self.request,rec)
    def test_different_model_rejected(self):
        with self.assertRaises(ext.InfrastructureError):stream.assemble(sse().replace(ext.QWEN,'other'),ext.QWEN)


if __name__=='__main__':unittest.main()
