import io
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import urllib.error

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import frontier_extension as ext
import frontier_extension_report as report
from frontier_protocol import StopEpisode,BUDGET
from menu import MenuEpisode,MeasuredPool,CONTEXT_KEYS
from test_menu import data
from benchmark import digest,save


class Response:
    status=200
    headers={}
    def __init__(self,body):self.body=json.dumps(body).encode()
    def __enter__(self):return self
    def __exit__(self,*args):pass
    def read(self):return self.body


class ExtensionTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        (self.root/'runtime').mkdir();(self.root/'runtime/instructions.txt').write_text('Use the public state and return JSON. No tools.')
        self.pool=MeasuredPool(data(n=2));self.context={k:'Synthetic assay.' for k in CONTEXT_KEYS}
        self.row=dict(environment_id='test',provenance_group='group')
    def tearDown(self):self.tmp.cleanup()
    def episode(self,row=None):return StopEpisode(MenuEpisode(self.pool,budget=BUDGET,seed=0,id_key='test',task_context=self.context))
    def answer(self,request,finish='stop'):
        payload=json.loads(request.data)
        self.assertEqual(payload['model'],ext.QWEN);self.assertEqual(payload['tools'],[])
        self.assertNotIn('PRIVATE_THINKING_MARKER',payload['messages'][1]['content'])
        self.assertEqual(len(payload['messages']),2)
        observations=json.loads(payload['messages'][1]['content'].split('Public episode context:\n')[1])
        obs=json.loads(observations[0]['content'])['observation']
        action=obs['candidates'][0]['id'] if obs['query_count']==0 else 'STOP'
        return Response(dict(model=ext.QWEN,choices=[dict(finish_reason=finish,message=dict(role='assistant',
            content=json.dumps(dict(action=action,rationale='Test the available observed structural hypothesis.')),
            reasoning_content='PRIVATE_THINKING_MARKER'))],usage=dict(prompt_tokens=100,completion_tokens=20)))
    def run_and_replay(self,answer):
        with patch.object(ext,'create_episode',self.episode),patch.object(ext,'key',return_value='test-only-secret'),\
             patch.object(ext.urllib.request,'urlopen',side_effect=answer):
            result=ext.episode_result(self.root,self.row,'qwen-thinking',ext.QWEN,'native')
        with patch.object(report,'create_episode',self.episode):
            replay=report.replay((str(self.root),'test',self.row,'qwen-thinking',ext.QWEN,'native'))
        return result,replay
    def test_same_task_for_both_models(self):
        obs=self.episode().observation()
        a=ext.step_request(obs,ext.ASTRA,'high');q=ext.step_request(obs,ext.QWEN,'native')
        for key in ['instructions','input','text','tools','tool_choice']:self.assertEqual(a[key],q[key])
    def test_success_resume_and_reasoning_is_not_replayed(self):
        result,replay=self.run_and_replay(lambda request,**kw:self.answer(request))
        self.assertEqual(result['status'],'complete');self.assertEqual(result['metrics']['query_count'],1)
        self.assertEqual(len(replay['rationales']),2);self.assertEqual(replay['usage']['input_tokens'],200)
        self.assertAlmostEqual(result['metrics']['net_reward'],result['metrics']['improvement']-.01)
        with patch.object(ext,'create_episode',self.episode),patch.object(ext.urllib.request,'urlopen',side_effect=AssertionError('Resampled')):
            self.assertEqual(ext.episode_result(self.root,self.row,'qwen-thinking',ext.QWEN,'native'),result)
        for p in self.root.rglob('*'):
            if p.is_file():self.assertNotIn('test-only-secret',p.read_text())
    def test_output_limit_is_not_an_action_or_stop(self):
        result,replay=self.run_and_replay(lambda request,**kw:self.answer(request,finish='length'))
        self.assertEqual(result['status'],'model_failure');self.assertEqual(result['failure']['kind'],'output_limit')
        self.assertEqual(result['metrics']['query_count'],0);self.assertFalse(result['metrics']['stopped_by_model'])
        self.assertEqual(result['metrics']['net_reward'],0);self.assertEqual(len(replay['rationales']),0)
    def test_raw_response_tamper_is_detected(self):
        self.run_and_replay(lambda request,**kw:self.answer(request))
        p=next((self.root/'runs').rglob('*.raw.json'));p.write_text('{}')
        with patch.object(report,'create_episode',self.episode):
            with self.assertRaises(ValueError):report.replay((str(self.root),'test',self.row,'qwen-thinking',ext.QWEN,'native'))
    def test_no_paid_model_fallback(self):
        request=ext.step_request(self.episode().observation(),'external/paid-model','native')
        with self.assertRaises(ValueError):ext.payload(request,self.root/'runtime')
    def test_retry_only_an_unanswered_transport_failure(self):
        calls=0
        def answer(request,**kw):
            nonlocal calls
            calls+=1
            if calls==1:raise urllib.error.HTTPError('https://example.invalid',429,'rate limit',{},io.BytesIO(b'{"error":"rate limit"}'))
            return self.answer(request)
        with patch.object(ext.time,'sleep'):
            result,replay=self.run_and_replay(answer)
        self.assertEqual(calls,3);self.assertEqual(result['status'],'complete');self.assertEqual(len(replay['rationales']),2)
    def test_combined_report_joins_by_environment(self):
        base=self.root/'base';base.mkdir()
        old=['luna-high','terra-high','sol-low','sol-medium','sol-high','sol-xhigh']
        baseline=['random','knn-sar','immediate-stop']
        manifest={'environments':{f'e{i}':{'environment_id':f'e{i}','provenance_group':f'g{i}'} for i in range(100)}}
        save(self.root/'manifest.private.json',manifest)
        def row(arm,name,value):
            return dict(environment=name,group='g'+name[1:],arm=arm,net_reward=value,gain=value+.01,queries_used=1,stopped=1,provider_failed=0,
                mean_net_reward_allowances_1_to_budget=value,**{f'net_reward_at_{n}':value for n in (20,50,75)},
                **{f'gain_at_{n}':value+.01 for n in (20,50,75)},regret=0,pool_optimum_found=1)
        original=[row(a,n,1) for a in old+baseline for n in reversed(manifest['environments'])]
        with (base/'per_environment.csv').open('w') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(original[0]));writer.writeheader();writer.writerows(original)
        save(base/'results.json',dict(summary={a:{} for a in old+baseline},limitations=[]))
        save(base/'final-audit.json',dict(status='PASS'))
        save(self.root/'benchmark.json',dict(base_root=str(base),code_sha256={},
            base_results_sha256=digest(base/'results.json'),base_per_environment_sha256=digest(base/'per_environment.csv'),
            base_final_audit_sha256=digest(base/'final-audit.json')))
        for a,_,_ in ext.ARMS:
            for name in manifest['environments']:
                path=self.root/'runs'/a/name;path.mkdir(parents=True);save(path/'evaluation.private.json',{})
        def replay(task):
            _,name,_,a,_,_=task
            r=row(a,name,2 if a=='astra-high' else .5);r.update(model_failed=0,failure_kind='')
            return dict(record=r,usage={'input_tokens':10,'output_tokens':2},latency=[1.],sizes=[dict(input=10,output=2,total=12)],
                        rationales=[dict(arm=a,environment=name,decision=1,action='STOP',rationale='Synthetic rationale.')],responses=1)
        with patch.object(report,'load_manifest',return_value=manifest),patch.object(report,'replay',replay),patch.object(report,'plot'):
            result=report.report(self.root,workers=1)
        self.assertEqual(result['extension_episodes'],200);self.assertEqual(result['extension_responses'],200)
        self.assertEqual(len(result['comparisons']),28)
        pair=next(c for c in result['comparisons'] if c['a']=='astra-high' and c['b']=='qwen-thinking')
        self.assertEqual(pair['mean_net_reward_difference'],1.5)
        self.assertEqual(pair['simultaneous_ci95_extension_13'],[1.5,1.5])
        self.assertEqual(result['summary']['qwen-thinking']['mean_net_reward'],.5)


if __name__=='__main__':unittest.main()
