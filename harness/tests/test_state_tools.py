import asyncio
import copy
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from full_frontier import FullFrontierMenu, FullFrontierStopEpisode
from menu import MeasuredPool
from test_menu import data, edge
import state_tool_benchmark as runner
import state_tool_qwen as qwen
from state_tool_protocol import (InvalidToolCall, decision, public_input, qwen_calls,
    qwen_request, tools)


def make(raw=None, budget=75):
    return FullFrontierStopEpisode(FullFrontierMenu(MeasuredPool(raw or data(16)),
                                                   budget=budget, id_key='test'))


def choose(obs, name='assay'):
    args = {'rationale': 'Test the next substitution.'}
    if name == 'assay':
        args['compound_id'] = obs['candidates'][0]['id']
    return {'name': name, 'arguments': args, 'call_id': 'test_call'}


class ProtocolTests(unittest.TestCase):
    def test_exact_public_fields_and_no_hidden_labels(self):
        raw = data(16)
        altered = copy.deepcopy(raw)
        altered['nodes'][-1]['measurement']['p_activity'] = 999
        a, b = make(raw), make(altered)
        obs = a.observation()
        obs.update(prior_cot='LEAK', reference_ligand={'source': 'LEAK'}, old_candidates=['LEAK'])
        obs['candidates'][0].update(measurement='LEAK', source='LEAK')
        obs['task']['private'] = 'LEAK'
        public = public_input(obs)
        self.assertEqual(public, public_input(b.observation()))
        self.assertEqual(set(public), {'original_prompt', 'measured_chemicals', 'available_choices',
            'best_activity', 'assay_cost', 'remaining_assay_budget', 'prior_rationales'})
        self.assertNotIn('LEAK', json.dumps(public))
        self.assertEqual(len(public['available_choices']), 16)
        self.assertTrue(all(set(c) == {'id', 'smiles'} for c in public['available_choices']))

    def test_nested_task_context_is_allowlisted(self):
        obs = make().observation()
        obs['task']['context'] = dict(program_goal='Test activity.', hidden_labels='LEAK')
        public = public_input(obs)
        self.assertEqual(public['original_prompt']['assay_context']['context'], {'program_goal':'Test activity.'})

    def test_rationales_retained_once_without_assistant_transcript(self):
        ep = make(); initial = public_input(ep.observation())
        call = choose(ep.observation()); parsed = decision([call], ep.observation())
        ep.step({'action': parsed['action']})
        history = [dict(decision=1, action=parsed['action'], rationale=parsed['rationale'])]
        new = public_input(ep.observation(), prior_rationales=history)
        self.assertEqual(new['original_prompt'], initial['original_prompt'])
        self.assertEqual(new['prior_rationales'], history)
        self.assertEqual(len(new['measured_chemicals']), 2)
        self.assertEqual(json.dumps(new).count(parsed['rationale']), 1)
        with self.assertRaises(ValueError): public_input(ep.observation())
        history[0]['cot'] = 'must not appear'
        with self.assertRaises(ValueError): public_input(ep.observation(), prior_rationales=history)

    def test_all_neighbors_only_assays_unlock(self):
        raw = data(16)
        raw['nodes'].append({'id':'future', 'smiles':'O', 'measurement':{'p_activity':9.}})
        raw['edges'].append(edge('n0','future'))
        ep = make(raw); ids = ep.menu._ids
        before = {c['id'] for c in public_input(ep.observation())['available_choices']}
        self.assertNotIn(ids['future'], before)
        parsed = decision([dict(name='assay', arguments=dict(compound_id=ids['n0'], rationale='Test this edit.'))], ep.observation())
        ep.step({'action':parsed['action']})
        hist = [dict(decision=1, action=parsed['action'], rationale=parsed['rationale'])]
        after = {c['id'] for c in public_input(ep.observation(), prior_rationales=hist)['available_choices']}
        self.assertEqual(after, (before - {ids['n0']}) | {ids['future']})

    def test_censored_measurement_keeps_bounds_and_cost(self):
        raw = data(16)
        raw['nodes'][1]['measurement'] = dict(p_activity=None, p_activity_lower=8.,
            p_activity_upper=None, p_activity_lower_strict=True, p_activity_upper_strict=False)
        ep = make(raw); chosen = ep.menu._ids['n0']
        before = ep.observation()['best_p_activity']
        result = ep.step({'action': chosen})
        history = [dict(decision=1, action=chosen, rationale='Test the analogue.')]
        public = public_input(ep.observation(), prior_rationales=history)
        self.assertEqual(public['measured_chemicals'][-1]['measurement']['kind'], 'censored')
        self.assertTrue(public['measured_chemicals'][-1]['measurement']['p_activity_lower_strict'])
        self.assertEqual(public['best_activity']['p_activity'], before)
        self.assertEqual(result['reward'], -.01)
        self.assertEqual(public['remaining_assay_budget'], 74)

    def test_references_are_separate_clean_background(self):
        ref = dict(name='Known', isomeric_smiles='C', target='target', evidence_type='functional',
            source_assay_scope='test', source='PRIVATE', background_activity='PRIVATE', context_limitation='PRIVATE')
        public = public_input(make().observation(), [ref])
        self.assertNotIn('PRIVATE', json.dumps(public))
        self.assertEqual(len(public['measured_chemicals']), 1)
        self.assertEqual(len(public['original_prompt']['reference_ligands']), 1)

    def test_invalid_calls_do_not_mutate_or_charge(self):
        ep = make(); obs = ep.observation(); good = choose(obs)
        bad = [[], [good,good], [dict(name='shell',arguments={})],
            [dict(name='assay',arguments={'compound_id':obs['observed'][0]['id'],'rationale':'No.'})],
            [dict(name='assay',arguments={'compound_id':'unknown','rationale':'No.'})],
            [dict(name='stop',arguments={'rationale':'','cot':'extra'})],
            [dict(name='stop',arguments='{"rationale":"a","rationale":"b"}')],
            [dict(name='stop',arguments='{"rationale": NaN}')],
            [dict(name='stop',arguments={'rationale':'word '*61})]]
        for calls in bad:
            with self.subTest(calls=calls), self.assertRaises(InvalidToolCall): decision(calls, obs)
            self.assertEqual(ep.observation(),obs)

    def test_stop_and_budget_end_without_extra_request(self):
        ep=make(); parsed=decision([choose(ep.observation(),'stop')],ep.observation())
        ep.step({'action':parsed['action']})
        self.assertEqual(ep.evaluation()['net_reward'],0)
        self.assertEqual(ep.evaluation()['query_count'],0)
        with self.assertRaises(ValueError): public_input(ep.observation())
        ep=make(budget=1);ep.step({'action':ep.observation()['candidates'][0]['id']})
        self.assertTrue(ep.observation()['terminated'])
        with self.assertRaises(InvalidToolCall): decision([choose(make().observation())],ep.observation())

    def test_qwen_native_schema_fresh_reasoning_and_truncation(self):
        obs=make().observation();req=qwen_request(obs,[],'Qwen/Qwen3.6-35B-A3B')
        self.assertTrue(req['chat_template_kwargs']['enable_thinking'])
        self.assertFalse(req['parallel_tool_calls'])
        self.assertEqual([t['function']['name'] for t in req['tools']], ['assay','stop'])
        self.assertEqual(len(req['messages']),2)
        self.assertNotIn('response_format',req)
        self.assertEqual([t['name'] for t in tools()],['assay','stop'])
        for reason in ('length','stop',None):
            with self.assertRaises(InvalidToolCall): qwen_calls({'choices':[{'finish_reason':reason,'message':{}}]})

    def test_qwen_never_contacts_unapproved_remote_endpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError): qwen.call('https://example.com/v1',{},Path(tmp))

    def test_local_qwen_http_evidence_and_resume(self):
        received = []
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_): pass
            def do_POST(self):
                received.append(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
                payload = dict(choices=[dict(finish_reason='tool_calls', message=dict(role='assistant',
                    reasoning_content='FRESH_REASONING', content=None, tool_calls=[dict(id='call1', type='function',
                    function=dict(name='stop', arguments='{"rationale":"Stop now."}'))]))])
                self.send_response(200); self.end_headers(); self.wfile.write(json.dumps(payload).encode())
        server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
        thread=threading.Thread(target=server.serve_forever,daemon=True); thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                base=f'http://127.0.0.1:{server.server_port}/v1'; root=Path(tmp)
                request=qwen_request(make().observation(),[],'local')
                first=qwen.call(base,request,root)
                self.assertEqual(decision(first['calls'],make().observation())['action'],'STOP')
                self.assertEqual(qwen.call(base,request,root),first)
                self.assertEqual(received,[request])
                self.assertTrue((root/'raw-response.json').is_file())
                (root/'raw-response.json').write_text('{}')
                with self.assertRaises(RuntimeError): qwen.call(base,request,root)
        finally:
            server.shutdown(); server.server_close(); thread.join()


class RunnerTests(unittest.IsolatedAsyncioTestCase):
    async def test_rationale_resume_is_idempotent_and_retains_brief_history(self):
        seen=[]
        async def policy(public, step):
            seen.append(public)
            name='stop' if len(seen)==3 else 'assay'
            args={'rationale':f'Brief rationale {len(seen)}.'}
            if name=='assay': args['compound_id']=public['available_choices'][0]['id']
            return dict(calls=[dict(name=name,arguments=args)])
        row=dict(environment_id='test',all_references=[])
        with tempfile.TemporaryDirectory() as tmp, patch.object(runner,'CleanContextEpisode',side_effect=lambda _:make()):
            root=Path(tmp);cfg=dict(provider='codex',references='none')
            result=await runner.episode(root,row,'model',1,cfg,policy=policy)
            self.assertEqual([len(s['prior_rationales']) for s in seen],[0,1,2])
            self.assertEqual([len(s['measured_chemicals']) for s in seen],[1,2,3])
            self.assertEqual(result['metrics']['assay_cost_paid'],.02)
            async def unexpected(*_): raise AssertionError('Resume made another policy call')
            self.assertEqual(await runner.episode(root,row,'model',1,cfg,policy=unexpected),result)
            self.assertEqual(len(seen),3)

    async def test_invalid_native_action_is_recorded_without_charge(self):
        async def policy(public,step): return dict(calls=[dict(name='assay',arguments=dict(compound_id='bad',rationale='Test.'))])
        with tempfile.TemporaryDirectory() as tmp, patch.object(runner,'CleanContextEpisode',side_effect=lambda _:make()):
            result=await runner.episode(Path(tmp),dict(environment_id='test',all_references=[]),'model',1,
                dict(provider='codex',references='none'),policy=policy)
            self.assertEqual(result['status'],'protocol_failure')
            self.assertEqual(result['metrics']['query_count'],0)

    async def test_qwen_continuous_keeps_actual_reasoning_and_tool_results(self):
        requests=[]
        def local(base_url,request,directory):
            requests.append(copy.deepcopy(request))
            index=len(requests)
            name='stop' if index==3 else 'assay'
            last=request['messages'][-1]
            state=json.loads(last['content'])
            args={'rationale':f'Brief {index}.'}
            if name=='assay':args['compound_id']=state['available_choices'][0]['id']
            tool=dict(id=f'call{index}',type='function',function=dict(name=name,arguments=json.dumps(args)))
            msg=dict(role='assistant',content=None,reasoning_content=f'RAW_LOCAL_REASONING_{index}',tool_calls=[tool])
            return dict(calls=[dict(name=name,arguments=args,call_id=tool['id'])],assistant_message=msg)
        cfg=dict(provider='qwen',references='none',base_url='http://127.0.0.1:1234/v1',max_tokens=8192,enable_thinking=True)
        with tempfile.TemporaryDirectory() as tmp, patch.object(runner,'CleanContextEpisode',side_effect=lambda _:make()), patch.object(qwen,'call',side_effect=local):
            result=await runner.episode(Path(tmp),dict(environment_id='test',all_references=[]),'qwen',1,cfg,mode='continuous')
            self.assertEqual(result['status'],'complete')
            self.assertEqual([sum(m['role']=='assistant' for m in r['messages']) for r in requests],[0,1,2])
            self.assertEqual([sum(m['role']=='tool' for m in r['messages']) for r in requests],[0,1,2])
            self.assertIn('RAW_LOCAL_REASONING_1',json.dumps(requests[2]))
            self.assertTrue(all(r['chat_template_kwargs']['enable_thinking'] for r in requests))


if __name__=='__main__':unittest.main()
