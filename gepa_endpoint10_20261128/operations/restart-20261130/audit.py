"""Actual SDK wire tests with local mocks; zero hosted-model calls."""
import asyncio
import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import restart as r
from isolated_codex import environment


def config_test():
    with tempfile.TemporaryDirectory(prefix='gepa-isolation-test-') as tmp:
        root=Path(tmp).resolve();desktop=root/'desktop';desktop.mkdir();state=root/'state'
        (desktop/'auth.json').write_text('{}')
        (desktop/'config.toml').write_text('[mcp_servers.invalid]\nenabled=false\n')
        env=environment(state,desktop,inherit_instructions=False,freeze_config=True)
        assert (state/'auth.json').is_symlink() and not (state/'config.toml').is_symlink()
        (desktop/'config.toml').write_text('BROKEN DESKTOP TOML [[[\n')
        assert environment(state,desktop,inherit_instructions=False)['CODEX_HOME']==str(state)
        result=subprocess.run([r.sdk.executable(),'app-server','--print-startup-config'],env=env,
            cwd=state,capture_output=True,text=True,timeout=30)
        assert result.returncode==0 and not json.loads(result.stdout).get('error')


def main():
    r.LIVE['offline_audit']=True;r.BACKOFF=(0,0)
    r.install();r.preflight();config_test()
    endpoint=r.ex.Endpoint();replayed=0
    for path in (r.ROOT/'episodes').glob('*/episode.json'):
        value=r.read(path);strategy=r.read(path.parent/'turn-000/request.json')['strategy']
        again=asyncio.run(endpoint.episode(value['result']['item'],strategy,cache_only=True))
        assert again==value;replayed+=1
    run='audit/session-'+str(time.time_ns());cases=[];bodies=[]
    mode={'kind':'partial_once','calls':0}
    class Qwen(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def do_POST(self):
            body=json.loads(self.rfile.read(int(self.headers['Content-Length'])));bodies.append(body)
            mode['calls']+=1;obs=json.loads(body['messages'][1]['content'])
            if obs['stage']=='branch':
                b=obs['branch_options'][0]
                action={'action':'branch','branch_compound_id':b['compound_id'],
                    'exact_jumps':b['available_exact_jumps'][0],'rationale':'Test a valid branch.'}
            else:action={'action':'assay','compound_id':obs['available_choices'][0]['compound_id'],'rationale':'Test an endpoint.'}
            self.send_response(200);self.send_header('Content-Type','text/event-stream');self.end_headers()
            partial=mode['kind']=='always_partial' or (mode['kind']=='partial_once' and mode['calls']==1)
            length=mode['kind']=='length'
            delta={'role':'user' if mode['kind']=='bad_complete' else 'assistant',
                'reasoning_content':'PRIVATE_REASONING_SENTINEL','content':json.dumps(action) if not length else ''}
            first={'model':r.tr.MODEL,'choices':[{'index':0,'delta':delta,'finish_reason':None}]}
            self.wfile.write(('data: '+json.dumps(first)+'\n\n').encode());self.wfile.flush()
            if partial:return
            last={'model':r.tr.MODEL,'choices':[{'index':0,'delta':{},'finish_reason':'length' if length else 'stop'}],
                'usage':{'prompt_tokens':100,'completion_tokens':8192 if length else 40,'total_tokens':8292 if length else 140}}
            self.wfile.write(('data: '+json.dumps(last)+'\n\ndata: [DONE]\n\n').encode());self.wfile.flush()
    server=ThreadingHTTPServer(('127.0.0.1',0),Qwen)
    threading.Thread(target=server.serve_forever,daemon=True).start()
    url=f'http://127.0.0.1:{server.server_port}/v1/chat/completions'
    item=r.ex.instances(1,221000000,10)[0];strategy=r.ex.render(r.ex.SEED)
    def episode(label):return asyncio.run(endpoint.episode(item,strategy,scope=f'operations/restart-20261130/{run}/{label}',mock_endpoint=url))
    try:
        result=episode('stream-recovery')
        assert result['result']['measurements']==8 and len(result['trace'])==14 and mode['calls']==15
        assert episode('stream-recovery')==result and mode['calls']==15
        cases.append('partial-stream replacement; first complete output selected; no duplicate assay; cached replay makes zero calls')
        mode.update(kind='length',calls=0)
        result=episode('length')
        assert mode['calls']==1 and result['result']['termination']=='output_limit' and result['result']['measurements']==1
        cases.append('complete length limit is terminal and never retried')
        mode.update(kind='always_partial',calls=0)
        for iteration in range(2):
            try:episode('exhaustion')
            except RuntimeError as error:assert 'allowance exhausted' in str(error)
            else:raise AssertionError('Expected interrupted episode')
            assert mode['calls']==3
        cases.append('three-attempt cap persists across resume; infrastructure interruption is not a zero score')
        mode.update(kind='bad_complete',calls=0)
        try:episode('bad-complete')
        except RuntimeError as error:assert 'Non-retryable completed provider stream contract error' in str(error)
        else:raise AssertionError('Malformed complete stream was accepted')
        assert mode['calls']==1
        cases.append('completed malformed provider output fails closed without resampling')
        mode.update(kind='normal',calls=0)
        real_call=r.BASE_CALL;failed=[False]
        async def fail_startup_once(folder,obs,strategy,seed,**kwargs):
            if not failed[0]:
                failed[0]=True
                r.save(folder/'request.json',r.expected_request(obs,strategy,seed,True))
                r.save(folder/'started.json',{'unix':time.time()})
                raise RuntimeError('Injected SDK failure before provider dispatch')
            return await real_call(folder,obs,strategy,seed,**kwargs)
        r.BASE_CALL=fail_startup_once
        result=episode('startup-recovery')
        assert mode['calls']==14 and result['result']['measurements']==8
        r.BASE_CALL=real_call
        cases.append('known pre-dispatch startup failure recovered without duplicate provider request')
        for body in bodies:
            assert [m['role'] for m in body['messages']]==['system','user']
            assert body['model']==r.tr.MODEL and body['temperature']==.6 and body['max_tokens']==8192
            assert not body['tools']
            assert all(x not in json.dumps(body) for x in ['PRIVATE_REASONING_SENTINEL','AGENTS.md','Global compute access'])
        sample=next((r.ROOT/f'operations/restart-20261130/{run}/startup-recovery').glob('*/turn-001/request.json'))
        wrong=r.read(sample);wrong['sampling_seed']+=1
        try:r.finished(sample.parent,wrong)
        except AssertionError:pass
        else:raise AssertionError('Request mismatch accepted')
        cases.append('wire payload preserves model, budget, seed, and fresh context; request mismatch fails closed')
    finally:
        r.BASE_CALL=real_call if 'real_call' in locals() else r.BASE_CALL
        server.shutdown();server.server_close()
    reviewer_bodies=[]
    class Reviewer(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def do_POST(self):
            body=json.loads(self.rfile.read(int(self.headers['Content-Length'])));reviewer_bodies.append(body)
            self.send_response(200);self.send_header('Content-Type','text/event-stream');self.end_headers()
            if len(reviewer_bodies)==1:
                self.wfile.write(b'data: {"type":"error","message":"injected interruption"}\n\n');self.wfile.flush();return
            msg={'type':'message','id':'msg_audit','role':'assistant','status':'completed',
                'content':[{'type':'output_text','text':'AUDIT_OK','annotations':[]}]}
            response={'id':'resp_audit','object':'response','status':'completed','model':body['model'],'output':[msg],
                'usage':{'input_tokens':100,'output_tokens':10,'total_tokens':110,
                    'input_tokens_details':{'cached_tokens':0},'output_tokens_details':{'reasoning_tokens':0}}}
            for event in [{'type':'response.created','response':dict(response,status='in_progress',output=[])},
                {'type':'response.output_item.added','output_index':0,'item':msg},
                {'type':'response.output_item.done','output_index':0,'item':msg},
                {'type':'response.completed','response':response}]:
                self.wfile.write(('data: '+json.dumps(event)+'\n\n').encode())
            self.wfile.flush()
    server=ThreadingHTTPServer(('127.0.0.1',0),Reviewer)
    threading.Thread(target=server.serve_forever,daemon=True).start()
    overrides={'model_provider':'local_probe','forced_login_method':'chatgpt',
        'model_providers.local_probe.name':'Offline recovery audit',
        'model_providers.local_probe.base_url':f'http://127.0.0.1:{server.server_port}/v1',
        'model_providers.local_probe.wire_api':'responses','model_providers.local_probe.requires_openai_auth':False,
        'model_providers.local_probe.supports_websockets':False,'model_providers.local_probe.request_max_retries':0,
        'model_providers.local_probe.stream_max_retries':0}
    try:
        lm=r.Astra(r.OP/run/'reviewer-calls',overrides)
        assert lm('OFFLINE_RECOVERY_AUDIT')=='AUDIT_OK' and len(reviewer_bodies)==2
        assert lm('OFFLINE_RECOVERY_AUDIT')=='AUDIT_OK' and len(reviewer_bodies)==2
        for body in reviewer_bodies:
            assert body['model']==r.ex.reviewer.MODEL and body['reasoning']['effort']=='low' and not body.get('tools')
            assert 'AGENTS.md' not in json.dumps(body)
        cases.append('Astra low recovery uses distinct attempts and reuses completed output')
    finally:server.shutdown();server.server_close()
    report={'status':'PASS','hosted_model_calls':0,'original_episodes_replayed_identically':replayed,
        'cases':cases,'qwen_mock_requests':len(bodies),'astra_mock_requests':len(reviewer_bodies),
        'private_config_survives_malformed_desktop_config':True,'audit_scope':run,
        'source_sha256':r.sha(r.OP/'restart.py'),'launcher_sha256':r.sha(r.ROOT.parent/'harness/isolated_codex.py')}
    r.save(r.OP/'audit.json',report);r.save(r.OP/run/'wire.json',{'qwen':bodies,'astra':reviewer_bodies})
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
