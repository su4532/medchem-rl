"""Offline wire audit and replay validation; never invokes a real model."""
from __future__ import annotations

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from benchmark import digest, save
from frontier_protocol import decision_record
from memory_benchmark import ContextEpisode
import memory_rationale_pilot as pilot
import memory_history_sdk as sdk


async def wire_audit():
    pilot.check(require_audit=False)
    out=pilot.ROOT/'preflight/sdk-audit';out.mkdir(exist_ok=True)
    bodies=[]
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def do_POST(self):
            body=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            bodies.append(body);i=len(bodies)
            reason=dict(type='reasoning',id=f'rs_{i}',summary=[],encrypted_content=f'opaque_sentinel_{i}')
            answer=dict(type='message',id=f'msg_{i}',role='assistant',status='completed',
                content=[dict(type='output_text',text=json.dumps(dict(action='STOP',rationale=f'Visible rationale {i}.')),annotations=[])])
            response=dict(id=f'resp_{i}',object='response',status='completed',model=body['model'],
                output=[reason,answer],usage=dict(input_tokens=100*i,output_tokens=15,total_tokens=100*i+15,
                input_tokens_details=dict(cached_tokens=0),output_tokens_details=dict(reasoning_tokens=4)))
            events=[dict(type='response.created',response=dict(response,status='in_progress',output=[])),
                dict(type='response.output_item.added',output_index=0,item=reason),
                dict(type='response.output_item.done',output_index=0,item=reason),
                dict(type='response.output_item.added',output_index=1,item=answer),
                dict(type='response.output_item.done',output_index=1,item=answer),
                dict(type='response.completed',response=response)]
            self.send_response(200);self.send_header('Content-Type','text/event-stream');self.end_headers()
            for event in events:self.wfile.write(('data: '+json.dumps(event)+'\n\n').encode())
            self.wfile.flush()
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    threading.Thread(target=server.serve_forever,daemon=True).start()
    overrides={'model_provider':'local_probe','forced_login_method':'chatgpt',
        'model_providers.local_probe.name':'Offline visible-history audit',
        'model_providers.local_probe.base_url':f'http://127.0.0.1:{server.server_port}/v1',
        'model_providers.local_probe.wire_api':'responses',
        'model_providers.local_probe.requires_openai_auth':False,
        'model_providers.local_probe.supports_websockets':False,
        'model_providers.local_probe.request_max_retries':0,
        'model_providers.local_probe.stream_max_retries':0}
    row=next(iter(json.loads((pilot.ROOT/'manifest.private.json').read_text())['environments'].values()))
    obs=ContextEpisode(row).observation();reports=[];tids=[]
    try:
        for _,model in pilot.ARMS:
            history=[];first=len(bodies);expected=[]
            for step in range(3):
                # Restarting the client also exercises process-boundary recovery.
                async with sdk.AsyncCodex(sdk.configuration(pilot.ROOT/'runtime',overrides)) as client:
                    thread=await sdk.start_thread(client,model,pilot.ROOT/'runtime',(pilot.ROOT/'instructions.txt').read_text())
                    tids.append(thread.id)
                    req=pilot.request(obs,row['all_references'],history,model)
                    expected.append(req['prompt'])
                    rec=await sdk.call(thread,req,out/f'{model}-{step}')
                    await pilot.archive_decision(thread,out/f'{model}-{step}')
                    pilot.append_history(history,req,rec)
            these=bodies[first:]
            assert len(these)==3
            for step,(body,prompt) in enumerate(zip(these,expected)):
                assert body['model']==model and body['reasoning']['effort']=='high'
                assert not body.get('tools') and not body.get('previous_response_id')
                assert not any(item.get('type')=='reasoning' for item in body['input'])
                assert 'opaque_sentinel_' not in json.dumps(body)
                assert not any(item.get('role')=='assistant' for item in body['input'])
                texts=[c.get('text','') for item in body['input'] for c in item.get('content',[])]
                assert texts.count(prompt)==1
                for earlier in range(step):assert f'Visible rationale {first+earlier+1}.' in prompt
            reports.append(dict(model=model,reasoning_effort='high',prior_reasoning_items_in_inputs=[0,0,0],
                retained_rationales=[0,1,2],offered_tools=0,previous_response_id_present=False,
                fresh_thread_each_decision=True,visible_transcript_matches=True,
                reasoning_context_fields=[b['reasoning'].get('context') for b in these]))
        assert len(set(tids))==6
        save(out/'audit.json',dict(status='PASS',inference_calls=0,mock_requests=6,
            executable_sha256=digest(sdk.executable()),reports=reports,
            interpretation='Runtime still requests its default reasoning context, but no earlier reasoning items or response IDs exist in any fresh request. Only visible text is carried.'))
    finally:
        save(out/'request-bodies.json',bodies)
        server.shutdown();server.server_close()


def replay_validation():
    rows=json.loads((pilot.ROOT/'manifest.private.json').read_text())['environments']
    checked=0;refcount=0
    for eid,row in rows.items():
        ep=ContextEpisode(row);history=[];refcount+=len(row['all_references'])
        path=pilot.PARENT/'replicate-1/astra-high'/eid
        for rp in sorted(path.glob('step-*.response.json'))[:5]:
            idx=int(rp.name.split('.')[0].split('-')[1]);obs=ep.observation()
            assert obs['query_count']==idx
            req=pilot.request(obs,row['all_references'],history,'gpt-6-astra')
            old=json.loads(rp.with_name(rp.name.replace('.response.','.request.')).read_text())
            assert req['public_update']==old['prompt']
            assert req['schema']==old['schema']
            assert req['retained_rationales']==idx
            if idx==0:assert req['prompt']==old['prompt']
            rec=json.loads(rp.read_text());choice=decision_record(rec['response'],obs)
            expected=json.loads(rp.with_name(rp.name.replace('.response.','.transition.')).read_text())
            assert expected['observation']==obs
            assert ep.step({'action':choice['action']})==expected['transition']
            pilot.append_history(history,req,rec)
            assert len(history)==2*(idx+1)
            assert history[-1]['content']==rec['response']['output'][0]['content'][0]['text']
            checked+=1
    save(pilot.ROOT/'preflight/replay-validation.json',dict(status='PASS',environments=len(rows),
        transitions_checked=checked,reference_count=refcount,public_updates_and_schemas_unchanged=True,
        all_visible_rationales_retained=True,initial_prompts_identical=True,inference_calls=0))


if __name__=='__main__':
    replay_validation();asyncio.run(wire_audit());print('Offline preflight PASS')
