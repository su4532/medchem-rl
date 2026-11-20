"""Offline validation and SDK wire capture for the corrected protocol."""
from __future__ import annotations

import asyncio
import copy
import json
import os
from pathlib import Path
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from benchmark import save, digest
from frontier_protocol import decision_record
from full_frontier import FullFrontierStopEpisode
import clean_frontier_protocol as p
import memory_history_sdk as sdk


def validate_and_preview():
    rows=json.loads((p.ROOT/'manifest.private.json').read_text())['environments']
    checks=[]
    for eid,row in rows.items():
        ep=p.CleanContextEpisode(row);history=[];counts=[]
        old=p.PARENT/'replicate-1/astra-high'/eid
        for path in sorted(old.glob('step-*.transition.json'))[:5]:
            obs=ep.observation();inner=ep.inner
            expected={inner.menu._ids[node] for node in inner.episode.frontier}
            actual={c['id'] for c in obs['candidates']}
            assert actual==expected
            assert not (actual & {v['id'] for v in obs['observed']})
            counts.append(len(actual))
            req=p.request(obs,row['all_references'],history,'gpt-6-astra')
            payload=json.loads(req['prompt'])
            assert all(set(r)==set(p.REFERENCE_FIELDS) for r in payload['reference_ligands'])
            transition=json.loads(path.read_text())
            previous_candidates={c['id'] for c in transition['observation']['candidates']}
            assert previous_candidates<=actual
            for field in ['observed','reward_state','query_count','remaining_budget']:
                assert obs[field]==transition['observation'][field]
            decision=dict(action=transition['action']['action'],rationale=transition['rationale'])
            ep.step(transition['action']);p.append_rationale(history,decision)
            restored=FullFrontierStopEpisode.restore(ep.inner.pool,ep.inner.state())
            assert restored.observation()==ep.inner.observation()
            if ep.observation()['terminated']:break
        checks.append(dict(environment=eid,initial_candidates=counts[0],checked_candidate_counts=counts,
                           references=len(row['all_references'])))
    # Show the exact state the user inspected, replaying its already recorded
    # actions; this preview makes no claim that a new policy follows that path.
    eid='bindingdb_patents_0b928afb02e3f901__a7f9f974e714'
    row=rows[eid];ep=p.CleanContextEpisode(row);history=[]
    old=p.PARENT/'replicate-2/luna-high'/eid
    for idx in range(52):
        record=json.loads((old/f'step-{idx:03d}.transition.json').read_text())
        assert ep.observation()['observed']==record['observation']['observed']
        ep.step(record['action'])
        p.append_rationale(history,dict(action=record['action']['action'],rationale=record['rationale']))
    req=p.request(ep.observation(),row['all_references'],history,'gpt-6-luna')
    save(p.ROOT/'tlr7-turn53-clean-request-preview.json',req)
    save(p.ROOT/'preflight/frontier-validation.json',dict(status='PASS',inference_calls=0,
        environments=10,checks=checks,transitions_checked=sum(len(c['checked_candidate_counts']) for c in checks),
        full_frontier_equality_verified=True,old_actions_remain_legal=True,restore_verified=True,
        tlr7_preview=dict(decision=53,retained_rationales=52,reference_count=7,
            full_candidate_count=len(ep.observation()['candidates']),prompt_characters=len(req['prompt']))))


async def audit():
    p.check()
    state=Path(os.environ.get('CODEX_HOME','')).resolve()
    assert state != (Path.home()/'.codex').resolve()
    marker=json.loads((state/'benchmark-state.json').read_text())
    assert marker.get('inherit_instructions') is False
    assert not any((state/name).exists() for name in ['AGENTS.md','AGENTS.override.md'])
    assert (state/'auth.json').is_symlink()
    out=p.ROOT/'preflight/wire';out.mkdir(exist_ok=True)
    bodies=[]
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def do_POST(self):
            body=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            bodies.append(body);i=len(bodies)
            payload=json.loads(body['input'][-1]['content'][0]['text'])
            action='STOP' if i%3==0 else payload['observation']['candidates'][0]['id']
            reason=dict(type='reasoning',id=f'rs_{i}',summary=[],encrypted_content=f'opaque_clean_audit_{i}')
            answer=dict(type='message',id=f'msg_{i}',role='assistant',status='completed',content=[
                dict(type='output_text',text=json.dumps(dict(action=action,rationale=f'Audit rationale {i}.')),annotations=[])])
            response=dict(id=f'resp_{i}',object='response',status='completed',model=body['model'],
                output=[reason,answer],usage=dict(input_tokens=100,output_tokens=15,total_tokens=115,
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
        'model_providers.local_probe.name':'Offline clean benchmark audit',
        'model_providers.local_probe.base_url':f'http://127.0.0.1:{server.server_port}/v1',
        'model_providers.local_probe.wire_api':'responses',
        'model_providers.local_probe.requires_openai_auth':False,
        'model_providers.local_probe.supports_websockets':False,
        'model_providers.local_probe.request_max_retries':0,
        'model_providers.local_probe.stream_max_retries':0}
    rows=json.loads((p.ROOT/'manifest.private.json').read_text())['environments']
    row=rows['bindingdb_patents_0b928afb02e3f901__a7f9f974e714']
    expected=[];tids=[];reports=[]
    base=(p.ROOT/'runtime/instructions.txt').read_text().strip()
    instructions=(p.ROOT/'instructions.txt').read_text().strip()
    try:
        for model in ['gpt-6-astra','gpt-6-luna']:
            ep=p.CleanContextEpisode(row);history=[];first=len(bodies)
            for step in range(3):
                # A new process at every decision verifies that the private home
                # and instruction exclusion survive process restart.
                async with sdk.AsyncCodex(sdk.configuration(p.ROOT/'runtime',overrides)) as client:
                    thread=await sdk.start_thread(client,model,p.ROOT/'runtime',instructions)
                    tids.append(thread.id)
                    obs=ep.observation();req=p.request(obs,row['all_references'],history,model)
                    expected.append(req)
                    rec=await sdk.call(thread,req,out/f'{model}-{step}')
                    metadata=(await thread.read(include_turns=False)).thread
                    assert Path(metadata.path).resolve().is_relative_to(state)
                    decision=decision_record(rec['response'],obs)
                    ep.step({'action':decision['action']});p.append_rationale(history,decision)
            for step,body in enumerate(bodies[first:]):
                req=expected[first+step]
                assert body['model']==model and body['reasoning']['effort']=='high'
                assert not body.get('tools') and not body.get('previous_response_id')
                assert not any(i.get('type')=='reasoning' for i in body['input'])
                assert 'opaque_clean_audit_' not in json.dumps(body)
                messages=body['input']
                assert len(messages)==4, 'Unexpected runtime instruction/message'
                assert [i['role'] for i in messages]==['developer','developer','developer','user']
                assert [i['content'][0]['text'].strip() for i in messages[:3]]==[base,base,instructions]
                assert messages[-1]['content']==[{'type':'input_text','text':req['prompt']}]
                assert 'AGENTS.md' not in json.dumps(body)
                assert body['text']['format']['schema']==req['schema']
                payload=json.loads(req['prompt'])
                assert len(payload['prior_decisions'])==step
            reports.append(dict(model=model,effort='high',requests=3,
                inherited_instructions=0,offered_tools=0,prior_reasoning_items=0,
                retained_rationales=[0,1,2],all_input_messages_match_allowlist=True))
        assert len(set(tids))==6
        save(out/'audit.json',dict(status='PASS',inference_calls=0,mock_requests=6,
            reports=reports,state_directory=str(state),desktop_history_shared=False,
            executable_sha256=digest(sdk.executable())))
        preview=json.loads((p.ROOT/'tlr7-turn53-clean-request-preview.json').read_text())
        messages=copy.deepcopy(bodies[-1]['input'])
        messages[-1]['content']=[dict(type='input_text',text=preview['prompt'])]
        save(p.ROOT/'tlr7-turn53-clean-input-preview.json',dict(
            status='preview_only_not_a_new_model_run',model='gpt-6-luna',effort='high',
            input=messages,output_schema=preview['schema']))
        parts=['CLEAN FULL-FRONTIER INPUT PREVIEW: TLR7 / LUNA / REPEAT 2 / TURN 53',
            'Preview using the 52 assay choices recorded in the completed sampled-menu run. '
            'No new model inference has been performed. Runtime message layout is verified against offline wire captures.']
        for n,message in enumerate(messages,1):
            parts.append(f'===== MESSAGE {n}: {message["role"].upper()} =====')
            parts.extend(c['text'] for c in message['content'])
        parts+=['===== OUTPUT SCHEMA =====',json.dumps(preview['schema'],ensure_ascii=False,indent=2)]
        (p.ROOT/'tlr7-turn53-clean-input-preview.txt').write_text('\n\n'.join(parts)+'\n')
    finally:
        save(out/'request-bodies.json',bodies)
        server.shutdown();server.server_close()


if __name__=='__main__':
    validate_and_preview();asyncio.run(audit());print('Clean full-frontier preflight PASS; zero inference calls.')
