"""Exercise real SDK native tools against a loopback mock; zero inference calls."""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from benchmark import digest, save
import luna_retry_codex as codex
from luna_retry_protocol import (CleanContextEpisode, POLICY_INSTRUCTIONS, canonical,
    decision, public_input, render_input, tools)
from hybrid_tool_protocol import STATE_MARKER
from luna_retry_benchmark import episode, source_paths, verify_episode


CONDITIONS = [('gpt-6-astra', 'low'), ('gpt-6-astra', 'medium'), ('gpt-6-astra', 'high'), ('gpt-6-luna', 'high')]


async def audit(out):
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    runtime = out / 'runtime'
    codex.prepare_runtime(runtime)
    bodies = []
    fixture = 'valid'
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            bodies.append(body)
            save(out / 'request-bodies.json', bodies)
            last = body['input'][-1]
            if last.get('type') == 'function_call_output':
                output = last['output']
                if isinstance(output, list):
                    output = ''.join(item['text'] for item in output)
                payload = json.loads(output)
            else:
                payload = json.loads(last['content'][0]['text'].split(STATE_MARKER, 1)[1].split('\n```', 1)[0])
            text=last['content'][0]['text']
            feedback=json.loads(text.split('## Environment correction feedback\n\n```json\n',1)[1].removesuffix('\n```')) if '## Environment correction feedback' in text else {}
            attempt=feedback.get('attempt',1)
            count=payload['assay_cost']['assays_used']
            if fixture=='recover':
                name='stop' if count else 'assay'
                compound=-1 if attempt==1 else payload['assay_history'][0]['id'] if attempt==2 else payload['available_choices'][0]['id']
            else:
                name='assay' if fixture=='exhaust' or attempt==1 else 'stop'
                compound=-1 if fixture=='exhaust' else payload['available_choices'][0]['id']
            offered=[t for item in body['input'] if item.get('type')=='additional_tools'
                     for ns in item['tools'] if ns.get('name')=='medchem' for t in ns['tools'] if t.get('name')==name]
            assert len(offered)==1
            arguments=dict(rationale='OFFLINE_BRIEF_RATIONALE')
            if name=='assay': arguments['compound_id']=compound
            i = len(bodies)
            reason = dict(type='reasoning', id=f'rs_{i}', summary=[], encrypted_content=f'OFFLINE_OPAQUE_{i}')
            call = dict(type='function_call', id=f'fc_{i}', call_id=f'call_{i}',
                        name=offered[0]['name'], namespace='medchem',
                        arguments=json.dumps(arguments), status='completed')
            output = [reason, call]
            if attempt==1 and fixture=='multiple_calls':
                output.append(dict(call,id=f'fc_{i}_extra',call_id=f'call_{i}_extra'))
            elif attempt==1 and fixture=='duplicate_json_key':
                call['arguments']=call['arguments'][:-1]+',"rationale":"duplicate"}'
            elif attempt==1 and fixture=='missing_rationale':
                call['arguments']=json.dumps({'compound_id':compound})
            elif attempt==1 and fixture=='no_tool':
                output=[reason,dict(type='message',id=f'msg_{i}',role='assistant',status='completed',content=[dict(type='output_text',text='I select a compound.',annotations=[])])]
            response = dict(id=f'resp_{i}', object='response', status='completed', model=body['model'],
                output=output, usage=dict(input_tokens=100+i, output_tokens=30, total_tokens=130+i,
                input_tokens_details=dict(cached_tokens=0), output_tokens_details=dict(reasoning_tokens=10)))
            events = [dict(type='response.created', response=dict(response, status='in_progress', output=[]))]
            for n, item in enumerate(output):
                events += [dict(type='response.output_item.added', output_index=n, item=item),
                           dict(type='response.output_item.done', output_index=n, item=item)]
            events.append(dict(type='response.completed', response=response))
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.end_headers()
            for event in events:
                self.wfile.write(('data: ' + json.dumps(event) + '\n\n').encode())
            self.wfile.flush()
    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    overrides = {
        'model_provider': 'local_probe', 'forced_login_method': 'chatgpt',
        'model_providers.local_probe.name': 'Offline native tool audit',
        'model_providers.local_probe.base_url': f'http://127.0.0.1:{server.server_port}/v1',
        'model_providers.local_probe.wire_api': 'responses',
        'model_providers.local_probe.requires_openai_auth': False,
        'model_providers.local_probe.supports_websockets': False,
        'model_providers.local_probe.request_max_retries': 0,
        'model_providers.local_probe.stream_max_retries': 0,
    }
    rows=json.loads((Path(__file__).resolve().parent/'decile-start-under100um-20261116/manifest.private.json').read_text())['environments']
    row=next(iter(rows.values())); reports=[]
    try:
        for fixture in ('recover','exhaust','multiple_calls','duplicate_json_key','missing_rationale','no_tool'):
            trial=out/fixture; trial.mkdir()
            codex.prepare_runtime(trial/'runtime')
            config=dict(abort_scope='episode')
            first=len(bodies)
            result=await episode(trial,row,1,config,overrides=overrides)
            expected=4 if fixture=='recover' else 3 if fixture=='exhaust' else 2
            assert len(bodies)-first==expected,(fixture,len(bodies)-first)
            assert result['status']==('protocol_failure' if fixture=='exhaust' else 'complete')
            assert result['metrics']['query_count']==(1 if fixture=='recover' else 0)
            assert result['metrics']['assay_cost_paid']==(0.005 if fixture=='recover' else 0)
            assert verify_episode(trial,row,1,config)['status']=='PASS'
            if fixture=='exhaust':
                assert not (trial/'abort.json').exists()
                again=await episode(trial,row,1,config,overrides=overrides)
                assert again==result and len(bodies)==first+expected
            else:
                again=await episode(trial,row,1,config,overrides=overrides)
                assert again==result and len(bodies)==first+expected
            requests=sorted(trial.glob('episodes/repeat-*/*/decision-*/attempt-*/request.json'))
            for body,p in zip(bodies[first:],requests):
                request=json.loads(p.read_text())
                assert body['model']=='gpt-6-luna' and body['reasoning']['effort']=='high'
                messages=[m for m in body['input'] if m.get('type')=='message']
                assert messages[-1]['content']==[dict(type='input_text',text=request['input_text'])]
                assert request['input_text']==render_input(request['input'])
                assert all(m['role']=='developer' and m['content']==[dict(type='input_text',text=POLICY_INSTRUCTIONS)] for m in messages[:-1])
                assert 'AGENTS.md' not in canonical(body) and 'OFFLINE_OPAQUE' not in canonical(body)
                assert not body.get('previous_response_id')
                native=[ns for m in body['input'] if m.get('type')=='additional_tools' for ns in m['tools']]
                assert len(native)==1 and native[0]['name']=='medchem' and len(native[0]['tools'])==2
            if fixture=='recover':
                feedback=[json.loads(p.read_text())['input'].get('correction_feedback') for p in requests]
                assert [x['attempt'] if x else 1 for x in feedback]==[1,2,3,1]
                assert feedback[-1] is None
            reports.append(dict(case=fixture,mock_generations=expected,status=result['status'],assays=result['metrics']['query_count']))
        from luna_retry_usage_recovery import receipt_from_evidence
        sample=next((out/'recover').glob('episodes/repeat-*/*/decision-000/attempt-01'))
        receipt_from_evidence(sample,require_missing_usage=False)
        threads=[json.loads(p.read_text())['thread_id'] for p in out.glob('*/episodes/repeat-*/*/decision-*/attempt-*/thread.json')]
        assert len(threads)==len(set(threads))==len(bodies)
        save(out/'audit.json',dict(status='PASS',inference_calls=0,mock_generations=len(bodies),fresh_threads=len(threads),reports=reports,
            source_files={str(p):digest(p) for p in source_paths()},sdk_executable_sha256=digest(codex.sdk.executable())))
        print(json.dumps(dict(status='PASS',mock_generations=len(bodies),output=str(out))))
    finally:
        save(out/'request-bodies.json',bodies)
        server.shutdown(); server.server_close()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); asyncio.run(audit(args.output))
