"""Official Codex Python SDK transport for persistent, tool-free episodes."""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
from pathlib import Path
import time

from openai_codex import AsyncCodex, ApprovalMode, CodexConfig, Sandbox
from openai_codex.client import _resolve_codex_bin

from benchmark import digest, save


def executable():
    return str(_resolve_codex_bin(CodexConfig()))


def configuration(runtime, overrides=None):
    settings = json.loads((runtime / 'settings.json').read_text())
    settings.update(overrides or {})
    args = [executable()]
    for key, value in settings.items():
        args += ['-c', key + '=' + json.dumps(value)]
    args += ['app-server', '--listen', 'stdio://']
    # SDK merges env with os.environ, so explicitly blank alternate API routes.
    env = {key: '' for key in ['OPENAI_API_KEY', 'CODEX_API_KEY', 'OPENAI_BASE_URL',
                               'OPENAI_ORG_ID', 'OPENAI_PROJECT_ID']}
    return CodexConfig(launch_args_override=tuple(args), cwd=str(runtime / 'empty'),
                       env=env, client_name='medchem_history_pilot',
                       client_title='Medicinal chemistry history pilot')


async def start_thread(client, model, runtime, instructions):
    return await client.thread_start(model=model, model_provider=None,
        approval_mode=ApprovalMode.deny_all, sandbox=Sandbox.read_only,
        cwd=str(runtime / 'empty'), ephemeral=False,
        developer_instructions=instructions, service_tier='priority')


def normalize_events(events):
    completed = [e['params']['turn'] for e in events if e['method'] == 'turn/completed']
    if len(completed) != 1 or completed[0]['status'] != 'completed':
        raise RuntimeError('SDK turn did not complete: ' + json.dumps(completed))
    items = [e['params']['item'] for e in events if e['method'] == 'item/completed']
    allowed = {'userMessage', 'agentMessage', 'reasoning'}
    forbidden = [i.get('type') for i in items if i.get('type') not in allowed]
    if forbidden:
        raise RuntimeError('Unexpected tool activity or compaction: ' + repr(forbidden))
    messages = [i for i in items if i['type'] == 'agentMessage']
    if len(messages) != 1:
        raise ValueError('Expected exactly one assistant answer')
    usage = [e['params']['tokenUsage'] for e in events if e['method'] == 'thread/tokenUsage/updated']
    if not usage:
        raise RuntimeError('Missing usage telemetry')
    u = usage[-1]
    return dict(response=dict(status='completed', output=[dict(type='message',role='assistant',
        content=[dict(type='output_text',text=messages[0]['text'])])], usage=u['last']),
        token_usage=u, turn_id=completed[0]['id'], tool_events=0,
        reasoning_items=sum(i['type']=='reasoning' for i in items))


async def call(thread, request, prefix):
    response_path = Path(str(prefix) + '.response.json')
    if response_path.exists():
        return json.loads(response_path.read_text())
    events_path = Path(str(prefix) + '.events.jsonl')
    receipt_path = Path(str(prefix) + '.receipt.json')
    if events_path.exists() or receipt_path.exists():
        raise RuntimeError('Interrupted SDK turn requires review; never automatically resubmit')
    started = time.monotonic()
    events = []
    with events_path.open('x') as stream:
        handle = await thread.turn(request['prompt'], effort='high', summary='none',
                                   output_schema=request['schema'])
        save(Path(str(prefix)+'.turn.json'), dict(thread_id=thread.id, turn_id=handle.id))
        async for event in handle.stream():
            record = dict(method=event.method, params=event.payload.model_dump(mode='json',by_alias=True))
            stream.write(json.dumps(record,ensure_ascii=False)+'\n'); stream.flush()
            events.append(record)
    save(receipt_path, dict(thread_id=thread.id, elapsed_seconds=time.monotonic()-started,
                           events_sha256=digest(events_path), application_retries=0))
    result = normalize_events(events)
    result.update(thread_id=thread.id, elapsed_seconds=time.monotonic()-started)
    save(response_path,result)
    return result


async def isolation_audit(runtime, out):
    """No network inference: inspect actual first/continued/resumed HTTP bodies."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    bodies=[]
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args): pass
        def do_POST(self):
            body=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            bodies.append(body)
            i=len(bodies)
            reason=dict(type='reasoning',id=f'rs_{i}',summary=[],encrypted_content=f'opaque_audit_reasoning_{i}')
            answer=dict(type='message',id=f'msg_{i}',role='assistant',status='completed',
                content=[dict(type='output_text',text='{"ok":true}',annotations=[])])
            response=dict(id=f'resp_{i}',object='response',status='completed',model=body['model'],
                output=[reason,answer],usage=dict(input_tokens=100*i,output_tokens=10,total_tokens=100*i+10,
                input_tokens_details=dict(cached_tokens=0),output_tokens_details=dict(reasoning_tokens=4)))
            events=[dict(type='response.created',response=dict(response,status='in_progress',output=[])),
                    dict(type='response.output_item.added',output_index=0,item=reason),
                    dict(type='response.output_item.done',output_index=0,item=reason),
                    dict(type='response.output_item.added',output_index=1,item=answer),
                    dict(type='response.output_item.done',output_index=1,item=answer),
                    dict(type='response.completed',response=response)]
            self.send_response(200); self.send_header('Content-Type','text/event-stream'); self.end_headers()
            for event in events:
                self.wfile.write(('data: '+json.dumps(event)+'\n\n').encode())
            self.wfile.flush()
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    worker=threading.Thread(target=server.serve_forever,daemon=True);worker.start()
    overrides={'model_provider':'local_probe','forced_login_method':'chatgpt',
        'model_providers.local_probe.name':'No inference SDK audit',
        'model_providers.local_probe.base_url':f'http://127.0.0.1:{server.server_port}/v1',
        'model_providers.local_probe.wire_api':'responses',
        'model_providers.local_probe.requires_openai_auth':False,
        'model_providers.local_probe.supports_websockets':False,
        'model_providers.local_probe.request_max_retries':0,
        'model_providers.local_probe.stream_max_retries':0}
    schema=dict(type='object',properties={'ok':dict(type='boolean')},required=['ok'],additionalProperties=False)
    out.mkdir(parents=True,exist_ok=True)
    reports=[]
    try:
        for model in ['gpt-6-astra','gpt-6-luna']:
            first=len(bodies)
            async with AsyncCodex(configuration(runtime,overrides)) as client:
                thread=await start_thread(client,model,runtime,'Tool-free synthetic audit.')
                for step in range(2):
                    await call(thread,dict(prompt=f'Audit step {step}; return {{"ok":true}}.',schema=schema),out/f'{model}-{step}')
                tid=thread.id
            async with AsyncCodex(configuration(runtime,overrides)) as client:
                thread=await client.thread_resume(tid,include_turns=False)
                await call(thread,dict(prompt='Audit resumed step; return {"ok":true}.',schema=schema),out/f'{model}-2')
            these=bodies[first:]
            assert len(these)==3
            assert all(b['model']==model and not b.get('tools') for b in these)
            assert all(b['reasoning']['effort']=='high' for b in these)
            assert all(b['reasoning'].get('context')=='all_turns' for b in these)
            reasoning_counts=[sum(x.get('type')=='reasoning' and bool(x.get('encrypted_content')) for x in b['input']) for b in these]
            assert reasoning_counts==[0,1,2], reasoning_counts
            reports.append(dict(model=model,offered_tool_count=0,reasoning_items_in_inputs=reasoning_counts,
                                reasoning_context='all_turns',
                                initial_message_characters=[sum(len(c.get('text','')) for c in item.get('content',[])) for item in these[0]['input']],
                                user_rules_included=any('AGENTS.md' in c.get('text','') for item in these[0]['input'] for c in item.get('content',[])),
                                continuation_and_disk_resume_preserve_opaque_reasoning=True))
        save(out/'request-bodies.json',bodies)
        save(out/'audit.json',dict(status='PASS',inference_calls=0,reports=reports,
                                   executable_sha256=digest(executable()),sdk_version='0.168.0'))
    finally:
        save(out/'request-bodies.json',bodies)
        server.shutdown();server.server_close()
    return reports
