"""Isolated single-turn Astra/high contact evaluation using the official SDK."""
from __future__ import annotations
import argparse
import asyncio
from collections import defaultdict
import hashlib
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import threading
import time

from openai_codex import AsyncCodex
import memory_history_sdk as sdk
from pose_contacts_prepare import save
from pose_contacts_protocol import INSTRUCTIONS,SCHEMA,prepare_prompts,score

MODEL='gpt-6-astra'


def runtime(root):
    dest=root/'runtime';dest.mkdir(exist_ok=True);(dest/'empty').mkdir(exist_ok=True)
    src=Path(__file__).parent/'clean-frontier-20261113/runtime'
    if not (dest/'settings.json').exists():
        shutil.copy2(src/'model-catalog.json',dest/'model-catalog.json')
        (dest/'instructions.txt').write_text('You are a protein-ligand contact prediction model. Follow the supplied task and return only the requested JSON. You have no tools.\n')
        settings=json.loads((src/'settings.json').read_text())
        settings.update(model_catalog_json=str(dest/'model-catalog.json'),model_instructions_file=str(dest/'instructions.txt'))
        save(dest/'settings.json',settings)
    state=Path(os.environ.get('CODEX_HOME','')).resolve()
    if state==(Path.home()/'.codex').resolve():raise ValueError('Use isolated_codex.py')
    marker=json.loads((state/'benchmark-state.json').read_text())
    if marker.get('inherit_instructions') is not False:raise ValueError('Instructions not excluded')
    return dest


def read_events(path):
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def answer(events):
    turns=[e['params']['turn'] for e in events if e['method']=='turn/completed']
    if len(turns)!=1 or turns[0]['status']!='completed':raise ValueError('Turn incomplete')
    items=[e['params']['item'] for e in events if e['method']=='item/completed']
    if any(i.get('type') not in {'userMessage','agentMessage','reasoning'} for i in items):raise ValueError('Unexpected tool activity or compaction')
    messages=[i for i in items if i['type']=='agentMessage']
    if len(messages)!=1:raise ValueError('Expected one interactions-only answer')
    usage=[e['params']['tokenUsage'] for e in events if e['method']=='thread/tokenUsage/updated']
    return dict(text=messages[0]['text'],turn_id=turns[0]['id'],token_usage=usage[-1] if usage else None,
                usage_status='reported' if usage else 'missing_notification_raw_events_retained')


async def one(root,client,tid,n,out=None,text=None):
    out=out or root/'llm'/f'{tid}-n{n:03}';out.mkdir(parents=True,exist_ok=True)
    response=out/'response.json'
    if response.exists():return json.loads(response.read_text())
    events_path=out/'events.jsonl'
    if events_path.exists():
        result=answer(read_events(events_path));save(response,result);return result
    text=text if text is not None else (root/'public/prompts'/f'{tid}-n{n:03}.txt').read_text()
    save(out/'request.json',dict(model=MODEL,effort='high',instructions=INSTRUCTIONS,prompt=text,schema=SCHEMA))
    thread=await sdk.start_thread(client,MODEL,root/'runtime',INSTRUCTIONS)
    save(out/'thread.json',dict(thread_id=thread.id,model=MODEL,effort='high',created_unix=time.time()))
    started=time.monotonic();events=[]
    with events_path.open('x') as stream:
        handle=await thread.turn(text,effort='high',summary='none',output_schema=SCHEMA)
        save(out/'turn.json',dict(thread_id=thread.id,turn_id=handle.id))
        async for event in handle.stream():
            record=dict(method=event.method,params=event.payload.model_dump(mode='json',by_alias=True))
            stream.write(json.dumps(record)+'\n');stream.flush();events.append(record)
    result=answer(events);result.update(thread_id=thread.id,elapsed_seconds=time.monotonic()-started)
    save(response,result)
    metadata=(await thread.read(include_turns=False)).thread
    save(out/'thread-metadata.json',metadata.model_dump(mode='json',by_alias=True))
    return result


async def audit(root):
    rt=runtime(root);out=root/'audit';out.mkdir(exist_ok=True);bodies=[]
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def do_POST(self):
            b=json.loads(self.rfile.read(int(self.headers['Content-Length'])));bodies.append(b);i=len(bodies)
            msg=dict(type='message',id=f'msg_{i}',role='assistant',status='completed',content=[dict(type='output_text',text='{"interactions":[]}',annotations=[])])
            r=dict(id=f'resp_{i}',object='response',status='completed',model=b['model'],output=[msg],usage=dict(input_tokens=100,output_tokens=10,total_tokens=110,input_tokens_details=dict(cached_tokens=0),output_tokens_details=dict(reasoning_tokens=0)))
            events=[dict(type='response.created',response=dict(r,status='in_progress',output=[])),dict(type='response.output_item.added',output_index=0,item=msg),dict(type='response.output_item.done',output_index=0,item=msg),dict(type='response.completed',response=r)]
            self.send_response(200);self.send_header('Content-Type','text/event-stream');self.end_headers()
            for e in events:self.wfile.write(('data: '+json.dumps(e)+'\n\n').encode())
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler);threading.Thread(target=server.serve_forever,daemon=True).start()
    overrides={'model_provider':'local_probe','forced_login_method':'chatgpt','model_providers.local_probe.name':'Offline contact wire audit',
      'model_providers.local_probe.base_url':f'http://127.0.0.1:{server.server_port}/v1','model_providers.local_probe.wire_api':'responses',
      'model_providers.local_probe.requires_openai_auth':False,'model_providers.local_probe.supports_websockets':False,
      'model_providers.local_probe.request_max_retries':0,'model_providers.local_probe.stream_max_retries':0}
    try:
        texts=[];ids=[]
        async with AsyncCodex(sdk.configuration(rt,overrides)) as client:
            for n in [0,1,10,100]:
                text=f'LIGAND POSE (compact).\natoms [1]: C0\nbonds [0]:\ntarget_smiles: C\ninteractions: none\nASSAY RESULTS [{n}]\nSYNTHETIC_WIRE_AUDIT_{n}'
                texts.append(text);r=await one(root,client,'audit',n,out/f'n{n:03}',text);ids.append(r['thread_id'])
        base=(rt/'instructions.txt').read_text().strip()
        assert len(bodies)==4 and len(set(ids))==4
        for b,text in zip(bodies,texts):
            assert b['model']==MODEL and b['reasoning']['effort']=='high'
            assert not b.get('tools') and not b.get('previous_response_id')
            messages=b['input'];assert [x['role'] for x in messages]==['developer','developer','developer','user']
            assert [x['content'][0]['text'].strip() for x in messages[:3]]==[base,base,INSTRUCTIONS]
            assert messages[-1]['content']==[dict(type='input_text',text=text)]
            assert b['text']['format']['schema']==SCHEMA
            assert 'AGENTS.md' not in json.dumps(b)
        save(out/'audit.json',dict(status='PASS',mock_requests=4,inference_calls=0,model=MODEL,effort='high',tools=0,independent_threads=4,
            executable_sha256=hashlib.sha256(Path(sdk.executable()).read_bytes()).hexdigest(),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    finally:
        save(out/'request-bodies.json',bodies);server.shutdown();server.server_close()


def report(root):
    rows=[];failures=[]
    for d in sorted((root/'llm').glob('*-n*')):
        if not (d/'response.json').exists():continue
        tid,n=d.name.rsplit('-n',1);task=json.loads((root/'private/tasks'/(tid+'.json')).read_text())
        try:
            rec=json.loads((d/'response.json').read_text());s=score(rec['text'],task)
            baseline=json.loads((root/'private/initial-contacts'/(tid+'.json')).read_text())['baseline']
            row=dict(task_id=tid,environment_id=task['environment_id'],target=task['target'],similarity_arm=task['similarity_arm'],assay_count=int(n),**s,
                baseline_contact_f1=baseline['contact_f1'],baseline_distance_tolerant_f1=baseline['distance_tolerant_f1'])
            row['delta_contact_f1']=row['contact_f1']-baseline['contact_f1']
            rows.append(row);save(d/'score.private.json',row)
        except (ValueError,KeyError) as e:failures.append(dict(call=d.name,error=str(e)))
    summary=[]
    for n in [0,1,10,100]:
        these=[r for r in rows if r['assay_count']==n]
        if these:summary.append(dict(assay_count=n,scored_calls=len(these),mean_contact_f1=sum(r['contact_f1'] for r in these)/len(these),mean_distance_tolerant_f1=sum(r['distance_tolerant_f1'] for r in these)/len(these),mean_delta_contact_f1=sum(r['delta_contact_f1'] for r in these)/len(these)))
    save(root/'results.private.json',dict(rows=rows,format_failures=failures,summary=summary))
    return summary


async def run(root,workers=6,limit=None):
    rt=runtime(root);a=json.loads((root/'audit/audit.json').read_text())
    assert a['status']=='PASS' and a['source_sha256']==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    ids=prepare_prompts(root)
    jobs=[(tid,n) for tid in ids for n in [0,1,10,100]]
    if limit:jobs=jobs[:limit]
    done=[];errors=[];skipped=[];gate=asyncio.Semaphore(workers);halt=asyncio.Event()
    async with AsyncCodex(sdk.configuration(rt)) as client:
        async def worker(tid,n):
            async with gate:
                if halt.is_set():
                    skipped.append((tid,n));return
                try:
                    await one(root,client,tid,n);done.append((tid,n))
                except Exception as e:
                    errors.append(dict(task_id=tid,assay_count=n,error=repr(e)))
                    halt.set()
                save(root/'llm-progress.json',dict(scheduled=len(jobs),completed=len(done),errors=errors,held=halt.is_set(),updated_unix=time.time()))
                print(f'{len(done)}/{len(jobs)} complete; {len(errors)} errors',flush=True)
        await asyncio.gather(*(worker(*job) for job in jobs))
    save(root/'llm-progress.json',dict(scheduled=len(jobs),completed=len(done),errors=errors,held=halt.is_set(),unstarted=len(skipped),updated_unix=time.time()))
    report(root)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['audit','run','report','prompts']);p.add_argument('--output',type=Path,required=True);p.add_argument('--workers',type=int,default=6);p.add_argument('--limit',type=int)
    a=p.parse_args();root=a.output.resolve()
    if a.command=='audit':asyncio.run(audit(root))
    elif a.command=='run':asyncio.run(run(root,a.workers,a.limit))
    elif a.command=='prompts':print(len(prepare_prompts(root)))
    else:print(json.dumps(report(root),indent=2))
