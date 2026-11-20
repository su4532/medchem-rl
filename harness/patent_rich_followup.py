"""Preserved, source-only follow-up turns for incomplete rich-patent drafts."""
import argparse
import asyncio
import json
from pathlib import Path
import shutil
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import patent_rich_five as base

ROOT=base.ROOT
PROMPTS={
 'US12053473': '''Continue the requested extraction using your saved draft. The source still contains recoverable information you left unfinished. Inspect the synthesis headings and surrounding paragraphs and extract every explicit product name/native-label relationship, including named I-series compounds and A-series intermediates. Distinguish image-only entries from text names not yet searched. Resolve explicit synthesis crosswalks without guessing. Your combination records currently put whole paragraphs in value; turn the explicitly reported numeric outcomes into separate numeric records with treatment arms, doses, cell/model context, endpoints, and source references. Retain the prose as evidence, but do not use prose as a numeric value. Resolve target/partner identity, species and variant where stated in source. Check ALL rows/labels in the result tables, including unusual labels and blank activity cells, and avoid treating synthesis-intermediate table columns as biological results. Finish the accessible extraction rather than stopping with a list of work still to do. Figure-only or genuinely ambiguous information may remain explicitly unresolved. All source objects and existing JSON are available in the same tools.''',
 'US20240109853': '''Continue from your saved draft and complete the accessible name/native-label mappings. You marked named synthetic step intermediates as not fully extracted: inspect the named step headings and prose and save those explicit names with their scoped native labels and source evidence. Audit that line-wrapped name fragments are joined completely and that repeated native labels keep distinct identities; never let a dictionary overwrite ambiguous labels. Check variant assay links against those ambiguities. Keep actual source conflicts and figure-only results unresolved. Review measurement values so NA/blank/categorical entries never become exact numbers, and each prose numeric outcome is separately represented with its experimental context. Account explicitly for any remaining work; finish all recoverable text information.''',
 'US9586962': '''Continue from the saved draft to complete the explicit step-level chemical names and native alias/crosswalk information you marked unfinished. Inspect your flagged candidate blocks and the relevant example/intermediate headings and paragraphs. Preserve each complete name as printed, distinguish final example compounds from synthetic intermediates, and record only explicitly supported aliases with scope. Check that all assayed example labels remain joined to the correct final product, including any examples containing multiple isomeric products. Keep source unit/protocol conflicts unresolved rather than guessing. Finish all recoverable name/label information; genuine source absences or images can remain flagged.''',
}


async def revise(patent,directory,initial,prompt,overrides=None):
    directory.mkdir(parents=True,exist_ok=True)
    if (directory/'result.json').exists():return json.loads((directory/'result.json').read_text())
    if (directory/'started.json').exists():raise RuntimeError('Unfinished revision requires evidence review')
    (directory/'artifacts').mkdir(exist_ok=True)
    for p in (initial/'artifacts').glob('*.json'):shutil.copy2(p,directory/'artifacts'/p.name)
    base.save(directory/'started.json',dict(time=time.time(),initial_result_sha256=base.sha(initial/'result.json'),model=base.MODEL,effort=base.EFFORT))
    base.save(directory/'request.json',dict(prompt=prompt))
    handlers=base.PatentTools(patent,directory);events=[];calls=[];began=time.monotonic()
    conf=base.transport.configuration(ROOT/'runtime',directory,dict(overrides or {},model_reasoning_effort=base.EFFORT))
    async with base.transport.tool_client(conf) as client:
        tid=json.loads((initial/'thread.json').read_text())['thread_id']
        thread=await client.thread_resume(tid,include_turns=False,model=base.MODEL,service_tier='default',base_instructions=base.INSTRUCTIONS,developer_instructions='')
        roll=Path((await thread.read(include_turns=False)).thread.path)
        assert roll.resolve().is_relative_to(base.transport.require_isolation())
        base.save(directory/'thread.json',dict(thread_id=tid,rollout_path=str(roll),continued_from=str(initial)))
        handle=await thread.turn(prompt,effort=base.EFFORT,summary='none');base.save(directory/'turn.json',dict(turn_id=handle.id))
        async def consume():
            with (directory/'events.jsonl').open('x') as f:
                async for event in handle.stream():
                    e=dict(method=event.method,params=event.payload.model_dump(mode='json',by_alias=True));f.write(base.canon(e)+'\n');f.flush();events.append(e);base.transport.guard_event(e)
        consumer=asyncio.create_task(consume())
        try:
            async with asyncio.timeout(1200):
                while not consumer.done():
                    while not client._client._sync.tool_requests.empty():
                        req=client._client._sync.tool_requests.get_nowait();p=req['params'];name=p['tool'];args=p['arguments']
                        try:output=await asyncio.to_thread(handlers.call,name,args)
                        except Exception as exc:output=dict(error=type(exc).__name__,message=str(exc))
                        calls.append(dict(tool=name,arguments=args,output=output));base.save(directory/'tool-calls.json',calls)
                        print(base.canon(dict(patent=patent,call=len(calls),tool=name,elapsed=round(time.monotonic()-began),saved=output.get('saved'),error=output.get('error'))),flush=True)
                        if len(calls)>100:raise RuntimeError('Follow-up infrastructure call limit')
                        client._client._sync.reply(req,output)
                    await asyncio.sleep(.05)
                await consumer
            assert handlers.done,'Agent ended without valid finish'
        except BaseException as exc:
            await handle.interrupt();consumer.cancel();await asyncio.gather(consumer,return_exceptions=True)
            await thread.read(include_turns=True);shutil.copy2(roll,directory/'rollout.jsonl')
            base.save(directory/'interruption.json',dict(error=repr(exc),elapsed_seconds=time.monotonic()-began));raise
        await thread.read(include_turns=True);shutil.copy2(roll,directory/'rollout.jsonl')
        ends=[e['params']['turn'] for e in events if e['method']=='turn/completed'];assert len(ends)==1 and ends[0]['status']=='completed'
        usage=[e['params']['tokenUsage'] for e in events if e['method']=='thread/tokenUsage/updated'];previous=json.loads((initial/'result.json').read_text())['token_usage']['total']
        delta={k:v-previous.get(k,0) for k,v in usage[-1]['total'].items() if isinstance(v,(int,float))}
        result=dict(status='complete',thread_id=tid,model=base.MODEL,effort=base.EFFORT,elapsed_seconds=time.monotonic()-began,tool_calls=len(calls),token_usage=usage[-1],incremental_token_usage=delta,events_sha256=base.sha(directory/'events.jsonl'),rollout_sha256=base.sha(directory/'rollout.jsonl'))
        base.save(directory/'result.json',result);return result


async def audit():
    base.check();out=ROOT/'followup-audit';bodies=[]
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def do_POST(self):
            b=json.loads(self.rfile.read(int(self.headers['Content-Length'])));bodies.append(b);base.save(out/'request-bodies.json',bodies);i=len(bodies)
            if i==1:item=dict(type='function_call',id='fc_r1',call_id='call_r1',name='python',namespace='patent',arguments=base.canon(dict(code="print(files()); print(patent)")),status='completed')
            elif i==2:item=dict(type='function_call',id='fc_r2',call_id='call_r2',name='finish',namespace='patent',arguments=base.canon(dict(status='partial',report='Offline continuation fixture only')),status='completed')
            else:item=dict(type='message',id='msg_r3',role='assistant',status='completed',content=[dict(type='output_text',text='Offline done.',annotations=[])])
            response=dict(id=f'resp_r{i}',object='response',status='completed',model=b['model'],output=[item],usage=dict(input_tokens=100,output_tokens=20,total_tokens=120,input_tokens_details=dict(cached_tokens=0),output_tokens_details=dict(reasoning_tokens=0)))
            events=[dict(type='response.created',response=dict(response,status='in_progress',output=[])),dict(type='response.output_item.added',output_index=0,item=item),dict(type='response.output_item.done',output_index=0,item=item),dict(type='response.completed',response=response)]
            self.send_response(200);self.send_header('Content-Type','text/event-stream');self.end_headers()
            for e in events:self.wfile.write(('data: '+base.canon(e)+'\n\n').encode())
            self.wfile.flush()
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler);threading.Thread(target=server.serve_forever,daemon=True).start()
    overrides={'model_provider':'local_probe','model_providers.local_probe.name':'Offline followup audit','model_providers.local_probe.base_url':f'http://127.0.0.1:{server.server_port}/v1','model_providers.local_probe.wire_api':'responses','model_providers.local_probe.requires_openai_auth':False,'model_providers.local_probe.supports_websockets':False,'model_providers.local_probe.request_max_retries':0,'model_providers.local_probe.stream_max_retries':0}
    try:
        await revise(base.SELECTION[0][0],out/'session',ROOT/'offline-audit/session','Continue the offline fixture using the saved source-only tools.',overrides)
        assert len(bodies)==3
        for b in bodies:
            assert b['model']==base.MODEL and b['reasoning']['effort']==base.EFFORT
            assert b.get('service_tier') in [None,'default']
            assert all(x not in base.canon(b) for x in ['AGENTS.md','Global compute access','ground-truth.private','database_value_text'])
            msgs=[x for x in b['input'] if x.get('type')=='message' and x.get('role') in ['system','developer']]
            assert all(x['content']==[dict(type='input_text',text=base.INSTRUCTIONS)] for x in msgs)
            assert not b.get('tools')
            offered=[ns for x in b['input'] if x.get('type')=='additional_tools' for ns in x['tools']]
            assert len(offered)==1 and {t['name'] for t in offered[0]['tools']}=={t['name'] for t in base.tools()}
        base.save(out/'audit.json',dict(status='PASS',inference_calls=0,runner_sha256=base.sha(__file__),prompts=PROMPTS,source_only_resume_verified=True))
        print('Continuation wire audit PASS',flush=True)
    finally:server.shutdown();server.server_close()


async def run():
    base.check();a=json.loads((ROOT/'followup-audit/audit.json').read_text());assert a['status']=='PASS' and a['runner_sha256']==base.sha(__file__) and a['prompts']==PROMPTS
    shutil.copy2(__file__,ROOT/'followup-runner.py')
    results=await asyncio.gather(*(revise(p,ROOT/'revisions'/p,ROOT/'runs'/p,prompt) for p,prompt in PROMPTS.items()),return_exceptions=True)
    for p,r in zip(PROMPTS,results):
        if isinstance(r,BaseException):print(p,repr(r),flush=True)
    if any(isinstance(r,BaseException) for r in results):raise RuntimeError('Review interrupted follow-up')
    base.save(ROOT/'followup-completion.json',dict(completed=len(results),initial_drafts_preserved=True))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['audit','run']);a=p.parse_args();asyncio.run(audit() if a.action=='audit' else run())
