"""Resume the frozen recovery-only pilot after an empty-output stream failure.

One bounded identical-input retry is allowed only after proving no generated
output, tool invocation, or usage was captured. Preserve every original receipt.
Unresolved episode interruptions remain unscored; independent work can proceed.
"""
import argparse
import asyncio
from collections import Counter
import fcntl
import json
import os
from pathlib import Path
import shutil
import time

from benchmark import digest,save
from gap95_run import immutable
import recovery_v2_pilot as pilot
import recovery_v2_protocol as protocol
import elite8_codex as transport
import elite8_usage_recovery as usage_recovery
from elite8_transport_continue import response_free_tls_failure

VERSION='recovery-v2-empty-output-continuation-v1'


def only_empty_progress(text,model):
    events=[]
    for line in text.splitlines():
        if not line.startswith('data:'):continue
        value=json.loads(line[5:].strip())
        assert value.get('type') in ('response.created','response.in_progress'), 'Generated or terminal SSE event present'
        response=value['response']
        assert response['model']==model and response['status']=='in_progress'
        assert response.get('output')==[] and response.get('usage') is None and response.get('error') is None
        events.append(value['type'])
    assert events==['response.created','response.in_progress'],events
    return events


def prove_empty_failure(directory):
    directory=Path(directory)
    for name in ('response.json','tool-requests.json','decision.json','cache-validation.json'):
        assert not (directory/name).exists(),f'Captured decision evidence exists: {name}'
    errors=pilot.prior.load(directory/'forwarding-errors.json')
    if errors==[dict(type='SSLError',status=None)]:
        return dict(kind='response_free_tls_failure',files=response_free_tls_failure(directory),usage_unknown=True)
    assert errors==[dict(type='IncompleteRead',status=None)],errors
    request=pilot.prior.load(directory/'request.json')
    assert request['model'] in ('gpt-6-luna','gpt-6-astra')
    types=only_empty_progress((directory/'upstream-response.sse').read_text(),request['model'])
    records=[json.loads(l) for l in (directory/'rollout.jsonl').read_text().splitlines()]
    assert not transport.sdk.generated_calls(directory/'rollout.jsonl')
    assert not transport.sdk.generation_batches(directory/'rollout.jsonl')
    assert not any(r['type']=='token_usage_record' for r in records)
    assert not any(r['type']=='response_item' and (r['payload'].get('role')=='assistant' or
        r['payload'].get('type') in ('function_call','reasoning')) for r in records)
    thread=pilot.prior.load(directory/'thread.json');turn=pilot.prior.load(directory/'turn.json')
    assert digest(thread['rollout_path'])==digest(directory/'rollout.jsonl')
    events=[json.loads(l) for l in (directory/'events.jsonl').read_text().splitlines()]
    assert not any(e['method']=='thread/tokenUsage/updated' for e in events)
    completed=[e['params'] for e in events if e['method']=='turn/completed']
    errors=[e['params'] for e in events if e['method']=='error']
    assert len(completed)==len(errors)==1
    assert completed[0]['threadId']==errors[0]['threadId']==thread['thread_id']==turn['thread_id']
    assert completed[0]['turn']['id']==errors[0]['turnId']==turn['turn_id']
    assert completed[0]['turn']['status']=='failed' and errors[0]['willRetry'] is False
    assert 'stream closed before response.completed' in errors[0]['error']['message']
    original=pilot.prior.load(directory/'sdk-wire-request.json');forwarded=pilot.prior.load(directory/'upstream-wire-request.json')
    assert forwarded==transport.transform(original,request['input'],request['model'],request['effort'])
    receipt=pilot.prior.load(directory/'forwarding-receipt.json')
    assert digest(directory/'sdk-wire-request.json')==receipt['sdk_request_sha256']
    assert digest(directory/'upstream-wire-request.json')==receipt['upstream_request_sha256']
    return dict(kind='stream_disconnected_before_any_output',sse_events=types,usage_unknown=True,
        files={p.name:digest(p) for p in directory.iterdir() if p.is_file()})


def bind():
    pilot.bind()
    # Recovery must validate the revised renderer, not the legacy imported alias.
    usage_recovery.render_input=protocol.render_input


class Adapter:
    def __init__(self,root):self.root=root

    async def call(self,runtime,directory,public,model,*args,**kwargs):
        assert model in ('gpt-6-luna','gpt-6-astra')
        directory=Path(directory).resolve();routing=self.root/'continuation-retries'/directory.relative_to(self.root)
        mapping=routing/'routing.json';target=directory
        if mapping.exists():
            route=pilot.prior.load(mapping)
            assert all(digest(directory/name)==h for name,h in route['failed_evidence']['files'].items())
            target=Path(route['retry_directory'])
        elif (directory/'started.json').exists() and not (directory/'response.json').exists():
            if (directory/'forwarding-errors.json').exists():
                evidence=prove_empty_failure(directory);target=routing/'retry-1'
                immutable(mapping,dict(version=VERSION,original_directory=str(directory),retry_directory=str(target),
                    retry_limit=1,failed_evidence=evidence,source_sha256=digest(__file__),
                    reason='Transport failed before any output was captured. Identical public input, model and effort; no assay was committed.'))
            else:usage_recovery.recover(directory)
        if target!=directory:
            original=pilot.prior.load(directory/'request.json')
            assert original['input']==public and original['model']==model and original['effort']==kwargs['effort']
        try:
            response=await transport.call(runtime,target,public,model,*args,**kwargs)
        except RuntimeError as error:
            if str(error)=='Incomplete or multiple SDK generations':
                usage_recovery.recover(target)
                response=await transport.call(runtime,target,public,model,*args,**kwargs)
            elif target==directory and (directory/'forwarding-errors.json').exists():
                prove_empty_failure(directory)
                return await self.call(runtime,directory,public,model,*args,**kwargs)
            else:raise
        if target!=directory:
            immutable(routing/'resolution.json',dict(status='decision_captured',retry_directory=str(target),
                response_sha256=digest(target/'response.json'),thread_id=response['thread_id'],
                prior_completed_decision_resampled=False,assay_charged_by_retry=False))
        return response


def audit(root):
    bind();pilot.freeze(root)
    failures=[p.parent for p in (root/'episodes').glob('*/*/*/infrastructure-interruption.json')
              if not (p.parent/'evaluation.private.json').exists()]
    assert len(failures)==1
    stage=next(p for p in failures[0].glob('cycle-*/*/attempt-*') if
               (p/'forwarding-errors.json').exists() and not (p/'response.json').exists())
    evidence=prove_empty_failure(stage)
    text=(stage/'upstream-response.sse').read_text();model=pilot.prior.load(stage/'request.json')['model']
    negatives=[text+'data: '+json.dumps(dict(type='response.output_text.delta',delta='partial'))+'\n\n',
               text+'data: '+json.dumps(dict(type='response.completed',response=dict(status='completed',model=model,output=[])))+'\n\n']
    for value in negatives:
        try:only_empty_progress(value,model)
        except AssertionError:pass
        else:raise AssertionError('Captured generation accepted as empty')
    generated=json.loads(next(l[5:] for l in text.splitlines() if l.startswith('data:')))
    generated['response']['output']=[dict(type='function_call',name='branch')]
    try:only_empty_progress('data: '+json.dumps(generated)+'\n\n',model)
    except AssertionError:pass
    else:raise AssertionError('Generated output accepted')
    # Verify revised-renderer receipt validation on actual completed calls without writes or inference.
    receipts=[]
    for arm in ('luna-high','astra-high'):
        directory=next((root/'episodes'/arm).glob('*/*/cycle-*/*/attempt-*/response.json')).parent
        response=usage_recovery.receipt_from_evidence(directory,require_missing_usage=False)
        original=pilot.prior.load(directory/'response.json')
        assert response['calls']==original['calls'] and response['token_usage']==original['token_usage']
        receipts.append(str(directory))
    result=dict(status='PASS',version=VERSION,source_sha256=digest(__file__),inference_calls=0,
        failed_stage=str(stage),failed_evidence=evidence,completed_receipts_checked=receipts,
        checks=['Only initial progress events allowed','Reject partial output, tool output and terminal events',
                'SDK has no captured output, calls or usage','Exact wire and thread identity',
                'Revised-renderer receipt recovery matches existing successful calls'])
    immutable(root/'continuation-audit.json',result)
    return result


async def run(root):
    bind();pilot.freeze(root)
    audit_result=pilot.prior.load(root/'continuation-audit.json')
    assert audit_result['status']=='PASS' and audit_result['source_sha256']==digest(__file__)
    lock=(root/'continuation.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    original_lock=(root/'controller.lock').open('a')
    # The original controller may be finishing its last Qwen rollout. Wait for
    # its lock, avoiding simultaneous report/verification writes or duplicate work.
    while True:
        try:fcntl.flock(original_lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
        except BlockingIOError:await asyncio.sleep(5)
    rows=pilot.prior.load(root/'manifest.private.json')['environments'];jobs=[]
    assert len(list((root/'episodes/qwen-native').glob('*/*/evaluation.private.json')))==80
    for row in rows.values():
        for arm in pilot.ARMS:
            if arm[0]=='qwen-native':continue
            for rep in range(1,9):
                folder=root/'episodes'/arm[0]/f'repeat-{rep}'/row['environment_id']
                if not (folder/'evaluation.private.json').exists():jobs.append(dict(eid=row['environment_id'],arm=arm[0],repeat=rep))
    plan_path=root/'continuation-plan.json'
    if plan_path.exists():
        plan=pilot.prior.load(plan_path)
        assert plan['source_sha256']==digest(__file__)
        assert all(job in plan['jobs'] for job in jobs)
    else:
        immutable(plan_path,dict(version=VERSION,source_sha256=digest(__file__),jobs=jobs,concurrency=12,
            private_state_unchanged=True,prompt_and_scoring_unchanged=True,completed_decisions_reused=True,
            policy='At most one proven empty-output retry per stage. Preserve unresolved episodes unscored; continue independent jobs. Hold new work after three consecutive unresolved episode failures.'))
        shutil.copy2(__file__,root/'continuation-source.py')
    queue=asyncio.Queue()
    for job in jobs:queue.put_nowait(job)
    hold=asyncio.Event();consecutive_failures=0;interrupted=[]
    pilot.base.codex=Adapter(root)
    save(root/'continuation-controller.json',dict(pid=os.getpid(),started_at_unix=time.time(),queued=len(jobs),concurrency=12))
    async def worker():
        nonlocal consecutive_failures
        while not queue.empty() and not hold.is_set():
            job=queue.get_nowait();row=rows[job['eid']];arm=next(a for a in pilot.ARMS if a[0]==job['arm'])
            folder=root/'episodes'/arm[0]/f"repeat-{job['repeat']}"/job['eid']
            try:
                result=await pilot.base.episode(root,row,arm,job['repeat'])
                assert result['metrics']['reward']==float(result['pass'])
                if (folder/'infrastructure-interruption.json').exists():
                    immutable(folder/'interruption-resolution.json',dict(status='completed',version=VERSION,
                        original_interruption_sha256=digest(folder/'infrastructure-interruption.json'),
                        evaluation_sha256=digest(folder/'evaluation.private.json')))
                consecutive_failures=0
                print(json.dumps(dict(arm=arm[0],target=row['target'],repeat=job['repeat'],passed=result['pass'],assays=result['metrics']['additional_assays'])),flush=True)
            except Exception as error:
                consecutive_failures+=1;interrupted.append(job)
                save(folder/'continuation-interruption.json',dict(type=type(error).__name__,message=str(error),time=time.time()))
                print('EPISODE INTERRUPTED',json.dumps(job),type(error).__name__,str(error),flush=True)
                if consecutive_failures>=3:hold.set()
            pilot.report(root)
    await asyncio.gather(*(worker() for _ in range(12)))
    pilot.base.verify(root);pilot.report(root,final=True)
    save(root/'continuation-finished.json',dict(held=hold.is_set(),remaining=queue.qsize(),interrupted=interrupted,finished_at_unix=time.time()))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['audit','run']);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();root=args.output.resolve()
    if args.action=='audit':print(json.dumps(audit(root),indent=2))
    else:asyncio.run(run(root))
