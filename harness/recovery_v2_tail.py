"""Evidence-preserving recovery of quarantined stages after the main queue.

Never resample a captured decision. Missing usage remains explicitly unknown.
Frozen inference sources, requests, responses and scoring are not modified.
"""
import argparse
import asyncio
import copy
import fcntl
import json
import os
from pathlib import Path
import shutil
import time
import pydantic_core

from benchmark import digest,save
from gap95_run import immutable
import recovery_v2_continue as cont
import recovery_v2_pilot as pilot
import elite8_codex as transport
import elite8_usage_recovery as usage

VERSION='recovery-v2-quarantined-receipts-v1'


def load(path):return json.loads(Path(path).read_text())


def wire_proof(d):
    request=load(d/'request.json');original=load(d/'sdk-wire-request.json');forwarded=load(d/'upstream-wire-request.json')
    assert forwarded==transport.transform(original,request['input'],request['model'],request['effort'])
    receipt=load(d/'forwarding-receipt.json')
    assert digest(d/'sdk-wire-request.json')==receipt['sdk_request_sha256']
    assert digest(d/'upstream-wire-request.json')==receipt['upstream_request_sha256']
    thread=load(d/'thread.json');turn=load(d/'turn.json')
    assert thread['thread_id']==turn['thread_id']
    return request,thread,turn


def events(d):
    good=[];bad=[]
    for line in (d/'upstream-response.sse').read_text().splitlines():
        if not line.startswith('data:'):continue
        raw=line[5:].strip()
        try:good.append(json.loads(raw))
        except json.JSONDecodeError:bad.append(raw)
    return good,bad


def proof_files(d):return {p.name:digest(p) for p in d.iterdir() if p.is_file()}


def completed_receipt(d,write=False):
    request,thread,turn=wire_proof(d);raw,bad=events(d);assert not bad
    terminal=[e['response'] for e in raw if e['type']=='response.completed']
    assert len(terminal)==1 and terminal[0]['status']=='completed' and terminal[0]['model']==request['model']
    assert not (d/'forwarding-errors.json').exists()
    recorded=load(d/'response.json');checked=usage.receipt_from_evidence(d,require_missing_usage=False)
    assert checked['calls']==recorded['calls'] and checked['token_usage']==recorded['token_usage']
    calls=[x for x in terminal[0]['output'] if x['type']=='function_call'];assert len(calls)==1
    assert calls[0]['call_id']==recorded['calls'][0]['call_id'] and calls[0]['arguments']==recorded['calls'][0]['arguments']
    u=terminal[0]['usage'];s=recorded['token_usage']['last']
    assert u['input_tokens']==s['inputTokens'] and u['output_tokens']==s['outputTokens'] and u['total_tokens']==s['totalTokens']
    assert u['input_tokens_details']['cached_tokens']==s['cachedInputTokens']
    assert u['output_tokens_details']['reasoning_tokens']==s['reasoningOutputTokens']
    result=dict(kind='complete_generation_forwarder_cleanup_timeout',source_sha256=digest(__file__),inference_calls=0,files=proof_files(d))
    if write:
        immutable(d/'receipt-recovery.json',result)
        immutable(d/'cache-validation.json',dict(version=transport.VERSION,requests=1,
            upstream_response_sha256=digest(d/'upstream-response.sse'),prior_hidden_reasoning=0,
            text_unchanged=True,current_state_role='developer',recovered_after_complete_generation=True))
    return result


def timeout_before_output(d):
    request,thread,turn=wire_proof(d)
    assert load(d/'forwarding-errors.json')==[dict(type='TimeoutError',status=None)]
    cont.only_empty_progress((d/'upstream-response.sse').read_text(),request['model'])
    assert not any((d/n).exists() for n in ('response.json','tool-requests.json','decision.json'))
    assert digest(thread['rollout_path'])==digest(d/'rollout.jsonl')
    records=[json.loads(l) for l in (d/'rollout.jsonl').read_text().splitlines()]
    assert not transport.sdk.generated_calls(d/'rollout.jsonl') and not transport.sdk.generation_batches(d/'rollout.jsonl')
    assert not any(r['type']=='token_usage_record' or (r['type']=='response_item' and
        (r['payload'].get('role')=='assistant' or r['payload'].get('type') in ('function_call','reasoning'))) for r in records)
    sdk=[json.loads(l) for l in (d/'events.jsonl').read_text().splitlines()]
    ends=[e['params'] for e in sdk if e['method']=='turn/completed'];errs=[e['params'] for e in sdk if e['method']=='error']
    assert len(ends)==len(errs)==1
    assert ends[0]['threadId']==errs[0]['threadId']==thread['thread_id']
    assert ends[0]['turn']['id']==errs[0]['turnId']==turn['turn_id']
    assert ends[0]['turn']['status']=='failed' and errs[0]['willRetry'] is False
    assert 'stream closed before response.completed' in errs[0]['error']['message']
    return dict(kind='timeout_before_any_output',usage_unknown=True,source_sha256=digest(__file__),files=proof_files(d))


def finalized_tool(d,write=False):
    request,thread,turn=wire_proof(d);raw,bad=events(d)
    assert load(d/'forwarding-errors.json')==[dict(type='TimeoutError',status=None)]
    assert len(bad)==1 and (d/'upstream-response.sse').read_text().rstrip().endswith(bad[0])
    partial=pydantic_core.from_json(bad[0],allow_partial=True)
    assert partial['type']=='response.completed' and partial['response']['status']=='completed'
    assert partial['response']['model']==request['model']
    created=[e['response'] for e in raw if e['type']=='response.created'];assert len(created)==1
    assert created[0]['id']==partial['response']['id']
    assert all(e['type'] not in ('response.completed','response.failed','response.incomplete','error') for e in raw)
    assert [e['sequence_number'] for e in raw]+[partial['sequence_number']]==list(range(partial['sequence_number']+1))
    added=[e['item'] for e in raw if e['type']=='response.output_item.added' and e['item']['type']=='function_call']
    done=[e['item'] for e in raw if e['type']=='response.output_item.done' and e['item']['type']=='function_call']
    args=[e for e in raw if e['type']=='response.function_call_arguments.done']
    assert len(added)==len(done)==len(args)==1
    call=done[0];assert call['status']=='completed' and call['namespace']=='medchem'
    assert call['id']==added[0]['id']==args[0]['item_id'] and call['arguments']==args[0]['arguments']
    assert call['metadata']['turn_id']==turn['turn_id']
    records=[json.loads(l) for l in Path(thread['rollout_path']).read_text().splitlines()]
    contexts=[r['payload'] for r in records if r['type']=='turn_context']
    assert len(contexts)==1 and contexts[0]['turn_id']==turn['turn_id']
    assert contexts[0]['model']==request['model'] and contexts[0]['effort']==request['effort']
    persisted=[r['payload'] for r in records if r['type']=='response_item' and r['payload']['type']=='function_call']
    assert len(persisted)==1
    for key in ('id','call_id','name','namespace','arguments','status'):assert persisted[0][key]==call[key]
    sdk=[json.loads(l) for l in (d/'events.jsonl').read_text().splitlines()]
    invoked=[e['params'] for e in sdk if e['method']=='item/completed' and e['params']['item']['type']=='dynamicToolCall']
    assert len(invoked)==1 and invoked[0]['threadId']==thread['thread_id'] and invoked[0]['turnId']==turn['turn_id']
    item=invoked[0]['item'];assert item['id']==call['call_id'] and item['namespace']=='medchem'
    assert item['tool']==call['name'] and item['arguments']==json.loads(call['arguments'])
    assert not any(r['type']=='token_usage_record' for r in records)
    evidence=dict(kind='finalized_native_tool_with_truncated_completion_receipt',inference_calls=0,
        source_sha256=digest(__file__),files=proof_files(d),private_rollout_path=thread['rollout_path'],
        private_rollout_sha256=digest(thread['rollout_path']),usage_unknown=True,
        explanation='The finalized tool item, argument-done event, persisted SDK call and SDK dynamic-tool event agree. The final response.completed frame begins with status completed but is truncated before usage. Recover the existing action only; do not infer token usage or resample.')
    result=dict(status='decision_recovered_from_finalized_native_tool',calls=[persisted[0]],thread_id=thread['thread_id'],turn_id=turn['turn_id'],
        token_usage=dict(last=dict(usageUnavailable=True,usageSource='Truncated provider completion receipt; no imputation')),
        recovery=evidence)
    if write:
        shutil.copy2(thread['rollout_path'],d/'recovered-rollout.jsonl')
        immutable(d/'decision-recovery.json',result)
    return result


class Adapter:
    def __init__(self,root):self.root=root;self.normal=cont.Adapter(root)
    async def call(self,runtime,directory,public,model,*args,**kwargs):
        d=Path(directory).resolve();recovered=d/'decision-recovery.json'
        if recovered.exists():
            value=load(recovered);proof=value['recovery']
            assert all(digest(d/n)==h for n,h in proof['files'].items())
            assert digest(d/'recovered-rollout.jsonl')==proof['private_rollout_sha256']
            request=load(d/'request.json')
            assert request['input']==public and request['model']==model and request['effort']==kwargs['effort']
            return value
        routing=self.root/'tail-retries'/d.relative_to(self.root);mapping=routing/'routing.json'
        target=None
        if mapping.exists():
            route=load(mapping);assert all(digest(d/n)==h for n,h in route['evidence']['files'].items())
            target=Path(route['retry_directory'])
        elif (d/'forwarding-errors.json').exists() and load(d/'forwarding-errors.json')==[dict(type='TimeoutError',status=None)]:
            proof=timeout_before_output(d);target=routing/'retry-1'
            immutable(mapping,dict(evidence=proof,retry_directory=str(target),retry_limit=1,source_sha256=digest(__file__)))
        if target is not None:
            request=load(d/'request.json');assert request['input']==public and request['model']==model and request['effort']==kwargs['effort']
            response=await transport.call(runtime,target,public,model,*args,**kwargs)
            immutable(routing/'resolution.json',dict(response_sha256=digest(target/'response.json'),thread_id=response['thread_id']))
            return response
        return await self.normal.call(runtime,d,public,model,*args,**kwargs)


def audit(root):
    cont.bind();pilot.freeze(root);records=[]
    for p in sorted((root/'episodes').glob('*/*/*/continuation-interruption.json')):
        if (p.parent/'evaluation.private.json').exists():continue
        stages=[d for d in p.parent.glob('cycle-*/*/attempt-*') if (d/'started.json').exists() and not (d/'decision.json').exists()]
        assert len(stages)==1;d=stages[0]
        if (d/'response.json').exists():kind=completed_receipt(d)['kind']
        else:
            raw,bad=events(d)
            if bad:kind=finalized_tool(d)['recovery']['kind']
            else:kind=timeout_before_output(d)['kind']
        records.append(dict(directory=str(d),kind=kind))
    assert len(records)==3
    assert len({r['kind'] for r in records})==3
    # No-output retry must reject both captured-output cases.
    for r in records:
        if r['kind']=='timeout_before_any_output':continue
        try:timeout_before_output(Path(r['directory']))
        except (AssertionError,FileNotFoundError):pass
        else:raise AssertionError('Captured decision allowed to retry')
    result=dict(status='PASS',source_sha256=digest(__file__),inference_calls=0,records=records)
    immutable(root/'tail-audit.json',result)
    for record in records:
        d=Path(record['directory'])
        if record['kind']=='complete_generation_forwarder_cleanup_timeout':completed_receipt(d,write=True)
        elif record['kind']=='finalized_native_tool_with_truncated_completion_receipt':finalized_tool(d,write=True)
    return result


async def run(root):
    cont.bind();pilot.freeze(root);audit=load(root/'tail-audit.json');assert audit['source_sha256']==digest(__file__)
    tail_lock=(root/'tail.lock').open('a');fcntl.flock(tail_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    locks=[]
    for name in ('continuation.lock','controller.lock'):
        lock=(root/name).open('a')
        while True:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
            except BlockingIOError:await asyncio.sleep(5)
        locks.append(lock)
    rows=load(root/'manifest.private.json')['environments'];jobs=[]
    for eid,row in rows.items():
        for arm in pilot.ARMS:
            if arm[0]=='qwen-native':continue
            for rep in range(1,9):
                if not (root/'episodes'/arm[0]/f'repeat-{rep}'/eid/'evaluation.private.json').exists():jobs.append((row,arm,rep))
    immutable(root/'tail-plan.json',dict(source_sha256=digest(__file__),jobs=[dict(eid=r['environment_id'],arm=a[0],repeat=n) for r,a,n in jobs],
        concurrency=min(12,len(jobs)),prompt_and_scoring_unchanged=True))
    shutil.copy2(__file__,root/'tail-source.py')
    save(root/'tail-controller.json',dict(pid=os.getpid(),started_at_unix=time.time(),queued=len(jobs)))
    queue=asyncio.Queue()
    for job in jobs:queue.put_nowait(job)
    pilot.base.codex=Adapter(root);failed=[]
    async def worker():
        while not queue.empty():
            row,arm,rep=queue.get_nowait();folder=root/'episodes'/arm[0]/f'repeat-{rep}'/row['environment_id']
            try:
                result=await pilot.base.episode(root,row,arm,rep)
                immutable(folder/'tail-resolution.json',dict(status='completed',evaluation_sha256=digest(folder/'evaluation.private.json'),source_sha256=digest(__file__)))
                print(json.dumps(dict(arm=arm[0],target=row['target'],repeat=rep,passed=result['pass'])),flush=True)
            except Exception as error:
                failed.append(str(folder));save(folder/'tail-interruption.json',dict(type=type(error).__name__,message=str(error),time=time.time()))
                print('UNRESOLVED',str(folder),type(error).__name__,str(error),flush=True)
            pilot.report(root)
    await asyncio.gather(*(worker() for _ in range(min(12,len(jobs)))))
    pilot.base.verify(root);result=pilot.report(root,final=True)
    unknown=sum(bool(u.get('usageUnavailable')) for p in (root/'episodes').glob('*/*/*/evaluation.private.json') for u in load(p)['usages'])
    if unknown:
        result['usage_accounting']=dict(unknown_stage_receipts=unknown,note='Reported token totals and cache fractions cover known receipts only; missing usage was not imputed.')
        save(root/'summary.json',result)
        with (root/'REPORT.txt').open('a') as f:f.write(f'\nUsage limitation: {unknown} finalized tool decision(s) lack a complete usage receipt. Token/cache statistics cover known receipts only.\n')
    save(root/'tail-finished.json',dict(unresolved=failed,completed=result['completed'],expected=320,finished_at_unix=time.time()))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['audit','run']);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();root=args.output.resolve()
    if args.action=='audit':print(json.dumps(audit(root),indent=2))
    else:asyncio.run(run(root))
